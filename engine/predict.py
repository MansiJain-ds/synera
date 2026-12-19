"""
engine/predict.py  -  forecasts "a REAL incident will start within 30 / 120 minutes" BEFORE it starts.   python -m engine.predict
Only incident types that have a precursor in the simulator can be predicted (freezer wear, rider drop-off, slow picking,
inventory drift, payment latency creep, demand ramp-up). power_failure and sensor_glitch have none, by design.
Compared: (a) reactive baseline = worst domain anomaly score, (b) logistic regression, (c) gradient boosting.
"""
import json
import os
import time

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from engine import features as F
from engine import rootcause as R
from engine.train_rc import EVAL, HERE, MODELS, incidents_from_csv
from sim.world import CLASS_ID

H30, H120 = 2, 8          # horizons in windows (15 min each)


def onset_labels(incidents, S, Wn, horizon):
    """y[s,w] = 1 if a REAL incident starts in (w, w+horizon]."""
    y = np.zeros((S, Wn), np.int8)
    for inc in incidents:
        if inc["type"] == "sensor_glitch":
            continue
        a, b = max(0, inc["start"] - horizon), inc["start"]
        y[inc["store"], a:b] = 1
    return y


def rows(Z, D, label, stores, y30, y120, neg_frac=None, seed=0):
    rng = np.random.default_rng(seed)
    X, a, b, meta = [], [], [], []
    for s in stores:
        w = np.arange(F.WARMUP_WINDOWS, label.shape[1] - H120)
        ok = (label[s, w] == 0) | (label[s, w] == CLASS_ID["sensor_glitch"])        # no REAL incident running right now
        w = w[ok]
        if neg_frac is not None:
            w = w[(y120[s, w] == 1) | (rng.random(len(w)) < neg_frac)]
        Zw, Dw = F.gather(Z, D, np.full(len(w), s), w)
        X.append(F.pred_features(Zw, Dw).astype(np.float32))
        a.append(y30[s, w]); b.append(y120[s, w]); meta.append(np.stack([np.full(len(w), s), w], 1))
    return np.concatenate(X), np.concatenate(a), np.concatenate(b), np.concatenate(meta)


def episodes_per_store_month(p, meta, y, thr, n_stores, n_windows):
    """False-warning episodes (warnings in windows where no real incident starts within the horizon), merged when <5 windows apart."""
    n = 0
    for s in np.unique(meta[:, 0]):
        m = (meta[:, 0] == s) & (p >= thr) & (y == 0)
        ws = np.sort(meta[m, 1])
        n += int(((np.diff(ws) > 4).sum() + 1) if len(ws) else 0)
    return n / (n_stores * (n_windows - F.WARMUP_WINDOWS) / 96 / 30.0)


def recall_at_fpr(y, p, fpr_target):
    fpr, tpr, thr = roc_curve(y, p)
    i = np.searchsorted(fpr, fpr_target, side="right") - 1
    return float(tpr[max(i, 0)]), float(thr[max(i, 0)])


def main():
    t0 = time.time()
    d = F.load_windows(os.path.join(HERE, "data", "windows.npz"))
    S, Wn = d["label"].shape
    rc = joblib.load(os.path.join(MODELS, "rc.joblib"))
    base = F.Baselines(rc["baselines"]["median"], rc["baselines"]["scale"])
    _, Z, D = R.prepare(d, base)
    label = d["label"]
    incidents = incidents_from_csv(os.path.join(HERE, "data", "incidents.csv"))
    y30, y120 = onset_labels(incidents, S, Wn, H30), onset_labels(incidents, S, Wn, H120)
    sp = R.split_stores(S)
    Xtr, a30, a120, _ = rows(Z, D, label, sp["train"], y30, y120, neg_frac=0.12)
    Xva, v30, v120, mva = rows(Z, D, label, sp["val"], y30, y120)
    Xte, t30, t120, mte = rows(Z, D, label, sp["test"], y30, y120)
    print("[predict] train rows %d (%d positives within 2h), val %d, test %d" % (len(Xtr), a120.sum(), len(Xva), len(Xte)))
    nz, nd = len(F.SIGNALS), F.N_DOM
    dom_t = slice(3 * nz, 3 * nz + nd)                           # domain scores at t (columns of pred_features)
    models = {}
    for tag, ytr in (("h30", a30), ("h120", a120)):
        hgb = HistGradientBoostingClassifier(max_iter=150, learning_rate=0.08, max_leaf_nodes=20, l2_regularization=1.0, random_state=0).fit(Xtr, ytr)
        lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=400, C=0.3, class_weight="balanced")).fit(np.clip(Xtr, -30, 30), ytr)
        models[tag] = (hgb, lr)
    res = dict(meta=dict(horizon_windows=dict(h30=H30, h120=H120), test_rows=int(len(Xte)), sklearn=sklearn.__version__,
                         note="Synthetic data. Precursors exist only for the incident types listed in docs/PROJECT_REPORT.md."), horizons={})
    for tag, yv, yt in (("h30", v30, t30), ("h120", v120, t120)):
        hgb, lr = models[tag]
        scores = {"reactive_baseline(worst domain score)": Xte[:, dom_t].max(axis=1), "logistic_regression": lr.predict_proba(np.clip(Xte, -30, 30))[:, 1],
                  "gradient_boosting": hgb.predict_proba(Xte)[:, 1]}
        res["horizons"][tag] = {}
        for nm, sc in scores.items():
            rec, _ = recall_at_fpr(yt, sc, 0.05)
            res["horizons"][tag][nm] = dict(roc_auc=round(float(roc_auc_score(yt, sc)), 4), pr_auc=round(float(average_precision_score(yt, sc)), 4),
                                            recall_at_5pct_false_positive=round(rec, 4), positive_rate=round(float(yt.mean()), 4))
    # operating thresholds from VALIDATION negatives (2% window-level false-positive rate)
    thr, MAX_FALSE = {}, 3.0
    for tag, yv in (("h30", v30), ("h120", v120)):
        p = models[tag][0].predict_proba(Xva)[:, 1]
        for q in (98, 99, 99.5, 99.8, 99.9, 99.95, 99.99):          # loosest threshold that keeps false warnings <= 3 per store-month
            thr[tag] = float(np.percentile(p[yv == 0], q))
            if episodes_per_store_month(p, mva, yv, thr[tag], len(sp["val"]), Wn) <= MAX_FALSE:
                break
    # per-incident lead time on unseen stores
    p120 = models["h120"][0].predict_proba(Xte)[:, 1]
    p30 = models["h30"][0].predict_proba(Xte)[:, 1]
    warn = {(int(s), int(w)): (a, b) for (s, w), a, b in zip(mte, p120, p30)}
    lead_rows = []
    test_set = set(map(int, sp["test"]))
    for inc in incidents:
        if inc["type"] == "sensor_glitch" or inc["store"] not in test_set or inc["start"] < F.WARMUP_WINDOWS + 12:
            continue
        ws = [w for w in range(inc["start"] - H120, inc["start"]) if (inc["store"], w) in warn and warn[(inc["store"], w)][0] >= thr["h120"]]
        lead_rows.append(dict(type=inc["type"], warned=int(bool(ws)), lead_min=(inc["start"] - min(ws)) * 15 if ws else np.nan,
                              has_precursor=int(inc["pre"] > 0)))
    lead = pd.DataFrame(lead_rows)
    res["lead_time_by_type"] = {ty: dict(incidents=int(len(g)), warned_before_start=round(float(g.warned.mean()), 3),
                                         median_lead_min=None if g.lead_min.isna().all() else float(g.lead_min.median()))
                                for ty, g in lead.groupby("type")}
    res["lead_time_overall"] = dict(warned_before_start=round(float(lead.warned.mean()), 3),
                                    warned_among_types_with_precursor=round(float(lead[lead.has_precursor == 1].warned.mean()), 3))
    res["false_warning_episodes_per_store_month"] = round(episodes_per_store_month(p120, mte, t120, thr["h120"], len(test_set), Wn), 3)
    res["false_warning_episodes_per_store_month_h30"] = round(episodes_per_store_month(p30, mte, t30, thr["h30"], len(test_set), Wn), 3)
    res["false_warning_budget_per_store_month"] = MAX_FALSE
    res["thresholds"] = thr
    # engine alert vs first customer complaint
    ir = pd.read_csv(os.path.join(EVAL, "incident_results.csv"))
    m = "hgb_fusion_plus_unknown_escalation"
    first_c = []
    for r_ in ir[ir.type != "sensor_glitch"].itertuples():
        zc = Z[F.SIG_IDX["complaints_total"], r_.store, r_.start:r_.start + r_.dur]
        hit = np.nonzero(zc > 3)[0]
        first_c.append((r_.start + hit[0]) if len(hit) else np.nan)
    sub = ir[ir.type != "sensor_glitch"].copy()
    sub["first_complaint_w"] = first_c
    ok = sub[(sub[m + "_alert_w"] >= 0) & sub.first_complaint_w.notna()]
    res["alert_vs_first_complaint"] = dict(incidents_with_complaint_signal=int(sub.first_complaint_w.notna().sum()),
                                           alerted_before_or_at_first_complaint=round(float((ok[m + "_alert_w"] <= ok.first_complaint_w).mean()), 3) if len(ok) else None,
                                           median_minutes_earlier=float(((ok.first_complaint_w - ok[m + "_alert_w"]) * 15).median()) if len(ok) else None)
    json.dump(res, open(os.path.join(EVAL, "predict_results.json"), "w"), indent=2, default=lambda o: None if o != o else float(o))
    joblib.dump(dict(h30=models["h30"][0], h120=models["h120"][0], thresholds=thr, feature_names=F.pred_feature_names(), sklearn=sklearn.__version__),
                os.path.join(MODELS, "predict.joblib"), compress=3)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6, 5))
        for nm, p_ in (("reactive baseline", Xte[:, dom_t].max(axis=1)), ("logistic regression", models["h120"][1].predict_proba(np.clip(Xte, -30, 30))[:, 1]), ("gradient boosting", p120)):
            fpr, tpr, _ = roc_curve(t120, p_)
            ax.plot(fpr, tpr, label="%s (AUC %.3f)" % (nm, roc_auc_score(t120, p_)))
        ax.plot([0, 1], [0, 1], "--", c="grey"); ax.set_xlabel("false positive rate"); ax.set_ylabel("recall")
        ax.set_title("Forecast: incident within 2 hours (unseen stores)"); ax.legend(); fig.tight_layout()
        fig.savefig(os.path.join(EVAL, "predict_roc.png"), dpi=130); plt.close(fig)
    except Exception as exc:
        print("[plot skipped]", exc)
    print(json.dumps({k: res[k] for k in ("horizons", "lead_time_overall", "false_warning_episodes_per_store_month", "alert_vs_first_complaint")}, indent=1, default=float))
    print(json.dumps(res["lead_time_by_type"], indent=1, default=float))
    print("[predict] done %.0fs" % (time.time() - t0))


if __name__ == "__main__":
    main()
