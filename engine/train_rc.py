"""
engine/train_rc.py  -  trains and evaluates the root-cause engine.   python -m engine.train_rc
Writes models/rc.joblib, evaluation/rc_results.json, evaluation/incident_results.csv and plots.
Everything is measured on 15 dark stores the models never saw (stores are split, not just time).
"""
import json
import os
import time

import joblib
import numpy as np
import pandas as pd
import sklearn

from engine import features as F
from engine import rootcause as R
from sim import world as W

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EVAL = os.path.join(HERE, "evaluation")
MODELS = os.path.join(HERE, "models")


def incidents_from_csv(path):
    df = pd.read_csv(path)
    return [dict(iid=int(r.incident_id), store=int(r.store_id) - 1, type=r.type, start=int(r.start_window),
                 dur=int(r.duration_windows), pre=int(r.precursor_windows)) for r in df.itertuples()]


def unknown_scenario_eval(P, base, clf, ood, test_stores, seed=99):
    """Inject incidents of a type the model has NEVER seen (cancellations + rider-behaviour complaints, nothing else)."""
    rng = np.random.default_rng(seed)
    Wn, S = 1200, P.n
    mods = W.neutral((S, Wn))
    incs = []
    for s in test_stores:
        for st in (336, 848):
            inc = dict(iid=len(incs) + 1, store=int(s), type="unknown_anomaly", start=st, dur=14, pre=0, sev=1.0, flavour=0)
            incs.append(inc)
            w = np.arange(st, st + 14)
            W.combine(mods, W.effect("unknown_anomaly", w - st, 14, 0, 1.0), (int(s), w))
    state = W.init_state(P, rng)
    X = np.zeros((len(W.SIGNALS), S, Wn), np.float32)
    for w in range(Wn):
        h, d = W.window_clock(w)
        obs, _, _ = W.step(state, rng, h, d, {k: v[:, w] for k, v in mods.items()}, P)
        for i, k in enumerate(W.SIGNALS):
            X[i, :, w] = obs[k]
    Z = base.z(X, np.arange(Wn))
    D = F.domain_scores(Z)
    res = dict(incidents=len(incs), alerted=0, escalated=0, auto_acted=0, auto_class=[])
    for inc in incs:
        s = inc["store"]
        w = np.arange(F.LOOKBACK, Wn)
        feats = R.feature_rows(Z, D, s, w).astype(np.float32)
        p = R.full_proba(clf, feats)
        pred, cf_ = p.argmax(1), p.max(1)
        Zw_, _ = F.gather(Z, D, np.full(len(w), s), w)
        unk = R.unknown_flags(ood, Zw_, pred, cf_)
        alerts = [a for a in R.alerts_for_store(p, w, unk) if a[1] == "open" and inc["start"] <= a[0] < inc["start"] + inc["dur"] + 3]
        if not alerts:
            continue
        res["alerted"] += 1
        wa, _, cls, conf = alerts[0]
        zt = Z[:, s, wa][None, :].astype(np.float32)
        is_ood = bool(ood.is_ood(zt, np.array([cls]))[0])
        if cls == R.UNKNOWN or conf < R.CONF_AUTO or is_ood:
            res["escalated"] += 1
        else:
            res["auto_acted"] += 1
            res["auto_class"].append(R.ALLC[cls])
    res["escalation_rate_of_alerted"] = res["escalated"] / res["alerted"] if res["alerted"] else None
    res["missed_entirely"] = res["incidents"] - res["alerted"]
    return res


def plots(results, cm, out):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        print("[plots skipped]", exc)
        return
    cm = np.array(cm, float)
    cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(8, 6.5))
    im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(R.NC)); ax.set_yticks(range(R.NC))
    ax.set_xticklabels(W.CLASSES, rotation=60, ha="right"); ax.set_yticklabels(W.CLASSES)
    for i in range(R.NC):
        for j in range(R.NC):
            ax.text(j, i, "%d" % cm[i, j], ha="center", va="center", fontsize=7, color="white" if cmn[i, j] > .5 else "black")
    ax.set_title("Root-cause model: window-level confusion matrix (15 unseen stores, row-normalised colour)")
    ax.set_xlabel("predicted"); ax.set_ylabel("true"); fig.colorbar(im); fig.tight_layout()
    fig.savefig(os.path.join(out, "rc_confusion_matrix.png"), dpi=130); plt.close(fig)
    names = [k for k in results["methods"]]
    rec = [results["methods"][k]["incident"]["recall"] for k in names]
    acc = [results["methods"][k]["incident"]["root_cause_acc_overall"] for k in names]
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(names))
    ax.bar(x - .2, rec, .4, label="incidents detected"); ax.bar(x + .2, acc, .4, label="detected AND correct root cause")
    ax.set_xticks(x); ax.set_xticklabels(names, rotation=35, ha="right"); ax.set_ylim(0, 1.05); ax.legend()
    ax.set_title("Single data silo vs fusion of all domains (real incidents, 15 unseen stores)"); fig.tight_layout()
    fig.savefig(os.path.join(out, "rc_ablation.png"), dpi=130); plt.close(fig)
    cal = results.get("calibration", [])
    if cal:
        fig, ax = plt.subplots(figsize=(4.8, 4.5))
        ax.plot([.5, 1], [.5, 1], "--", c="grey"); ax.plot([c["mean_conf"] for c in cal], [c["accuracy"] for c in cal], "o-")
        ax.set_xlabel("model confidence"); ax.set_ylabel("actual accuracy"); ax.set_title("Confidence calibration")
        fig.tight_layout(); fig.savefig(os.path.join(out, "rc_calibration.png"), dpi=130); plt.close(fig)


def main(data_path=None, quick=False):
    t0 = time.time()
    os.makedirs(EVAL, exist_ok=True); os.makedirs(MODELS, exist_ok=True)
    data_path = data_path or os.path.join(HERE, "data", "windows.npz")
    d = F.load_windows(data_path)
    S, Wn = d["label"].shape
    base, Z, D = R.prepare(d)
    sp = R.split_stores(S)
    label = d["label"]
    incidents = incidents_from_csv(os.path.join(os.path.dirname(data_path), "incidents.csv"))
    names = F.rc_feature_names()
    print("[rc] split train/val/test = %d/%d/%d" % (len(sp["train"]), len(sp["val"]), len(sp["test"])))
    Xtr, ytr = R.build_train(Z, D, label, sp["train"])
    Xva, yva = R.build_train(Z, D, label, sp["val"], normal_frac=0.15, seed=1)
    print("[rc] training rows %d, validation rows %d" % (len(Xtr), len(Xva)))
    hgb, t_hgb = R.fit_hgb(Xtr, ytr, iters=120 if quick else 180)
    rf, t_rf = R.fit_rf(Xtr, ytr, trees=60 if quick else 120)
    ood = R.OOD().fit(Xtr[:, :len(W.SIGNALS)], ytr, Xva[:, :len(W.SIGNALS)], yva)
    pv = []                                           # persistence score on NORMAL validation windows -> threshold
    for s in sp["val"]:
        w = np.arange(F.WARMUP_WINDOWS, Wn)
        w = w[R.clean_normal_mask(label, d["prec"])[s, w]]
        Zw_, _ = F.gather(Z, D, np.full(len(w), s), w)
        pv.append(R.persist_score(Zw_))
    ood.thr_unknown = float(max(4.5, np.percentile(np.concatenate(pv), 99.9)))
    print('[rc] persistence score on clean normal windows: p50 %.2f p99 %.2f p99.9 %.2f' % tuple(np.percentile(np.concatenate(pv), [50, 99, 99.9])))
    print("[rc] unknown-escalation threshold (persistence z) = %.2f" % ood.thr_unknown)
    abl_models = {}
    for nm, doms in R.ABLATION_SETS.items():
        cols = F.subset_columns(names, doms)
        abl_models[nm] = (cols, hgb if nm == "all_domains_fusion" else R.fit_hgb(Xtr[:, cols], ytr, iters=80)[0])
    print("[rc] models trained (hgb %.0fs, rf %.0fs)" % (t_hgb, t_rf))

    test = list(map(int, sp["test"]))
    per_method_alerts = {m: {} for m in ["rules", "causal", *R.SILOS, "random_forest_fusion", "hgb_fusion", "hgb_fusion_plus_unknown_escalation", *[k for k in R.ABLATION_SETS if k != "all_domains_fusion"]]}
    win_true, win_pred = [], {"rules": [], "causal": [], "random_forest_fusion": [], "hgb_fusion": []}
    conf_all, correct_all, ood_flags, alert_ood = [], [], [], {}
    for s in test:
        w = np.arange(F.WARMUP_WINDOWS, Wn)
        Zw, Dw = F.gather(Z, D, np.full(len(w), s), w)
        X = F.rc_features(Zw, Dw).astype(np.float32)
        y = label[s, w]
        win_true.append(y)
        p_h, p_r = R.full_proba(hgb, X), R.full_proba(rf, X)
        probs = {"hgb_fusion": p_h, "random_forest_fusion": p_r, "rules": R.onehot(R.predict_rules(Zw, Dw)),
                 "causal": R.onehot(R.predict_causal(Zw, Dw))}
        for nm, fn in R.SILOS.items():
            probs[nm] = R.onehot(fn(Zw, Dw))
        for nm, (cols, m) in abl_models.items():
            if nm != "all_domains_fusion":
                probs[nm] = R.full_proba(m, X[:, cols])
        unk = R.unknown_flags(ood, Zw, p_h.argmax(1), p_h.max(1))
        per_method_alerts["hgb_fusion_plus_unknown_escalation"][s] = R.alerts_for_store(p_h, w, unk)
        for nm, p in probs.items():
            per_method_alerts[nm][s] = R.alerts_for_store(p, w)
            if nm in win_pred:
                win_pred[nm].append(p.argmax(1))
        pred = p_h.argmax(1)
        nn = pred > 0
        conf_all.append(p_h.max(1)[nn]); correct_all.append((pred == y)[nn])
        for (wa, kind, cls, cf) in per_method_alerts["hgb_fusion_plus_unknown_escalation"][s]:
            if kind == "open" and cls != R.UNKNOWN:
                alert_ood[(s, wa)] = bool(ood.is_ood(Z[:, s, wa][None, :], np.array([cls]))[0])
    yt = np.concatenate(win_true)
    results = dict(meta=dict(stores=S, windows=Wn, days=d["days"], seed=d["seed"], train_stores=len(sp["train"]), val_stores=len(sp["val"]),
                             test_stores=len(sp["test"]), train_rows=int(len(Xtr)), sklearn=sklearn.__version__,
                             note="All numbers come from SYNTHETIC data; real-world performance will be lower."), methods={}, window={})
    incident_rows = None
    for nm, al in per_method_alerts.items():
        rows, summ = R.evaluate_incidents(al, incidents, Wn, set(test))
        results["methods"][nm] = dict(incident=summ)
        if nm in win_pred:
            results["window"][nm] = R.window_metrics(yt, np.concatenate(win_pred[nm]))
        df = pd.DataFrame(rows)[["iid", "store", "type", "start", "dur", "pre", "alert_w", "pred", "conf", "delay_min", "correct_primary"]]
        df = df.rename(columns={"alert_w": nm + "_alert_w", "pred": nm + "_pred", "conf": nm + "_conf", "delay_min": nm + "_delay_min", "correct_primary": nm + "_correct"})
        incident_rows = df if incident_rows is None else incident_rows.merge(df[["iid"] + [c for c in df.columns if c.startswith(nm)]], on="iid")
    incident_rows["hgb_ood"] = [int(alert_ood.get((r.store, r.hgb_fusion_alert_w), False)) if r.hgb_fusion_alert_w >= 0 else 0 for r in incident_rows.itertuples()]
    incident_rows.to_csv(os.path.join(EVAL, "incident_results.csv"), index=False)
    results["results_table_order"] = list(per_method_alerts)
    conf, corr = np.concatenate(conf_all), np.concatenate(correct_all)
    results["calibration"] = R.calibration_table(conf, corr)
    # decisions on real test incidents
    m = "hgb_fusion_plus_unknown_escalation"
    det = incident_rows[(incident_rows.type != "sensor_glitch") & (incident_rows[m + "_alert_w"] >= 0)]
    esc = (det[m + "_conf"] < R.CONF_AUTO) | (det.hgb_ood == 1) | (det[m + "_pred"] == "unknown")
    results["decisions_on_real_incidents"] = dict(detected=int(len(det)), escalated=int(esc.sum()), auto=int((~esc).sum()),
                                                   auto_correct=float(det[~esc][m + "_correct"].mean()) if (~esc).any() else None,
                                                   ood_flag_rate=float(det.hgb_ood.mean()), conf_threshold=R.CONF_AUTO)
    per_type = {}
    for ty, g in incident_rows[incident_rows.type != "sensor_glitch"].groupby("type"):
        dd = g[g.hgb_fusion_alert_w >= 0]
        per_type[ty] = dict(incidents=int(len(g)), recall=round(float(len(dd) / len(g)), 3),
                            root_cause_acc=round(float(g.hgb_fusion_correct.mean()), 3),
                            median_delay_min=float(dd.hgb_fusion_delay_min.median()) if len(dd) else None)
    results["per_type_hgb_fusion"] = per_type
    P = W.Profiles(S, d["seed"])
    results["unknown_scenario"] = unknown_scenario_eval(P, base, hgb, ood, test)
    print("[rc] unknown scenario:", {k: v for k, v in results["unknown_scenario"].items() if k != "auto_class"})
    tab = pd.DataFrame({m: v["incident"] for m, v in results["methods"].items()}).T
    print(tab[["recall", "root_cause_acc_overall", "median_delay_min", "false_alert_per_store_month", "glitch_wrong_action_rate"]].round(3).to_string())
    json.dump(results, open(os.path.join(EVAL, "rc_results.json"), "w"), indent=2, default=lambda o: None if o != o else float(o))
    plots(results, results["window"]["hgb_fusion"]["confusion_matrix"], EVAL)
    joblib.dump(dict(clf=hgb, ood=ood, baselines=base.to_dict(), classes=W.CLASSES, feature_names=names, sklearn=sklearn.__version__,
                     n_stores=S, seed=d["seed"], conf_auto=R.CONF_AUTO, trained_on=os.path.basename(data_path)),
                os.path.join(MODELS, "rc.joblib"), compress=3)
    print("[rc] done in %.0fs" % (time.time() - t0))
    return results


if __name__ == "__main__":
    main()
