"""
engine/rootcause.py
Root-cause engine. Given the last few windows of ONE store it says: normal, or which of 8 causes (and how sure).
Approaches compared (all evaluated the same way, on stores the models never saw):
  rules      hand-written playbook thresholds (the baseline a developer would write first)
  causal     "which domain went wrong FIRST" ordering, mapped to a cause
  silo_*     one data silo alone (sensors only, complaints only, rider app only ...)
  ml         gradient boosting / random forest on ALL domains together (the fusion model)
Plus an out-of-distribution (OOD) check so an unfamiliar pattern is escalated instead of force-fitted to a known cause,
and the AlertTracker (alert opens after 2 consecutive abnormal windows, closes after 3 normal ones).
"""
import time

import numpy as np
from sklearn.covariance import LedoitWolf
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier

from engine import features as F
from sim.world import CLASS_ID, CLASSES, WINDOW_MIN

NC = len(CLASSES)
UNKNOWN = NC                      # extra class id used only for "something is wrong but I do not recognise it"
ALLC = CLASSES + ["unknown"]
SI = F.SIG_IDX
DI = {d: i for i, d in enumerate(F.DOMAIN_NAMES)}
CONF_AUTO = 0.70           # below this confidence the engine will not act on its own
UNSEEN_STORES = 15
VAL_STORES = 5


def clean_normal_mask(label, prec, after=12):
    """True for windows that are truly normal: no incident, no precursor, and not in the recovery period after one."""
    active = (label > 0) | (prec > 0)
    clean = ~active
    for k in range(1, after + 1):
        clean[:, k:] &= ~active[:, :-k]
    return clean


def split_stores(n_stores, seed=11):
    perm = np.random.default_rng(seed).permutation(n_stores)
    return dict(test=np.sort(perm[:UNSEEN_STORES]), val=np.sort(perm[UNSEEN_STORES:UNSEEN_STORES + VAL_STORES]),
                train=np.sort(perm[UNSEEN_STORES + VAL_STORES:]))


def prepare(data, base=None):
    """Z, D for all windows (baselines fitted on each store's first 30 days)."""
    X = data["X"]
    base = base or F.Baselines.fit(X)
    Z = base.z(X, np.arange(X.shape[2]))
    return base, Z, F.domain_scores(Z)


def feature_rows(Z, D, s, w_idx, fn=F.rc_features):
    Zw, Dw = F.gather(Z, D, np.full(len(w_idx), s), w_idx)
    return fn(Zw, Dw)


def build_train(Z, D, label, stores, normal_frac=0.08, seed=0):
    rng = np.random.default_rng(seed)
    Xs, ys = [], []
    lo, hi = F.WARMUP_WINDOWS, label.shape[1]
    for s in stores:
        w = np.arange(lo, hi)
        keep = (label[s, w] > 0) | (rng.random(len(w)) < normal_frac)
        w = w[keep]
        Xs.append(feature_rows(Z, D, s, w))
        ys.append(label[s, w])
    return np.concatenate(Xs).astype(np.float32), np.concatenate(ys)


def test_rows(Z, D, label, s):
    w = np.arange(F.WARMUP_WINDOWS, label.shape[1])
    return w, feature_rows(Z, D, s, w).astype(np.float32)


# ---------------------------------------------------------------- hand-written and single-silo predictors
def _hot(Zw, k):
    return (Zw[:, k, SI["temp_mean"]] > 4) | (Zw[:, k, SI["temp_max"]] > 5)


def _machine_cause(Zw):
    z = Zw[:, -1]
    hot_t, hot_1 = _hot(Zw, -1), _hot(Zw, -2)
    amp_abn = np.abs(z[:, SI["compressor_amp"]]) > 4
    power = (z[:, SI["devices_offline"]] > 3) | (z[:, SI["power_ok"]] < -2.5)
    out = np.zeros(len(z), np.int8)
    out[hot_t & ~hot_1 & ~amp_abn] = CLASS_ID["sensor_glitch"]
    out[(hot_t & hot_1) | (hot_t & amp_abn) | amp_abn & (z[:, SI["temp_mean"]] > 2)] = CLASS_ID["freezer_failure"]
    out[power] = CLASS_ID["power_failure"]
    return out


def predict_rules(Zw, Dw):
    z = Zw[:, -1]
    out = np.zeros(len(z), np.int8)
    out[(z[:, SI["riders_active"]] < -3)] = CLASS_ID["rider_shortage"]
    out[(z[:, SI["avg_pack_sec"]] > 5) & (z[:, SI["rider_idle_pct"]] > 2) & (z[:, SI["orders"]] < 2.5)] = CLASS_ID["slow_picking"]
    out[(z[:, SI["orders"]] > 3) & (z[:, SI["riders_active"]] > -2)] = CLASS_ID["demand_surge"]
    out[(z[:, SI["nf_rate"]] > 4) | (z[:, SI["stockouts"]] > 4)] = CLASS_ID["inventory_mismatch"]
    mc = _machine_cause(Zw)
    out[mc > 0] = mc[mc > 0]
    out[Dw[:, -1, DI["payment"]] > 6] = CLASS_ID["payment_gateway"]
    return out


_CAT_TO_CLASS = {"spoilage": "freezer_failure", "late_delivery": "rider_shortage", "missing_item": "inventory_mismatch",
                 "wrong_item": "inventory_mismatch", "payment_issue": "payment_gateway", "damaged_packaging": None,
                 "rider_behaviour": "rider_shortage"}
_DOMAIN_TO_CLASS = {"rider": "rider_shortage", "picking": "slow_picking", "inventory": "inventory_mismatch",
                    "payment": "payment_gateway", "demand": "demand_surge"}


def predict_causal(Zw, Dw):
    """Whichever domain started going wrong FIRST (and is still wrong now) is blamed."""
    onset = F._onset(Dw)
    cur = Dw[:, -1] > 4
    cand = np.where(cur, onset, -2)
    best = cand.argmax(axis=1)
    out = np.zeros(len(Zw), np.int8)
    mc = _machine_cause(Zw)
    for i in np.nonzero(cur.any(axis=1))[0]:
        d = F.DOMAIN_NAMES[best[i]]
        if d == "machine":
            out[i] = mc[i]
        elif d == "customer":
            cats = [Zw[i, -1, SI["c_" + c]] for c in _CAT_TO_CLASS]
            tgt = _CAT_TO_CLASS[list(_CAT_TO_CLASS)[int(np.argmax(cats))]]
            out[i] = CLASS_ID[tgt] if tgt else 0
        else:
            out[i] = CLASS_ID[_DOMAIN_TO_CLASS[d]]
    return out


def _silo(domains):
    def fn(Zw, Dw):
        z = Zw[:, -1]
        out = np.zeros(len(z), np.int8)
        if "customer" in domains:
            tot = z[:, SI["complaints_total"]] > 3.5
            cats = np.stack([z[:, SI["c_" + c]] for c in _CAT_TO_CLASS], axis=1).argmax(axis=1)
            for i in np.nonzero(tot)[0]:
                tgt = _CAT_TO_CLASS[list(_CAT_TO_CLASS)[cats[i]]]
                out[i] = CLASS_ID[tgt] if tgt else 0
        if "machine" in domains:
            out = _machine_cause(Zw)
        if "rider" in domains:
            out[(Dw[:, -1, DI["rider"]] > 5)] = CLASS_ID["rider_shortage"]
            out[z[:, SI["orders"]] > 3] = CLASS_ID["demand_surge"]
            out[z[:, SI["riders_active"]] < -3] = CLASS_ID["rider_shortage"]
        if "picking" in domains:
            out[z[:, SI["avg_pack_sec"]] > 5] = CLASS_ID["slow_picking"]
            out[(z[:, SI["nf_rate"]] > 4) | (z[:, SI["stockouts"]] > 4)] = CLASS_ID["inventory_mismatch"]
        if "payment" in domains:
            out[Dw[:, -1, DI["payment"]] > 6] = CLASS_ID["payment_gateway"]
        return out
    return fn


SILOS = {"silo_sensors": _silo({"machine"}), "silo_complaints": _silo({"customer"}), "silo_rider_app": _silo({"rider"}),
         "silo_warehouse": _silo({"picking"}), "silo_payments": _silo({"payment"})}
ABLATION_SETS = {"sensors_only": ["machine"], "complaints_only": ["customer"], "rider_app_only": ["rider", "demand"],
                 "warehouse_only": ["picking", "inventory"], "payments_only": ["payment"],
                 "all_domains_fusion": F.DOMAIN_NAMES}


def onehot(pred):
    p = np.zeros((len(pred), NC), np.float32)
    p[np.arange(len(pred)), pred] = 1.0
    return p


# ---------------------------------------------------------------- OOD (is this pattern unlike anything I was trained on?)
class OOD:
    def __init__(self):
        self.mu, self.prec, self.thr = {}, {}, {}
        self.thr_unknown = 5.0           # set from validation data by train_rc

    def fit(self, Zt, y, Zval, yval, quantile=99.0):
        for c in range(NC):
            m = y == c
            if m.sum() < 30:
                continue
            lw = LedoitWolf().fit(Zt[m])
            self.mu[c], self.prec[c] = lw.location_.astype(np.float32), lw.precision_.astype(np.float32)
            mv = yval == c
            d2 = self.d2(Zval[mv], c) if mv.sum() >= 10 else self.d2(Zt[m], c)
            self.thr[c] = float(np.percentile(d2, quantile))
        return self

    def d2(self, Z, c):
        d = Z - self.mu[c]
        return np.einsum("ij,jk,ik->i", d, self.prec[c], d)

    def is_ood(self, Zrow, cls):
        """Zrow [n, F], cls [n] predicted class ids -> bool [n]"""
        out = np.zeros(len(Zrow), bool)
        for c in np.unique(cls):
            if c in self.mu:
                m = cls == c
                out[m] = self.d2(Zrow[m], c) > self.thr[c]
        return out


def persist_score(Zwin):
    """How unusual has this store been over the LAST 4 WINDOWS in its worst signal? (mean z x 2 = a z-score of the mean).
    A signal that is only mildly off but stays off (orders collapsing, say) becomes obvious here even though no single
    window looks extreme."""
    zm = np.clip(Zwin[:, -4:], -6, 6).mean(axis=1)       # [n, F]  (clipped so one freak window cannot fake persistence)
    return F.directional(zm.T).max(axis=0) * 2.0


def unknown_flags(ood, Zwin, pred, conf):
    """True where no known cause fits but the store has been persistently far from normal in some signal."""
    return ((pred == 0) | (conf < 0.5)) & (persist_score(Zwin) > ood.thr_unknown)


# ---------------------------------------------------------------- alert policy (same code in batch evaluation and live)
class AlertTracker:
    PRE_CONF, OPEN_N, CLOSE_N, RECLASS_CONF = 0.5, 2, 3, 0.7
    UNK_OPEN_N = 3          # 'unknown' needs one more window than a known cause: known causes get the first chance

    COOLDOWN = 12          # windows after an incident closes during which "unknown" is muted (physical recovery, e.g. thawing)

    def __init__(self):
        self.cool = 0
        self.reset()

    def reset(self):
        self.unk_streak = 0
        self.open, self.streak, self.acc = False, 0, np.zeros(NC)
        self.normal_run, self.reclass_run, self.cls, self.conf = 0, 0, 0, 0.0

    def update(self, p, unk=False):
        pred = int(np.argmax(p))
        conf = float(p[pred])
        nonnormal = pred != 0 and conf >= self.PRE_CONF
        ev = None
        if self.cool > 0:
            self.cool -= 1
            unk = False
        if not self.open:
            if nonnormal:
                self.streak += 1
                self.acc += p
            else:
                self.streak, self.acc = 0, np.zeros(NC)
            self.unk_streak = self.unk_streak + 1 if (unk and not nonnormal) else 0
            if self.streak < self.OPEN_N and self.unk_streak >= self.UNK_OPEN_N:
                self.open, self.cls, self.conf = True, UNKNOWN, 0.0
                self.normal_run = self.reclass_run = 0
                ev = ("open", UNKNOWN, 0.0)
            if self.streak >= self.OPEN_N:
                a = self.acc[1:]
                c = int(np.argmax(a)) + 1
                self.open, self.cls, self.conf = True, c, float(a[c - 1] / self.streak)
                self.normal_run = self.reclass_run = 0
                ev = ("open", c, self.conf)
        else:
            self.normal_run = self.normal_run + 1 if (not nonnormal and not unk) else 0
            if nonnormal and pred != self.cls and conf >= self.RECLASS_CONF:
                self.reclass_run += 1
            else:
                self.reclass_run = 0
            if self.reclass_run >= 2:
                self.cls, self.conf, self.reclass_run = pred, conf, 0
                ev = ("reclass", pred, conf)
            if self.normal_run >= self.CLOSE_N:
                ev = ("close", self.cls, self.conf)
                self.reset()
                self.cool = self.COOLDOWN
        return ev


def alerts_for_store(probs, w_idx, unk=None):
    """probs [n, NC] for consecutive windows w_idx -> list of (window, kind, class, confidence)."""
    tr, out = AlertTracker(), []
    for i in range(len(w_idx)):
        ev = tr.update(probs[i], bool(unk[i]) if unk is not None else False)
        if ev:
            out.append((int(w_idx[i]), ev[0], ev[1], ev[2]))
    return out


# ---------------------------------------------------------------- incident-level evaluation
def evaluate_incidents(alerts_by_store, incidents, n_windows, test_stores, tail=3):
    """alerts_by_store: {store_index: [(w, kind, cls, conf)]}.  incidents: list of dicts (store, type, start, dur, pre).
    Returns per-incident rows and summary numbers."""
    rows, fp = [], 0
    by_store = {}
    for inc in incidents:
        if inc["store"] in test_stores and inc["start"] >= F.WARMUP_WINDOWS + 8:
            by_store.setdefault(inc["store"], []).append(inc)
    claimed = {}
    for s in test_stores:
        incs = sorted(by_store.get(s, []), key=lambda i: i["start"])
        for (w, kind, cls, conf) in alerts_by_store.get(s, []):
            if kind != "open":
                continue
            hit = None
            for inc in incs:
                if inc["start"] - inc["pre"] <= w < inc["start"] + inc["dur"] + tail:
                    hit = inc
                    break
            if hit is None:
                fp += 1
                continue
            if hit["iid"] not in claimed:
                claimed[hit["iid"]] = (w, cls, conf)
    for s in test_stores:
        for inc in by_store.get(s, []):
            det = claimed.get(inc["iid"])
            active_types = {i["type"] for i in by_store[s] if i["start"] <= (det[0] if det else inc["start"]) < i["start"] + i["dur"]}
            rows.append(dict(iid=inc["iid"], store=s, type=inc["type"], start=inc["start"], dur=inc["dur"], pre=inc["pre"],
                             detected=int(det is not None), alert_w=det[0] if det else -1,
                             pred=ALLC[det[1]] if det else "", conf=round(det[2], 3) if det else 0.0,
                             delay_min=(det[0] - inc["start"]) * WINDOW_MIN if det else np.nan,
                             correct_primary=int(bool(det) and ALLC[det[1]] == inc["type"]),
                             correct_any=int(bool(det) and ALLC[det[1]] in active_types)))
    real = [r for r in rows if r["type"] != "sensor_glitch"]
    gl = [r for r in rows if r["type"] == "sensor_glitch"]
    months = len(test_stores) * (n_windows - F.WARMUP_WINDOWS) / 96 / 30.0
    summary = dict(
        incidents=len(real), recall=float(np.mean([r["detected"] for r in real])) if real else 0.0,
        root_cause_acc_of_detected=float(np.mean([r["correct_primary"] for r in real if r["detected"]])) if any(r["detected"] for r in real) else 0.0,
        root_cause_acc_overall=float(np.mean([r["correct_primary"] for r in real])) if real else 0.0,
        root_cause_any_active=float(np.mean([r["correct_any"] for r in real])) if real else 0.0,
        median_delay_min=float(np.nanmedian([r["delay_min"] for r in real])) if any(r["detected"] for r in real) else None,
        glitches=len(gl), glitch_wrong_action_rate=float(np.mean([int(r["detected"] and r["pred"] != "sensor_glitch") for r in gl])) if gl else 0.0,
        false_alert_episodes=int(fp), false_alert_per_store_month=float(fp / months),
        early_detections=int(sum(1 for r in real if r["detected"] and r["alert_w"] < r["start"])))
    return rows, summary


def window_metrics(y_true, y_pred):
    from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
    rep = classification_report(y_true, y_pred, labels=list(range(NC)), target_names=CLASSES, output_dict=True, zero_division=0)
    return dict(accuracy=float(accuracy_score(y_true, y_pred)), macro_f1=float(f1_score(y_true, y_pred, average="macro", labels=list(range(NC)), zero_division=0)),
                macro_f1_incident_classes=float(f1_score(y_true, y_pred, average="macro", labels=list(range(1, NC)), zero_division=0)),
                per_class={k: {m: round(float(v[m]), 4) for m in ("precision", "recall", "f1-score")} | {"support": int(v["support"])}
                           for k, v in rep.items() if k in CLASSES},
                confusion_matrix=confusion_matrix(y_true, y_pred, labels=list(range(NC))).tolist())


# ---------------------------------------------------------------- training
def fit_hgb(X, y, iters=180, seed=0):
    t = time.time()
    clf = HistGradientBoostingClassifier(max_iter=iters, learning_rate=0.08, max_leaf_nodes=24, l2_regularization=1.0,
                                         random_state=seed)
    clf.fit(X, y)
    return clf, time.time() - t


def fit_rf(X, y, trees=120, seed=0):
    t = time.time()
    clf = RandomForestClassifier(n_estimators=trees, max_depth=18, min_samples_leaf=3, n_jobs=-1, random_state=seed, class_weight="balanced_subsample")
    clf.fit(X, y)
    return clf, time.time() - t


def full_proba(clf, X, n_classes=NC):
    """predict_proba as [n, NC] even if a class was missing from training."""
    p = clf.predict_proba(X)
    if p.shape[1] == n_classes:
        return p
    out = np.zeros((len(X), n_classes), np.float32)
    out[:, clf.classes_.astype(int)] = p
    return out


def calibration_table(conf, correct, bins=10):
    edges = np.linspace(0.5, 1.0, bins + 1)
    rows = []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (conf >= a) & (conf < b + (1e-9 if b >= 1 else 0))
        if m.sum():
            rows.append(dict(lo=round(float(a), 2), hi=round(float(b), 2), n=int(m.sum()), mean_conf=round(float(conf[m].mean()), 3),
                             accuracy=round(float(correct[m].mean()), 3)))
    return rows
