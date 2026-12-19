"""
engine/features.py
Turns raw window signals into what the models see:
  1. a per-store, per-time-of-day BASELINE (median and robust spread, learned from the store's first 30 days, no labels),
  2. z-scores (how unusual is this window FOR THIS STORE AT THIS HOUR),
  3. one anomaly score per DOMAIN (the most unusual signal in that domain, in the "bad" direction),
  4. model features: z now and 1-2 windows ago, domain scores, and "which domain went wrong FIRST" (onset order).
The same functions run in batch (training) and on a single window (live engine).
"""
import numpy as np

from sim.world import SIGNALS, WPD

WARMUP_WINDOWS = 30 * WPD
BUCKET = 12                      # windows per time-of-day bucket (3 hours)
N_BUCKETS = WPD // BUCKET
LOOKBACK = 9                     # windows of history a feature row may use (now + 8 earlier)
SIG_IDX = {s: i for i, s in enumerate(SIGNALS)}
FLOOR = dict(orders=2.5, late_rate=0.07, avg_delivery_min=0.7, cancel_rate=0.03, rider_idle_pct=7.0, riders_active=1.2,
             avg_pack_sec=9.0, nf_rate=0.035, stockouts=0.6, subs_rate=0.015, pay_fail_rate=0.035, gateway_ms=60.0,
             temp_mean=0.6, temp_max=0.8, compressor_amp=0.15, devices_offline=0.3, power_ok=0.3,
             complaints_total=1.0, refunds=1.0)
for _c in ("spoilage", "late_delivery", "missing_item", "wrong_item", "payment_issue", "damaged_packaging", "rider_behaviour"):
    FLOOR["c_" + _c] = 0.7
# domain -> [(signal, direction)]   direction +1: high is bad, -1: low is bad, 0: either way is bad
DOMAINS = {
    "rider": [("late_rate", 1), ("avg_delivery_min", 1), ("cancel_rate", 1), ("rider_idle_pct", 0), ("riders_active", -1)],
    "picking": [("avg_pack_sec", 1), ("nf_rate", 1)],
    "inventory": [("stockouts", 1), ("subs_rate", 1), ("nf_rate", 1)],
    "machine": [("temp_mean", 1), ("temp_max", 1), ("compressor_amp", 0), ("devices_offline", 1), ("power_ok", -1)],
    "customer": [("complaints_total", 1), ("refunds", 1)] + [("c_" + c, 1) for c in
                 ("spoilage", "late_delivery", "missing_item", "wrong_item", "payment_issue", "damaged_packaging", "rider_behaviour")],
    "payment": [("pay_fail_rate", 1), ("gateway_ms", 1)],
    "demand": [("orders", 0)],
}
DOMAIN_NAMES = list(DOMAINS)
N_DOM = len(DOMAIN_NAMES)
DOM_SIGNAL_IDX = {d: [SIG_IDX[s] for s, _ in v] for d, v in DOMAINS.items()}
_DIR = np.zeros(len(SIGNALS), np.float32)
for _d, _v in DOMAINS.items():
    for _s, _dir in _v:
        _DIR[SIG_IDX[_s]] = _dir if _DIR[SIG_IDX[_s]] == 0 else _DIR[SIG_IDX[_s]]
ONSET_THR = 3.0


class Baselines:
    """median[S, B, F] and scale[S, B, F] for every store, time-of-day bucket and signal."""

    def __init__(self, median, scale):
        self.median, self.scale = median.astype(np.float32), scale.astype(np.float32)

    @classmethod
    def fit(cls, X, warmup=WARMUP_WINDOWS):
        """X: [F, S, W] raw signals."""
        F, S, Wn = X.shape
        warm = X[:, :, :min(warmup, Wn)]
        w_idx = np.arange(warm.shape[2])
        b_of = (w_idx % WPD) // BUCKET
        med = np.zeros((S, N_BUCKETS, F), np.float32)
        scale = np.zeros((S, N_BUCKETS, F), np.float32)
        floor = np.array([FLOOR[s] for s in SIGNALS], np.float32)
        for b in range(N_BUCKETS):
            chunk = warm[:, :, b_of == b]
            m = np.median(chunk, axis=2)                                   # [F, S]
            mad = np.median(np.abs(chunk - m[:, :, None]), axis=2) * 1.4826
            med[:, b, :] = m.T
            scale[:, b, :] = np.maximum(mad, floor[:, None]).T
        return cls(med, scale)

    def z(self, X, windows):
        """X: [F, S, n] raw for window indices `windows` (array of n). Returns z [F, S, n]."""
        b = (np.asarray(windows) % WPD) // BUCKET
        med = self.median[:, b, :].transpose(2, 0, 1)                      # [F, S, n]
        sc = self.scale[:, b, :].transpose(2, 0, 1)
        return ((X - med) / sc).astype(np.float32)

    def z_single(self, x, hour):
        """x: [F, S] raw for one window at hour-of-day `hour` -> z [F, S]."""
        b = (hour * 4) // BUCKET
        return ((x - self.median[:, b, :].T) / self.scale[:, b, :].T).astype(np.float32)

    def to_dict(self):
        return dict(median=self.median, scale=self.scale)


def directional(Z):
    """Z [F, ...] -> signed so that positive always means 'bad'."""
    d = _DIR.reshape((-1,) + (1,) * (Z.ndim - 1))
    return np.where(d == 0, np.abs(Z), Z * d)


def domain_scores(Z):
    """Z [F, ...] -> [N_DOM, ...]  (max directional z inside each domain)."""
    D = directional(Z)
    return np.stack([D[DOM_SIGNAL_IDX[d]].max(axis=0) for d in DOMAIN_NAMES], axis=0)


def _onset(Dwin):
    """Dwin [n, L, N_DOM] -> windows since each domain FIRST went above threshold inside the lookback (-1 = never)."""
    above = Dwin > ONSET_THR
    first = np.where(above.any(axis=1), above.argmax(axis=1), -1)         # index of first True along L
    return np.where(first >= 0, (Dwin.shape[1] - 1) - first, -1).astype(np.float32)


def rc_features(Zwin, Dwin):
    """Root-cause features. Zwin [n, L, F], Dwin [n, L, N_DOM] (last index = current window)."""
    return np.concatenate([Zwin[:, -1], Zwin[:, -2], Zwin[:, -3], Dwin[:, -1], Dwin[:, -2], Dwin[:, -3], _onset(Dwin)], axis=1)


def rc_feature_names():
    n = []
    for tag in ("t", "t-1", "t-2"):
        n += ["z[%s]@%s" % (s, tag) for s in SIGNALS]
    for tag in ("t", "t-1", "t-2"):
        n += ["dom[%s]@%s" % (d, tag) for d in DOMAIN_NAMES]
    n += ["onset[%s]" % d for d in DOMAIN_NAMES]
    return n


def pred_features(Zwin, Dwin):
    """Forecast features: level, 3-window change, 8-window change (trends are what precursors look like)."""
    return np.concatenate([Zwin[:, -1], Zwin[:, -1] - Zwin[:, -4], Zwin[:, -1] - Zwin[:, 0],
                           Dwin[:, -1], Dwin[:, -1] - Dwin[:, -4]], axis=1)


def pred_feature_names():
    return (["z[%s]" % s for s in SIGNALS] + ["d3[%s]" % s for s in SIGNALS] + ["d8[%s]" % s for s in SIGNALS]
            + ["dom[%s]" % d for d in DOMAIN_NAMES] + ["dd3[%s]" % d for d in DOMAIN_NAMES])


def subset_columns(names, domains):
    """Column indices of rc_features that belong to the given domains (used by the ablation study)."""
    sigs = {s for d in domains for s, _ in DOMAINS[d]}
    keep = []
    for i, nm in enumerate(names):
        if nm.startswith("z["):
            if nm[2:nm.index("]")] in sigs:
                keep.append(i)
        elif nm.startswith("dom[") or nm.startswith("onset["):
            if nm[nm.index("[") + 1:nm.index("]")] in domains:
                keep.append(i)
    return keep


def gather(Z, D, s_idx, w_idx, L=LOOKBACK):
    """Pull lookback windows for rows (s_idx, w_idx). Z [F,S,W], D [N_DOM,S,W] -> [n,L,F], [n,L,N_DOM]."""
    ww = np.asarray(w_idx)[:, None] - np.arange(L - 1, -1, -1)[None, :]
    ss = np.asarray(s_idx)[:, None]
    return Z[:, ss, ww].transpose(1, 2, 0), D[:, ss, ww].transpose(1, 2, 0)


def load_windows(path):
    """Load data/windows.npz -> dict with X [F,S,W] raw signals, ex (impact columns) and labels."""
    z = np.load(path, allow_pickle=False)
    sigs = [str(s) for s in z["signals"]]
    assert sigs == SIGNALS, "windows.npz was made with a different signal list; run generate_data.py again"
    X = np.stack([z[s] for s in SIGNALS], axis=0).astype(np.float32)
    ex = {k: z[k] for k in [str(e) for e in z["extra"]]}
    return dict(X=X, ex=ex, label=z["label"], iid=z["iid"], prec=z["prec"], nact=z["nact"],
                sensor=z["sensor_5min"], days=int(z["days"]), seed=int(z["seed"]))
