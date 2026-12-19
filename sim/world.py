"""
sim/world.py
The SIMULATED dark-store world. One `step()` function produces one 15-minute window of signals for every
store at once. The SAME function is used by
  * generate_data.py  (loops over ~17,000 windows to build 6 months of history), and
  * engine/live.py    (one call per tick of the live demo)
so the demo and the training data can never drift apart.

Everything here is synthetic. What is modelled (and what is NOT) is written in docs/PROJECT_REPORT.md.
Incidents change the world through "modifiers" (orders_mult, riders_mult, pack_mult ...). Each incident type
has an `effect()` that says how the modifiers move over time, INCLUDING a precursor phase before the incident
officially starts (a failing compressor draws more current for hours before it stalls). Only some incident
types have precursors; that is deliberate and is what the predictive model is evaluated on.
"""
import numpy as np
from scipy.special import ndtr

WINDOW_MIN = 15
WPD = 96                                   # windows per day
COMPLAINT_CATS = ["spoilage", "late_delivery", "missing_item", "wrong_item", "payment_issue",
                  "damaged_packaging", "rider_behaviour"]
SIGNALS = ["orders", "late_rate", "avg_delivery_min", "cancel_rate", "rider_idle_pct", "riders_active",
           "avg_pack_sec", "nf_rate", "stockouts", "subs_rate", "pay_fail_rate", "gateway_ms",
           "temp_mean", "temp_max", "compressor_amp", "devices_offline", "power_ok",
           "complaints_total", "refunds"] + ["c_" + c for c in COMPLAINT_CATS]
N_SIG = len(SIGNALS)
INCIDENT_TYPES = ["freezer_failure", "rider_shortage", "slow_picking", "inventory_mismatch",
                  "payment_gateway", "power_failure", "demand_surge", "sensor_glitch"]
CLASSES = ["normal"] + INCIDENT_TYPES      # class id 0 = normal, 1.. = incident type
CLASS_ID = {c: i for i, c in enumerate(CLASSES)}
EXTRA = ["ex_late_orders", "ex_cancel_orders", "ex_lost_orders", "ex_complaints", "ex_spoil_inr", "gmv_inr"]

INCIDENT_WEIGHTS = {"freezer_failure": .15, "rider_shortage": .16, "slow_picking": .13, "inventory_mismatch": .12,
                    "payment_gateway": .10, "power_failure": .07, "demand_surge": .12, "sensor_glitch": .15}
DURATION = {"freezer_failure": (8, 24), "rider_shortage": (6, 16), "slow_picking": (6, 16), "inventory_mismatch": (8, 20),
            "payment_gateway": (4, 12), "power_failure": (6, 16), "demand_surge": (6, 14), "sensor_glitch": (1, 3),
            "unknown_anomaly": (8, 20)}
PRECURSOR = {"freezer_failure": (8, 14), "rider_shortage": (2, 4), "slow_picking": (3, 5), "inventory_mismatch": (2, 3),
             "payment_gateway": (3, 5), "power_failure": (0, 0), "demand_surge": (2, 3), "sensor_glitch": (0, 0),
             "unknown_anomaly": (0, 0)}

MOD_DEFAULT = dict(orders_mult=1.0, riders_mult=1.0, pack_mult=1.0, ride_add=0.0, idle_add=0.0, cancel_add=0.0,
                   nf_add=0.0, stock_add=0.0, pay_add=0.0, gw_add=0.0, dev_off=0.0, power_off=0.0,
                   thaw_target=0.0, thaw_k=0.0, comp_stall=0.0, comp_load=0.0, glitch_n=0.0, rider_beh_mult=1.0)
_MULT = {k for k in MOD_DEFAULT if k.endswith("_mult")}
_MAXED = {"dev_off", "power_off", "thaw_target", "thaw_k", "comp_stall", "glitch_n"}

CITIES = {  # city: (lat, lon, [areas])
    "Bhopal": (23.26, 77.41, ["Indrapuri", "MP Nagar", "Arera Colony", "Kolar Road", "Bairagarh"]),
    "Indore": (22.72, 75.86, ["Vijay Nagar", "Palasia", "Rau", "Bhawarkua", "Saket"]),
    "Mumbai": (19.08, 72.88, ["Andheri West", "Powai", "Thane West", "Borivali", "Navi Mumbai"]),
    "Delhi": (28.61, 77.21, ["Saket", "Dwarka", "Rohini", "Lajpat Nagar", "Noida Sec 62"]),
    "Bengaluru": (12.97, 77.59, ["Koramangala", "Indiranagar", "Whitefield", "HSR Layout", "Jayanagar"]),
    "Hyderabad": (17.39, 78.49, ["Gachibowli", "Madhapur", "Kukatpally", "Banjara Hills", "Secunderabad"]),
    "Pune": (18.52, 73.86, ["Kothrud", "Hinjewadi", "Viman Nagar", "Baner", "Hadapsar"]),
    "Chennai": (13.08, 80.27, ["Adyar", "T Nagar", "Velachery", "Anna Nagar", "OMR"]),
    "Kolkata": (22.57, 88.36, ["Salt Lake", "Park Street", "New Town", "Howrah", "Behala"]),
    "Jaipur": (26.91, 75.79, ["Malviya Nagar", "Vaishali Nagar", "Mansarovar", "C Scheme", "Jagatpura"]),
}
HOUR_SHARE = np.array([.008, .004, .003, .003, .004, .008, .02, .04, .05, .045, .045, .06, .075, .07, .05, .045, .045,
                       .05, .06, .075, .08, .07, .05, .02])
HOUR_SHARE = HOUR_SHARE / HOUR_SHARE.sum()
DOW_MULT = np.array([1.0, 1.0, 1.0, 1.02, 1.08, 1.2, 1.18])
SKU_CATEGORIES = ["frozen", "dairy", "bakery", "beverages", "snacks", "fruits_veg", "staples", "personal_care", "household"]


class Profiles:
    """Per-store constants. Built once from a seed so every run gives the same stores."""

    def __init__(self, n_stores=50, seed=7, orders_per_day=600.0, sd_scale=1.0):
        rng = np.random.default_rng(seed)
        self.n = n_stores
        self.store_id = np.arange(1, n_stores + 1)
        names, cities, lat, lon = [], [], [], []
        city_list = list(CITIES)
        for i in range(n_stores):
            city = city_list[i % len(city_list)]
            la, lo, areas = CITIES[city]
            area = areas[(i // len(city_list)) % len(areas)]
            names.append(area)
            cities.append(city)
            lat.append(round(la + rng.normal(0, .03), 4))
            lon.append(round(lo + rng.normal(0, .03), 4))
        self.name, self.city, self.lat, self.lon = names, cities, lat, lon
        self.size = np.clip(rng.lognormal(0, .25, n_stores), .6, 1.6)
        self.setpoint = rng.normal(-19, .5, n_stores)
        ride = rng.normal(4.6, .45, n_stores)
        self.sd_scale = sd_scale             # spread of delivery times; calibrated from real data if the user supplied any
        self.ride_min = np.clip(ride, 3.4, 6.0)
        self.pack_base = rng.normal(95, 8, n_stores)
        self.gw_base = rng.normal(380, 35, n_stores)
        self.aov = rng.normal(330, 35, n_stores)
        self.stock_value = 25000 * self.size * rng.uniform(.8, 1.2, n_stores)     # frozen stock at risk (INR)
        lam = (orders_per_day * self.size)[:, None] * HOUR_SHARE[None, :] / 4.0   # expected orders per 15-min window
        self.lam = lam
        self.lam_peak = lam.max(axis=1) * 1.2
        sm = np.maximum(np.maximum(np.roll(lam, 1, 1), lam), np.roll(lam, -1, 1))
        self.riders_sched = np.maximum(2.0, 1.35 * sm / 1.4)
        self.capacity = (orders_per_day * self.size / 6.5).astype(int)


def neutral(shape):
    return {k: np.full(shape, v, dtype=np.float32) for k, v in MOD_DEFAULT.items()}


def combine(mods, part, idx):
    """Fold one incident's effect `part` (dict of arrays) into the combined `mods` at positions idx."""
    for k, v in part.items():
        if k in _MULT:
            mods[k][idx] *= v
        elif k in _MAXED:
            mods[k][idx] = np.maximum(mods[k][idx], v)
        else:
            mods[k][idx] += v


def effect(itype, k, dur, pre, sev, flavour=0):
    """Modifier values for windows k (array; k<0 = precursor phase, 0<=k<dur = incident running)."""
    k = np.asarray(k, dtype=float)
    on = (k >= 0) & (k < dur)
    ramp = np.where(k < 0, np.clip((k + pre + 1) / (pre + 1.0), 0, 1), 1.0) if pre else np.ones_like(k)
    live = on | ((k < 0) & (k >= -pre))
    if itype == "freezer_failure":
        return dict(comp_load=np.where(live & ~on, 1.4 * sev * ramp, 0.0), comp_stall=np.where(on, 1.0, 0.0),
                    thaw_target=np.where(on, 48.0, np.where(live, 3.0 * sev * ramp, 0.0)), thaw_k=np.where(on, 0.045, 0.0))
    if itype == "rider_shortage":
        level = np.clip(0.55 - 0.25 * (sev - 0.6) / 0.8, 0.28, 0.6)
        r = np.where(on, level, np.where(live, 1 - (1 - level) * ramp * 0.6, 1.0))
        out = dict(riders_mult=r, cancel_add=np.where(on, 0.02 * sev, 0.0))
        if flavour:      # rain: slower rides AND more orders (looks a lot like a demand surge)
            out.update(ride_add=np.where(on, 2.5 * sev, 0.0), orders_mult=np.where(on, 1.25, 1.0))
        return out
    if itype == "slow_picking":
        m = np.where(on, 1.8 + 0.8 * (sev - 0.6) / 0.8, np.where(live, 1 + 0.5 * ramp, 1.0))
        return dict(pack_mult=m, idle_add=np.where(on, 20.0 * sev, np.where(live, 8.0 * ramp, 0.0)))
    if itype == "inventory_mismatch":
        return dict(nf_add=np.where(on, 0.10 + 0.12 * sev, np.where(live, 0.05 * ramp, 0.0)),
                    stock_add=np.where(on, 3.0 * sev, 0.0), pack_mult=np.where(on, 1.2, 1.0))
    if itype == "payment_gateway":
        return dict(pay_add=np.where(on, 0.10 + 0.2 * sev, np.where(live, 0.02 * ramp, 0.0)),
                    gw_add=np.where(on, 1200 + 1800 * (sev - 0.6) / 0.8 + 400, np.where(live, 700 * ramp, 0.0)),
                    orders_mult=np.where(on, 0.7, 1.0))
    if itype == "power_failure":
        return dict(power_off=np.where(on, 1.0, 0.0), dev_off=np.where(on, 2.0 + (sev > 1.0), 0.0),
                    thaw_target=np.where(on, 48.0, 0.0), thaw_k=np.where(on, 0.02, 0.0), comp_stall=np.where(on, 1.0, 0.0),
                    pack_mult=np.where(on, 1.5, 1.0), orders_mult=np.where(on, 0.75, 1.0))
    if itype == "demand_surge":
        m = np.where(on, 2.0 + 1.2 * (sev - 0.6) / 0.8, np.where(live, 1 + 0.4 * ramp, 1.0))
        return dict(orders_mult=m, pack_mult=np.where(on, 1.2, 1.0))
    if itype == "sensor_glitch":
        return dict(glitch_n=np.where(on, float(1 + int(sev * 2) % 3), 0.0))
    if itype == "unknown_anomaly":     # NEVER in training data: used only in the live demo to show escalation
        return dict(orders_mult=np.where(on, 0.08, 1.0), cancel_add=np.where(on, 0.15, 0.0))     # app outage: orders collapse
    raise ValueError("unknown incident type %r" % itype)


def make_incidents(rng, n_stores, n_windows, rate_per_day=0.22, weights=INCIDENT_WEIGHTS, overlap_prob=0.12):
    types = list(weights)
    p = np.array([weights[t] for t in types], float)
    p /= p.sum()
    out, iid = [], 1
    for s in range(n_stores):
        t = int(rng.integers(20, 200))
        last = None
        while t < n_windows - 40:
            itype = types[rng.choice(len(types), p=p)]
            lo, hi = DURATION[itype]
            plo, phi = PRECURSOR[itype]
            dur = int(rng.integers(lo, hi + 1))
            pre = int(rng.integers(plo, phi + 1)) if phi else 0
            start = t
            if last and rng.random() < overlap_prob and last["type"] != itype and last["type"] != "sensor_glitch":
                start = int(last["start"] + rng.integers(1, max(2, last["dur"])))     # starts while the previous one still runs
            inc = dict(iid=iid, store=s, type=itype, start=start, dur=dur, pre=pre,
                       sev=float(rng.uniform(.6, 1.4)), flavour=int(rng.random() < .4))
            out.append(inc)
            iid += 1
            last = inc
            t = start + dur + int(rng.exponential(WPD / rate_per_day * 0.9)) + 6
    return out


def build_schedule(incidents, n_stores, n_windows):
    """Turn the incident list into modifier arrays [S, W] plus ground-truth labels."""
    mods = neutral((n_stores, n_windows))
    label = np.zeros((n_stores, n_windows), np.int8)
    iid = np.zeros((n_stores, n_windows), np.int32)
    prec = np.zeros((n_stores, n_windows), np.int8)
    n_active = np.zeros((n_stores, n_windows), np.int8)
    for inc in incidents:
        a, b = max(0, inc["start"] - inc["pre"]), min(n_windows, inc["start"] + inc["dur"])
        if b <= a:
            continue
        w = np.arange(a, b)
        combine(mods, effect(inc["type"], w - inc["start"], inc["dur"], inc["pre"], inc["sev"], inc["flavour"]),
                (inc["store"], w))
    for inc in sorted(incidents, key=lambda i: -i["start"]):       # earliest start is written last = primary cause
        a, b = max(0, inc["start"]), min(n_windows, inc["start"] + inc["dur"])
        if b > a:
            label[inc["store"], a:b] = CLASS_ID[inc["type"]]
            iid[inc["store"], a:b] = inc["iid"]
            n_active[inc["store"], a:b] += 1
        pa, pb = max(0, inc["start"] - inc["pre"]), min(n_windows, inc["start"])
        if pb > pa and inc["type"] != "sensor_glitch":
            sl = prec[inc["store"], pa:pb]
            sl[sl == 0] = CLASS_ID[inc["type"]]
    return mods, label, iid, prec, n_active


def init_state(P, rng):
    return dict(dT=np.zeros(P.n), spoil_peak=np.zeros(P.n), prev_orders=P.lam[:, 12].copy(), prev_spoil=np.zeros(P.n))


def _expect(P, hour, dow, m):
    lam = P.lam[:, hour] * DOW_MULT[dow] * m["orders_mult"]
    riders = np.maximum(1.0, P.riders_sched[:, hour] * m["riders_mult"])
    u = lam / (riders * 1.4)
    pack = P.pack_base * (1 + 0.20 * np.clip(lam / P.lam_peak, 0, 3)) * m["pack_mult"]
    wait = 14.0 * np.maximum(0, u - 0.78)
    mean_del = pack / 60.0 + P.ride_min + m["ride_add"] + wait
    sd = (2.0 + 0.15 * wait) * P.sd_scale
    late_p = 1 - ndtr((10.0 - mean_del) / sd)
    cancel_p = np.clip(0.006 + 0.10 * np.maximum(0, late_p - 0.08) + m["cancel_add"], 0, 0.9)
    return dict(lam=lam, riders=riders, u=u, pack=pack, mean_del=mean_del, late_p=late_p, cancel_p=cancel_p)


def _expected_complaints(orders, late_p, nf, subs, pf, cancel_p, spoil, rider_mult):
    return np.stack([orders * (0.0003 + 0.22 * spoil * 0.35 / 1.0), orders * (0.0012 + 0.14 * late_p),
                     orders * (0.001 + 0.12 * nf), orders * (0.001 + 0.10 * subs), orders * (0.0005 + 0.25 * pf),
                     orders * 0.0012, orders * (0.0006 + 0.04 * cancel_p) * rider_mult], axis=0)


def step(state, rng, hour, dow, m, P):
    """Simulate ONE 15-minute window for all stores. m = modifier dict of [S] arrays.
    Returns (obs, extra, subreadings): obs has one [S] array per SIGNALS name."""
    S = P.n
    e = _expect(P, hour, dow, m)
    n0 = e["lam"]
    orders = rng.poisson(np.maximum(n0, 0)).astype(float)
    n = np.maximum(orders, 1.0)
    late = rng.binomial(orders.astype(int), np.clip(e["late_p"], 0, 1))
    canc = rng.binomial(orders.astype(int), e["cancel_p"])
    late_rate = late / n
    cancel_rate = canc / n
    avg_del = e["mean_del"] + rng.normal(0, 1.2, S) / np.sqrt(n)
    riders_active = np.maximum(0, np.round(e["riders"] * (1 + 0.06 * rng.normal(size=S))))
    idle = np.clip(100 * np.clip(1 - e["u"], 0, 1) + m["idle_add"] + rng.normal(0, 3, S), 0, 100)
    pack = e["pack"] * np.exp(rng.normal(0, 0.04, S))
    items = np.maximum(orders * 4, 1)
    p_nf = np.clip(0.015 + m["nf_add"], 0, .6)
    nf_rate = rng.binomial(items.astype(int), p_nf) / items
    subs_rate = np.clip(0.02 + 0.6 * m["nf_add"] + rng.normal(0, .01, S), 0, 1)
    stockouts = rng.poisson(np.maximum(0.25 + m["stock_add"], 0)).astype(float)
    att = np.maximum(orders * 1.05, 1)
    p_pf = np.clip(0.012 + m["pay_add"], 0, .9)
    pay_fail = rng.binomial(att.astype(int), p_pf) / att
    gateway = P.gw_base * np.exp(rng.normal(0, .1, S)) + m["gw_add"] * (1 + .1 * rng.normal(size=S))
    dev_off = np.minimum(3, rng.poisson(0.02, S) + np.round(m["dev_off"]))
    power_ok = np.where(m["power_off"] > 0.5, 0.0, 1.0)

    # freezer: true temperature offset dT follows a first-order thaw / cool-down; the sensor reads it with noise
    target = m["thaw_target"]
    k = np.where(target > state["dT"], np.where(m["thaw_k"] > 0, m["thaw_k"], 0.15), 0.30)
    state["dT"] = state["dT"] + k * (target - state["dT"])
    dT = state["dT"]
    phase = rng.uniform(0, 2 * np.pi, (S, 3))
    door = rng.random((S, 3)) < 0.10
    sub = (P.setpoint[:, None] + dT[:, None] + 0.8 * np.sin(phase) + rng.normal(0, .25, (S, 3))
           + door * rng.normal(2.5, 1.0, (S, 3)))
    gl = m["glitch_n"]
    for j in range(3):                                   # a glitching sensor reports nonsense for the first few readings
        bad = gl > j
        if bad.any():
            sub[bad, j] = rng.uniform(-3, 6, bad.sum())
    temp_mean, temp_max = sub.mean(axis=1), sub.max(axis=1)
    amp = (2.6 + 0.05 * rng.normal(size=S) * 5 + 0.1 * door.sum(axis=1) + m["comp_load"]) * np.where(m["comp_stall"] > .5, 0.0, 1.0)
    amp = np.where(m["comp_stall"] > .5, np.abs(rng.normal(0.15, .08, S)) * (m["power_off"] < .5), amp)

    # complaints arrive with a one-window lag after the cause; spoilage depends on the TRUE thaw level
    spoil = np.clip((P.setpoint + dT - (-12.0)) / 10.0, 0, 1)
    lam_c = _expected_complaints(state["prev_orders"], late_rate, p_nf, subs_rate, p_pf, cancel_rate,
                                 state["prev_spoil"], m["rider_beh_mult"])
    lam_c[1] = orders * (0.0012 + 0.14 * late_rate)       # late complaints follow the window's own late rate
    cats = rng.poisson(np.maximum(lam_c, 0)).astype(float)
    total = cats.sum(axis=0)
    refunds = rng.poisson(np.maximum(0.7 * (total - cats[6]), 0)).astype(float)

    # ground-truth excess impact (expected values with and without the incident modifiers)
    m0 = {k2: np.full(S, v) for k2, v in MOD_DEFAULT.items()}
    e0 = _expect(P, hour, dow, m0)
    c_with = _expected_complaints(orders, e["late_p"], p_nf, 0.02 + 0.6 * m["nf_add"], p_pf, e["cancel_p"], spoil, m["rider_beh_mult"]).sum(0)
    c_base = _expected_complaints(orders, e0["late_p"], 0.015, 0.02, 0.012, e0["cancel_p"], 0.0, 1.0).sum(0)
    peak = np.maximum(state["spoil_peak"], spoil)
    ex_spoil = np.where(spoil > 0.02, (peak - state["spoil_peak"]) * P.stock_value, 0.0)
    state["spoil_peak"] = np.where(spoil < 0.02, 0.0, peak)
    extra = dict(ex_late_orders=np.maximum(0, orders * (e["late_p"] - e0["late_p"])),
                 ex_cancel_orders=np.maximum(0, orders * (e["cancel_p"] - e0["cancel_p"])),
                 ex_lost_orders=np.maximum(0, e0["lam"] - n0),
                 ex_complaints=np.maximum(0, c_with - c_base), ex_spoil_inr=ex_spoil, gmv_inr=orders * P.aov)
    state["prev_orders"], state["prev_spoil"] = orders.copy(), spoil.copy()

    obs = dict(orders=orders, late_rate=late_rate, avg_delivery_min=avg_del, cancel_rate=cancel_rate,
               rider_idle_pct=idle, riders_active=riders_active, avg_pack_sec=pack, nf_rate=nf_rate, subs_rate=subs_rate,
               stockouts=stockouts, pay_fail_rate=pay_fail, gateway_ms=gateway, temp_mean=temp_mean, temp_max=temp_max,
               compressor_amp=amp, devices_offline=dev_off, power_ok=power_ok, complaints_total=total, refunds=refunds)
    for i, c in enumerate(COMPLAINT_CATS):
        obs["c_" + c] = cats[i]
    return obs, extra, sub


def window_clock(w, start_dow=0):
    """Window index -> (hour of day, day of week)."""
    return (w % WPD) // 4, (w // WPD + start_dow) % 7
