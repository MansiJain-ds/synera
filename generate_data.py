"""
generate_data.py
Builds the synthetic multi-domain dark-store dataset (reproducible: same --seed gives identical data).

    python generate_data.py                 # 50 stores x 180 days (about 1 minute)
    python generate_data.py --days 60       # smaller / faster

Writes to data/:
  windows.npz            all 15-minute windows: 26 signals + ground-truth labels + excess-impact columns (training data)
  stores.csv, skus.csv.gz, riders.csv, incidents.csv, complaints.csv.gz, orders_sample.csv.gz,
  sensor_5min_sample.csv.gz, data_summary.json
REAL DATA HOOKS (optional, see data/README_DATA.md): data/real/delivery_times.csv, data/real/products.csv
"""
import argparse
import gzip
import json
import os
import time
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from sim import text as simtext
from sim import world as W

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
START = datetime(2026, 1, 5, 0, 0)       # a Monday


def real_delivery_dispersion():
    """If data/real/delivery_times.csv (column 'minutes') exists, use its coefficient of variation to set the spread
    of simulated delivery times. Only the SPREAD is calibrated (real food-delivery times are ~3x longer than a
    10-minute quick-commerce promise, so the level is not comparable)."""
    p = os.path.join(DATA, "real", "delivery_times.csv")
    if not os.path.exists(p):
        return 1.0, None
    try:
        v = pd.read_csv(p)["minutes"].astype(float)
        v = v[(v > 0) & (v < 240)]
        if len(v) < 500:
            return 1.0, "real file too small (%d rows), ignored" % len(v)
        cv = float(v.std() / v.mean())
        return float(np.clip(cv / 0.31, 0.6, 1.8)), "calibrated from %d real rows (cv=%.3f)" % (len(v), cv)
    except Exception as exc:
        return 1.0, "real file unreadable: %s" % exc


def make_skus(rng, n=540):
    items = {"frozen": ["Vanilla Ice Cream", "Chocolate Ice Cream", "Kulfi", "Frozen Momos", "Frozen Sweet Corn", "Frozen Peas", "Frozen Paratha", "French Fries", "Chicken Nuggets", "Frozen Pizza"],
             "dairy": ["Milk", "Curd", "Paneer", "Butter", "Cheese Slices", "Buttermilk", "Ghee", "Cream"],
             "bakery": ["Bread", "Croissant", "Garlic Bread", "Pav", "Muffin", "Burger Bun", "Rusk", "Cake Slice"],
             "beverages": ["Cold Coffee", "Orange Juice", "Mineral Water", "Coconut Water", "Cola", "Lemon Soda", "Iced Tea", "Energy Drink"],
             "snacks": ["Potato Chips", "Namkeen", "Biscuits", "Chocolate Bar", "Popcorn", "Nachos", "Cookies", "Roasted Makhana"],
             "fruits_veg": ["Banana", "Apple", "Tomato", "Onion", "Potato", "Spinach", "Capsicum", "Lemon", "Mango", "Grapes"],
             "staples": ["Atta", "Basmati Rice", "Toor Dal", "Sugar", "Salt", "Cooking Oil", "Poha", "Besan"],
             "personal_care": ["Shampoo", "Soap", "Toothpaste", "Face Wash", "Deodorant", "Handwash", "Sanitary Pads", "Body Lotion"],
             "household": ["Detergent", "Dishwash Gel", "Floor Cleaner", "Garbage Bags", "Tissue Roll", "Batteries", "Light Bulb", "Matchbox"]}
    price = {"frozen": (60, 260), "dairy": (25, 140), "bakery": (30, 120), "beverages": (20, 120), "snacks": (10, 180),
             "fruits_veg": (20, 160), "staples": (30, 480), "personal_care": (50, 380), "household": (30, 350)}
    shelf = {"frozen": 180, "dairy": 5, "bakery": 3, "beverages": 120, "snacks": 90, "fruits_veg": 6, "staples": 365, "personal_care": 540, "household": 720}
    brands = ["Amul", "Mother Dairy", "Britannia", "Tata", "ITC", "Nestle", "Haldiram", "Fresh Co", "Daily Pick", "Kwality", "Everyday", "Farm Fresh", "Home Basics", "Pure Choice", "Metro"]
    sizes = ["100g", "200g", "250g", "500g", "1 kg", "1 L", "2 pack", "family pack"]
    real = os.path.join(DATA, "real", "products.csv")
    if os.path.exists(real):
        try:
            r = pd.read_csv(real)
            if {"name", "category", "price_inr"} <= set(r.columns) and len(r) >= 50:
                r = r.head(2000).copy()
                r["shelf_life_days"] = r["category"].map(shelf).fillna(90)
                r["needs_cold_chain"] = r["category"].isin(["frozen", "dairy"]).astype(int)
                r.insert(0, "sku_id", range(1, len(r) + 1))
                r["source"] = "real_file"
                return r[["sku_id", "name", "category", "price_inr", "shelf_life_days", "needs_cold_chain", "source"]]
        except Exception:
            pass
    rows, seen = [], set()
    cats = list(items)
    while len(rows) < n:
        c = cats[len(rows) % len(cats)]
        nm = "%s %s %s" % (rng.choice(brands), rng.choice(items[c]), rng.choice(sizes))
        if nm in seen:
            continue
        seen.add(nm)
        lo, hi = price[c]
        rows.append((len(rows) + 1, nm, c, round(float(rng.uniform(lo, hi)), 0), shelf[c], int(c in ("frozen", "dairy")), "synthetic"))
    return pd.DataFrame(rows, columns=["sku_id", "name", "category", "price_inr", "shelf_life_days", "needs_cold_chain", "source"])


def make_riders(rng, P, n=320):
    first = ["Amit", "Rahul", "Suresh", "Vikram", "Deepak", "Manoj", "Sanjay", "Ravi", "Ajay", "Pankaj", "Imran", "Sandeep", "Arjun", "Karan", "Nitin", "Faisal", "Rohit", "Anil", "Mohit", "Sachin"]
    last = ["Sharma", "Verma", "Yadav", "Khan", "Patil", "Singh", "Gupta", "Reddy", "Das", "Joshi", "Mishra", "Nair", "Chauhan", "Pawar", "Ali"]
    stores = rng.choice(P.store_id, n, p=P.size / P.size.sum())
    return pd.DataFrame({"rider_id": np.arange(1, n + 1), "store_id": stores,
                         "name": ["%s %s" % (rng.choice(first), rng.choice(last)) for _ in range(n)],
                         "vehicle": rng.choice(["bike", "scooter", "ev_bike"], n, p=[.5, .35, .15]),
                         "joined": [(START - timedelta(days=int(d))).date().isoformat() for d in rng.integers(10, 900, n)]})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stores", type=int, default=50)
    ap.add_argument("--days", type=int, default=180)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--orders-per-day", type=float, default=600.0)
    ap.add_argument("--orders-sample", type=int, default=60000)
    ap.add_argument("--out", default=DATA)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    rng = np.random.default_rng(a.seed)
    sd_scale, note = real_delivery_dispersion()
    P = W.Profiles(a.stores, a.seed, a.orders_per_day, sd_scale)
    Wn = a.days * W.WPD
    incidents = W.make_incidents(rng, a.stores, Wn)
    mods, label, iid, prec, nact = W.build_schedule(incidents, a.stores, Wn)
    state = W.init_state(P, rng)
    sig = {k: np.zeros((a.stores, Wn), np.float32) for k in W.SIGNALS + W.EXTRA}
    sub5 = np.zeros((a.stores, Wn, 3), np.float32)
    miss = rng.random((a.stores, Wn, 3)) < 0.005                      # sensor dropouts (NaN) in the raw 5-min series
    print("simulating %d stores x %d windows ..." % (a.stores, Wn))
    for w in range(Wn):
        h, d = W.window_clock(w)
        obs, ex, sub = W.step(state, rng, h, d, {k: v[:, w] for k, v in mods.items()}, P)
        for k in W.SIGNALS:
            sig[k][:, w] = obs[k]
        for k in W.EXTRA:
            sig[k][:, w] = ex[k]
        sub5[:, w, :] = sub
    sub5[miss] = np.nan

    np.savez_compressed(os.path.join(a.out, "windows.npz"), label=label, iid=iid, prec=prec, nact=nact, sensor_5min=sub5,
                        signals=np.array(W.SIGNALS), extra=np.array(W.EXTRA), classes=np.array(W.CLASSES),
                        seed=a.seed, days=a.days, **sig)
    # --- tables
    stores = pd.DataFrame({"store_id": P.store_id, "name": P.name, "city": P.city, "lat": P.lat, "lon": P.lon,
                           "capacity_orders_per_hour": P.capacity, "setpoint_c": P.setpoint.round(2), "size_factor": P.size.round(3)})
    stores.to_csv(os.path.join(a.out, "stores.csv"), index=False)
    skus = make_skus(rng)
    skus.to_csv(os.path.join(a.out, "skus.csv.gz"), index=False, compression="gzip")
    riders = make_riders(rng, P)
    riders.to_csv(os.path.join(a.out, "riders.csv"), index=False)
    inc = pd.DataFrame(incidents)
    inc["store_id"] = inc["store"] + 1
    inc["start_ts"] = [(START + timedelta(minutes=15 * int(s))).isoformat() for s in inc["start"]]
    inc["end_ts"] = [(START + timedelta(minutes=15 * int(s + d))).isoformat() for s, d in zip(inc["start"], inc["dur"])]
    inc["start_window"], inc["duration_windows"] = inc["start"], inc["dur"]
    inc["is_false_alarm"] = (inc["type"] == "sensor_glitch").astype(int)
    inc[["iid", "store_id", "type", "start_window", "duration_windows", "pre", "sev", "flavour", "start_ts", "end_ts", "is_false_alarm"]] \
        .rename(columns={"iid": "incident_id", "pre": "precursor_windows", "sev": "severity", "flavour": "rain_flavour"}) \
        .to_csv(os.path.join(a.out, "incidents.csv"), index=False)

    # --- complaints with text (counts per window come from the simulation, so text volume matches the signals)
    trng = np.random.default_rng(a.seed + 1)
    rows = []
    for ci, cat in enumerate(W.COMPLAINT_CATS):
        s_idx, w_idx = np.nonzero(sig["c_" + cat])
        for s, w in zip(s_idx, w_idx):
            for _ in range(int(sig["c_" + cat][s, w])):
                txt, lab, lang, tid = simtext.make_one(trng, cat)
                rows.append((int(P.store_id[s]), (START + timedelta(minutes=15 * int(w) + float(trng.uniform(0, 15)))).isoformat(timespec="seconds"),
                             txt, lab, cat, lang, tid))
    comp = pd.DataFrame(rows, columns=["store_id", "ts", "text", "label", "true_category", "language", "template_id"]).sort_values("ts")
    comp.insert(0, "complaint_id", np.arange(1, len(comp) + 1))
    comp.to_csv(os.path.join(a.out, "complaints.csv.gz"), index=False, compression="gzip")

    # --- order-level SAMPLE (the full simulation is at window level: millions of orders are represented as counts)
    flat_orders = sig["orders"].ravel()
    p = flat_orders / flat_orders.sum()
    pick = rng.choice(flat_orders.size, a.orders_sample, p=p)
    ps, pw = np.unravel_index(pick, (a.stores, Wn))
    late_rate = sig["late_rate"][ps, pw]
    mean_del = sig["avg_delivery_min"][ps, pw]
    late = rng.random(a.orders_sample) < late_rate
    dm = np.where(late, rng.uniform(10.1, 10.1 + 2 * np.maximum(mean_del - 6, 1) + 3, a.orders_sample), np.clip(rng.normal(np.minimum(mean_del, 9.5), 1.3, a.orders_sample), 3, 10.0))
    canc = rng.random(a.orders_sample) < sig["cancel_rate"][ps, pw]
    orders = pd.DataFrame({"order_id": np.arange(1, a.orders_sample + 1), "store_id": P.store_id[ps],
                           "placed_at": [(START + timedelta(minutes=15 * int(w) + float(rng.uniform(0, 15)))).isoformat(timespec="seconds") for w in pw],
                           "delivery_minutes": np.where(canc, np.nan, dm).round(1), "status": np.where(canc, "cancelled", "delivered"),
                           "total_inr": np.clip(rng.normal(P.aov[ps], 90), 49, 1500).round(0), "late": (late & ~canc).astype(int),
                           "rider_id": rng.integers(1, len(riders) + 1, a.orders_sample), "customer_id": rng.integers(1, 90000, a.orders_sample)})
    orders.sort_values("placed_at").to_csv(os.path.join(a.out, "orders_sample.csv.gz"), index=False, compression="gzip")

    # --- 5-minute sensor sample for 5 stores x 21 days (easy to open in Excel)
    ss, ww = np.meshgrid(np.arange(5), np.arange(21 * W.WPD * 3), indexing="ij")
    flat = sub5[:5, :21 * W.WPD, :].reshape(5, -1)
    sens = pd.DataFrame({"store_id": (ss + 1).ravel(), "ts": [(START + timedelta(minutes=5 * int(i))).isoformat() for i in ww.ravel()],
                         "temperature_c": flat.ravel().round(2)})
    sens.to_csv(os.path.join(a.out, "sensor_5min_sample.csv.gz"), index=False, compression="gzip")

    summary = dict(seed=a.seed, stores=a.stores, days=a.days, windows=Wn, window_minutes=W.WINDOW_MIN,
                   skus=int(len(skus)), riders=int(len(riders)), incidents=int(len(inc)),
                   incidents_by_type=inc["type"].value_counts().to_dict(),
                   complaints=int(len(comp)), complaints_by_language=comp["language"].value_counts().to_dict(),
                   complaints_by_category=comp["label"].value_counts().to_dict(),
                   simulated_orders_total=int(sig["orders"].sum()), orders_sample_rows=int(len(orders)),
                   sensor_readings_5min=int(sub5.size), sensor_missing_pct=round(float(np.isnan(sub5).mean() * 100), 3),
                   overlapping_incident_windows=int((nact > 1).sum()), delivery_calibration=note or "synthetic only (no real file)",
                   generated_in_seconds=round(time.time() - t0, 1), data_is_synthetic=True)
    json.dump(summary, open(os.path.join(a.out, "data_summary.json"), "w"), indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
