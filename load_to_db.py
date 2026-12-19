"""
load_to_db.py  -  bulk-loads part of the generated history into the unified `events` table (so /store360 has data to show).
    python load_to_db.py --stores 1,2,3 --days 2 --end-day 120        # 2 days ending at day 120, for stores 1-3
Then open  http://localhost:5000/store360?as_of=2026-05-04T12:00:00  (any time inside the loaded range).
The loaded numbers are SYNTHETIC window summaries. Real data goes through /api/ingest/* or core/mqtt_bridge.py instead.
"""
import argparse
import os
from datetime import datetime, timedelta

import numpy as np

from core.ingest import ingest_events
from core.models import ensure_db
from core.seed import seed_generated_stores
from core.window_events import window_events
from engine import features as F
from sim.world import SIGNALS, WPD

HERE = os.path.dirname(os.path.abspath(__file__))
START = datetime(2026, 1, 5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stores", default="1,2,3")
    ap.add_argument("--days", type=int, default=2)
    ap.add_argument("--end-day", type=int, default=120)
    ap.add_argument("--data", default=os.path.join(HERE, "data"))
    a = ap.parse_args()
    ensure_db()
    seed_generated_stores(os.path.join(a.data, "stores.csv"))
    d = F.load_windows(os.path.join(a.data, "windows.npz"))
    X = d["X"]
    stores = [int(x) for x in a.stores.split(",")]
    lo, hi = max(0, (a.end_day - a.days) * WPD), min(X.shape[2], a.end_day * WPD)
    total = bad = 0
    for sid in stores:
        batch = []
        for w in range(lo, hi):
            o = {k: float(X[i, sid - 1, w]) for i, k in enumerate(SIGNALS)}
            batch += window_events(sid, (START + timedelta(minutes=15 * w)).isoformat(), o)
            if len(batch) >= 4500:
                r = ingest_events(batch, actor="load_to_db")
                total, bad = total + r["accepted"], bad + r["rejected"]
                batch = []
        if batch:
            r = ingest_events(batch, actor="load_to_db")
            total, bad = total + r["accepted"], bad + r["rejected"]
    print("loaded %d events (%d rejected) for stores %s, windows %d..%d" % (total, bad, stores, lo, hi))
    print("try: /store360?as_of=%s" % (START + timedelta(minutes=15 * hi)).isoformat())


if __name__ == "__main__":
    main()
