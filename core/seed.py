"""core/seed.py: put the 6 demo dark stores into the unified layer (phase B replaces this with 50+ generated stores)."""
from sqlalchemy import select

from core.models import Session, Store, ensure_db

COORDS = {101: (23.2599, 77.4126), 102: (23.2332, 77.4346), 103: (22.7533, 75.8937),
          104: (12.9352, 77.6245), 105: (19.1363, 72.8277), 106: (28.5245, 77.2066)}


def seed_demo_stores():
    import database                      # legacy module holds the 6 store names
    ensure_db()
    with Session() as s:
        have = {row[0] for row in s.execute(select(Store.id))}
        for sid, area, city in database.STORES:
            if sid not in have:
                lat, lon = COORDS.get(sid, (None, None))
                s.add(Store(id=sid, name=area, city=city, lat=lat, lon=lon))
        s.commit()


def seed_generated_stores(csv_path):
    """Load the 50 generated stores (data/stores.csv) into the unified layer so events and Store 360 can refer to them."""
    import os

    import pandas as pd
    if not os.path.exists(csv_path):
        return 0
    ensure_db()
    df = pd.read_csv(csv_path)
    with Session() as s:
        have = {row[0] for row in s.execute(select(Store.id))}
        n = 0
        for r in df.itertuples():
            if int(r.store_id) not in have:
                s.add(Store(id=int(r.store_id), name=str(r.name), city=str(r.city), lat=float(r.lat), lon=float(r.lon),
                            capacity_orders_per_hour=int(r.capacity_orders_per_hour)))
                n += 1
        s.commit()
    return n
