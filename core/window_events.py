"""core/window_events.py: turns one 15-minute window of summary numbers into events for the unified `events` table.
Used by the live engine and by load_to_db.py. The window numbers are aggregates, so the events are a faithful SUMMARY
(counts and averages), not a replay of individual orders."""


def window_events(store_id, ts, o):
    """o: dict signal -> float for one store and window. Returns a list of event dicts (about 5 to 25)."""
    meta = {"synthetic": True}
    evs = [dict(source="machine", store_id=store_id, ts=ts, event_type="temperature", entity_id="1", value=o["temp_mean"], metadata=meta),
           dict(source="picking", store_id=store_id, ts=ts, event_type="pack_time", entity_id="1", value=o["avg_pack_sec"], metadata=meta),
           dict(source="payment", store_id=store_id, ts=ts, event_type="gateway_latency", value=o["gateway_ms"], metadata=meta),
           dict(source="order", store_id=store_id, ts=ts, event_type="placed", value=o["orders"], metadata=meta),
           dict(source="rider", store_id=store_id, ts=ts, event_type="delivered", entity_id="1", value=o["avg_delivery_min"], metadata=meta)]
    evs += [dict(source="order", store_id=store_id, ts=ts, event_type="complaint", metadata=meta)] * int(min(o["complaints_total"], 10))
    evs += [dict(source="payment", store_id=store_id, ts=ts, event_type="failure", metadata=meta)] * int(round(min(o["pay_fail_rate"] * max(o["orders"], 1), 10)))
    evs += [dict(source="payment", store_id=store_id, ts=ts, event_type="success", metadata=meta)] * int(min(max(o["orders"], 0), 5))
    if o.get("devices_offline", 0) > 0:
        evs.append(dict(source="machine", store_id=store_id, ts=ts, event_type="device_offline", entity_id="2", metadata=meta))
    if o.get("stockouts", 0) > 0:
        evs += [dict(source="inventory", store_id=store_id, ts=ts, event_type="stock_out", entity_id="sku", metadata=meta)] * int(min(o["stockouts"], 5))
    return evs
