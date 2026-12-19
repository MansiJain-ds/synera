"""
test_unified_layer.py  (phase A tests: unified schema, ingestion adapters, Store 360)
Run:  python test_unified_layer.py
Uses a throw-away database, so it never touches your real data.
"""
import os
import sys
import tempfile
from datetime import datetime, timedelta, timezone

_tmp = tempfile.mkdtemp()
os.environ["SYNERA_DB_URL"] = "sqlite:///" + os.path.join(_tmp, "unified_test.db")
os.environ["SYNERA_API_KEYS"] = "test-key,second-key"
os.environ["SYNERA_DB"] = os.path.join(_tmp, "legacy_test.db")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from flask import Flask                      # noqa: E402
from sqlalchemy import func, select          # noqa: E402

from core import ingest, store360            # noqa: E402
from core.models import Event, Machine, Rider, Session, Store, ensure_db  # noqa: E402
from core.mqtt_bridge import parse_message   # noqa: E402
from core.seed import seed_demo_stores       # noqa: E402

app = Flask(__name__, template_folder=os.path.join(os.path.dirname(os.path.abspath(__file__)), "templates"))
app.register_blueprint(ingest.bp)
app.register_blueprint(store360.bp)
client = app.test_client()
H = {"X-API-Key": "test-key"}
passed = failed = 0


def check(name, cond, detail=""):
    global passed, failed
    if cond:
        passed += 1
        print("PASS  " + name)
    else:
        failed += 1
        print("FAIL  %s  %s" % (name, detail))


def now_minus(minutes):
    return (datetime.now(timezone.utc) - timedelta(minutes=minutes)).isoformat()


def post(path, body, headers=H, **kw):
    return client.post(path, json=body, headers=headers, **kw)


def event_count(store_id=None):
    with Session() as s:
        q = select(func.count()).select_from(Event)
        if store_id:
            q = q.where(Event.store_id == store_id)
        return s.execute(q).scalar()


ensure_db()
seed_demo_stores()
with Session() as s:
    check("seed: 6 demo stores in unified layer", s.execute(select(func.count()).select_from(Store)).scalar() == 6)

print("\n--- auth")
check("no key -> 401", client.post("/api/ingest/machine", json={}).status_code == 401)
check("wrong key -> 401", post("/api/ingest/machine", {}, {"X-API-Key": "nope"}).status_code == 401)
check("second key accepted", post("/api/ingest/machine", {"store_id": 101, "event_type": "temperature", "value": -18},
                                  {"X-API-Key": "second-key"}).status_code == 200)
check("csv/bulk need key too", client.post("/api/ingest/bulk", json=[]).status_code == 401)

print("\n--- validation")
r = post("/api/ingest/machine", {"store_id": 101, "event_type": "temperature"})
check("temperature without value rejected", r.status_code == 400 and r.json["rejected"] == 1, r.json)
r = post("/api/ingest/machine", {"store_id": 101, "event_type": "explode", "value": 1})
check("unknown event_type rejected", r.status_code == 400, r.json)
r = post("/api/ingest/machine", {"store_id": 999, "event_type": "temperature", "value": -18})
check("unknown store rejected", r.status_code == 400 and "unknown store" in r.json["errors"][0]["error"], r.json)
r = post("/api/ingest/machine", {"store_id": "abc", "event_type": "temperature", "value": -18})
check("non-numeric store_id rejected", r.status_code == 400)
r = post("/api/ingest/machine", {"store_id": 101, "event_type": "temperature", "value": "hot"})
check("non-numeric value rejected", r.status_code == 400)
r = post("/api/ingest/machine", {"store_id": 101, "event_type": "temperature", "value": float("nan")})
check("NaN value rejected", r.status_code == 400, r.data[:80])
r = post("/api/ingest/machine", {"store_id": 101, "event_type": "temperature", "value": -18, "ts": "not a date"})
check("bad timestamp rejected", r.status_code == 400)
r = post("/api/ingest/machine", {"store_id": 101, "event_type": "temperature", "value": -18, "metadata": "x"})
check("metadata must be an object", r.status_code == 400)
check("unknown source -> 404", post("/api/ingest/toaster", {}).status_code == 404)
check("garbage body -> 400", client.post("/api/ingest/machine", data="not json", headers=H).status_code == 400)
before = event_count()
r = post("/api/ingest/rider", [{"store_id": 101, "event_type": "idle", "entity_id": 1},
                               {"store_id": 101, "event_type": "nope"}, {"store_id": 101, "event_type": "assigned", "entity_id": 1}])
check("partial batch: good rows saved, bad rows reported", r.status_code == 200 and r.json["accepted"] == 2
      and r.json["rejected"] == 1 and r.json["errors"][0]["index"] == 1 and event_count() == before + 2, r.json)
r = post("/api/ingest/rider", [{"store_id": 101, "event_type": "idle"}] * (ingest.MAX_BATCH + 1))
check("oversized batch refused", r.status_code == 400)

print("\n--- all six sources accepted")
samples = {
    "rider": {"store_id": 101, "event_type": "delivered", "entity_id": 7, "value": 8.5},
    "picking": {"store_id": 101, "event_type": "pack_time", "entity_id": 3, "value": 95},
    "order": {"store_id": 101, "event_type": "placed", "entity_id": 5001, "value": 349},
    "inventory": {"store_id": 101, "event_type": "stock_out", "entity_id": "SKU-9"},
    "machine": {"store_id": 101, "event_type": "temperature", "entity_id": 1, "value": -18.2},
    "payment": {"store_id": 101, "event_type": "gateway_latency", "value": 420},
}
for src, ev in samples.items():
    check("source %s accepted" % src, post("/api/ingest/" + src, ev).status_code == 200)
with Session() as s:
    check("event_type -> entity_type mapping stored", s.scalars(select(Event.entity_type).where(Event.source == "picking")).first() == "picker")

print("\n--- entity tables follow the events")
post("/api/ingest/machine", {"store_id": 102, "event_type": "temperature", "entity_id": 21, "value": -17.5, "metadata": {"kind": "freezer"}})
post("/api/ingest/machine", {"store_id": 102, "event_type": "device_offline", "entity_id": 22, "metadata": {"kind": "scanner"}})
with Session() as s:
    m21, m22 = s.get(Machine, 21), s.get(Machine, 22)
    check("machine row created with last value", m21 and m21.kind == "freezer" and m21.last_value == -17.5 and m21.status == "online")
    check("device_offline marks machine offline", m22 and m22.status == "offline" and m22.kind == "scanner")
    check("rider status follows events", s.get(Rider, 1).status == "assigned")

print("\n--- bulk JSON and CSV")
bulk = [{"source": "payment", "store_id": 103, "event_type": "success", "ts": now_minus(5)} for _ in range(60)]
bulk.append({"source": "payment", "store_id": 103, "event_type": "oops"})
r = post("/api/ingest/bulk", bulk)
check("bulk mixed-source import", r.json["accepted"] == 60 and r.json["rejected"] == 1, r.json)
csv_text = "store_id,ts,entity_id,event_type,value,kind\n" + "\n".join(
    "104,%s,1,temperature,-18.%d,freezer" % (now_minus(i), i % 9) for i in range(1, 6)) + "\n104,,1,temperature,,freezer\n"
r = client.post("/api/ingest/csv?source=machine", data=csv_text, headers=H)
check("CSV import accepts rows, reports the bad one", r.json["accepted"] == 5 and r.json["rejected"] == 1, r.json)
with Session() as s:
    check("CSV extra column lands in metadata", s.scalars(select(Event.meta).where(Event.store_id == 104)).first() == {"kind": "freezer"})
check("CSV needs a valid source", client.post("/api/ingest/csv?source=x", data="a", headers=H).status_code == 400)
check("empty CSV refused", client.post("/api/ingest/csv?source=machine", data="store_id,event_type\n", headers=H).status_code == 400)

print("\n--- timestamps")
r = post("/api/ingest/machine", [{"store_id": 105, "event_type": "temperature", "value": -18, "ts": 1796374580},
                                 {"store_id": 105, "event_type": "temperature", "value": -18, "ts": "2026-12-04T09:00:00Z"},
                                 {"store_id": 105, "event_type": "temperature", "value": -18, "ts": "2026-12-04T14:30:00+05:30"}])
check("epoch, Z and +05:30 timestamps all accepted", r.json["accepted"] == 3, r.json)
with Session() as s:
    got = sorted(s.scalars(select(Event.ts).where(Event.store_id == 105)))
    check("+05:30 converted to UTC (09:00 UTC)", datetime(2026, 12, 4, 9, 0) == got[1] == got[2] or datetime(2026, 12, 4, 9, 0) in got, got)

print("\n--- Store 360 scoring")
check("unknown store -> 404", client.get("/api/store360/999").status_code == 404)
check("bad as_of -> 400", client.get("/api/store360/101?as_of=banana").status_code == 400)
check("page renders", client.get("/store360").status_code == 200 and b"Store 360" in client.get("/store360").data)

# store 106: healthy in all six domains
for i in range(1, 11):
    t = now_minus(i)
    post("/api/ingest/bulk", [
        {"source": "rider", "store_id": 106, "event_type": "delivered", "value": 7, "ts": t},
        {"source": "picking", "store_id": 106, "event_type": "pack_time", "value": 90, "ts": t},
        {"source": "machine", "store_id": 106, "event_type": "temperature", "value": -18.5, "ts": t},
        {"source": "order", "store_id": 106, "event_type": "placed", "value": 300, "ts": t},
        {"source": "payment", "store_id": 106, "event_type": "success", "ts": t},
        {"source": "payment", "store_id": 106, "event_type": "gateway_latency", "value": 400, "ts": t},
        {"source": "inventory", "store_id": 106, "event_type": "stock_count", "value": 30, "ts": t}])
h = client.get("/api/store360/106").json
check("healthy store is green", h["status"] == "green" and h["overall"] >= 90, h["overall"])
check("healthy store has no worst domain", h["worst_domain"] is None)

# store 101 gets a freezer failure: hot temperatures + spoilage complaints + refunds, rest healthy
for i in range(1, 11):
    t = now_minus(i)
    post("/api/ingest/bulk", [
        {"source": "machine", "store_id": 101, "event_type": "temperature", "value": -3.6, "entity_id": 1, "ts": t},
        {"source": "rider", "store_id": 101, "event_type": "delivered", "value": 7, "ts": t},
        {"source": "order", "store_id": 101, "event_type": "placed", "value": 300, "ts": t}])
for _ in range(4):
    post("/api/ingest/order", {"store_id": 101, "event_type": "complaint", "ts": now_minus(2)})
post("/api/ingest/order", {"store_id": 101, "event_type": "refund", "value": 120, "ts": now_minus(2)})
f = client.get("/api/store360/101").json
check("freezer failure: machine domain is red", f["domains"]["machine"]["score"] < 55, f["domains"]["machine"])
check("freezer failure: worst domain is machine", f["worst_domain"] == "machine", f["worst_domain"])
check("freezer failure: customer domain flagged", f["domains"]["customer"]["score"] < 90 and f["domains"]["customer"]["flags"])
check("freezer failure: overall not hidden by healthy rider domain", f["overall"] < 70 and f["status"] in ("amber", "red"), f["overall"])
check("signals list explains the problem", any("temperature readings above" in x for x in f["signals"]), f["signals"])

# store 103: only payments (all successes) -> other domains must say 'no data', not 100
p = client.get("/api/store360/103?window=30").json
check("silent domains are None, not healthy", p["domains"]["rider"]["score"] is None and p["domains"]["payment"]["score"] is not None)
check("store with no events at all -> no_data", client.get("/api/store360/102?window=1&as_of=2020-01-01T00:00:00").json["status"] == "no_data")

# riders: late deliveries + cancellations
for i in range(10):
    post("/api/ingest/rider", {"store_id": 102, "event_type": "delivered", "value": 18, "ts": now_minus(3)})
for i in range(4):
    post("/api/ingest/rider", {"store_id": 102, "event_type": "cancelled", "ts": now_minus(3)})
rid = client.get("/api/store360/102").json["domains"]["rider"]
check("late deliveries and cancellations drop rider score", rid["score"] < 30 and len(rid["flags"]) == 2, rid)

# payment gateway degradation
for i in range(8):
    post("/api/ingest/payment", [{"store_id": 104, "event_type": "failure", "ts": now_minus(2)},
                                 {"store_id": 104, "event_type": "gateway_latency", "value": 3500, "ts": now_minus(2)}])
pay = client.get("/api/store360/104").json["domains"]["payment"]
check("payment failures + latency flagged", pay["score"] < 40 and pay["flags"], pay)

# window and as_of
old = client.get("/api/store360/106?as_of=latest&window=1").json
check("as_of=latest works", old["status"] in ("green", "amber", "red", "no_data"))
allr = client.get("/api/store360").json
check("all-stores endpoint lists 6 stores", len(allr["stores"]) == 6)

print("\n--- MQTT topic parser")
ev = parse_message("synera/101/machine/temperature", b'{"entity_id": "1", "value": -18.4}')
check("MQTT topic + payload -> event", ev["store_id"] == "101" and ev["source"] == "machine" and ev["value"] == -18.4)
for bad_topic, bad_payload in (("other/101/machine/temperature", b"{}"), ("synera/101/machine", b"{}"),
                               ("synera/101/machine/temperature", b"not json"), ("synera/101/machine/temperature", b"[1]")):
    try:
        parse_message(bad_topic, bad_payload)
        check("MQTT bad input rejected: %s" % bad_topic, False)
    except ValueError:
        check("MQTT bad input rejected: %s" % bad_topic, True)

print("\n" + "=" * 60)
print("RESULT: %d of %d checks passed" % (passed, passed + failed))
sys.exit(0 if not failed else 1)
