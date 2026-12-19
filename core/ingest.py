"""
core/ingest.py
Ingestion adapters for the 6 data sources. One validator, one writer, three doors in:
  * HTTP JSON      POST /api/ingest/<source>     (one event or a list)
  * HTTP bulk      POST /api/ingest/bulk         (list of events, each with its own "source")
  * HTTP CSV       POST /api/ingest/csv?source=machine   (file upload or raw CSV body)
  * MQTT           core/mqtt_bridge.py           (topic synera/<store_id>/<source>/<event_type>)
Every door ends in ingest_events(), so validation rules are identical everywhere.

Auth: header  X-API-Key: <key>.  Keys come from env SYNERA_API_KEYS (comma separated).
If it is not set, a development key is used and a warning is printed once.
"""
import csv
import hmac
import io
import os
from datetime import datetime, timezone

from flask import Blueprint, jsonify, request
from sqlalchemy import select

from core.models import (ENTITY_FOR_SOURCE, SOURCES, AuditLog, Event, Machine, Order, Rider, Session, Store,
                         ensure_db)

bp = Blueprint("ingest", __name__)

MAX_BATCH = 5000
DEV_KEY = "synera-dev-key"
# events that make no sense without a number
REQUIRES_VALUE = {("machine", "temperature"), ("picking", "pack_time"), ("payment", "gateway_latency"),
                  ("machine", "compressor"), ("inventory", "stock_count")}
_warned = False


def _api_keys():
    global _warned
    raw = os.getenv("SYNERA_API_KEYS", "").strip()
    if raw:
        return [k.strip() for k in raw.split(",") if k.strip()]
    if not _warned:
        print("[INGEST] SYNERA_API_KEYS not set: using the development key '%s'. Set it before real use." % DEV_KEY)
        _warned = True
    return [DEV_KEY]


def _authorized():
    supplied = request.headers.get("X-API-Key", "")
    return any(hmac.compare_digest(supplied, k) for k in _api_keys())


def _parse_ts(value):
    """Accept ISO-8601 text, epoch seconds, or nothing (= now). Returns naive UTC datetime."""
    if value in (None, ""):
        return datetime.now(timezone.utc).replace(tzinfo=None)
    if isinstance(value, (int, float)):
        return datetime.fromtimestamp(float(value), timezone.utc).replace(tzinfo=None)
    text = str(value).strip().replace("Z", "+00:00")
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        try:
            return datetime.fromtimestamp(float(text), timezone.utc).replace(tzinfo=None)
        except ValueError:
            raise ValueError("ts must be ISO-8601 or epoch seconds, got %r" % value)
    return dt.astimezone(timezone.utc).replace(tzinfo=None) if dt.tzinfo else dt


def validate_event(raw, default_source=None, known_stores=None):
    """Return (clean_dict, None) or (None, error_message)."""
    if not isinstance(raw, dict):
        return None, "event must be a JSON object"
    source = raw.get("source", default_source)
    if source not in SOURCES:
        return None, "source must be one of %s" % sorted(SOURCES)
    etype = raw.get("event_type")
    if etype not in SOURCES[source]:
        return None, "event_type %r is not valid for source %r (allowed: %s)" % (etype, source, sorted(SOURCES[source]))
    try:
        store_id = int(raw.get("store_id"))
    except (TypeError, ValueError):
        return None, "store_id must be an integer"
    if known_stores is not None and store_id not in known_stores:
        return None, "unknown store_id %d" % store_id
    value = raw.get("value")
    if value in (None, ""):
        value = None
        if (source, etype) in REQUIRES_VALUE:
            return None, "%s/%s needs a numeric 'value'" % (source, etype)
    else:
        try:
            value = float(value)
        except (TypeError, ValueError):
            return None, "value must be a number"
        if value != value or value in (float("inf"), float("-inf")):
            return None, "value must be a finite number"
    meta = raw.get("metadata")
    if meta is not None and not isinstance(meta, dict):
        return None, "metadata must be an object"
    try:
        ts = _parse_ts(raw.get("ts"))
    except ValueError as exc:
        return None, str(exc)
    entity_id = raw.get("entity_id")
    entity_id = None if entity_id in (None, "") else str(entity_id)[:40]
    return {"store_id": store_id, "ts": ts, "source": source, "entity_type": ENTITY_FOR_SOURCE[source],
            "entity_id": entity_id, "event_type": etype, "value": value, "meta": meta}, None


def _int_or_none(text):
    try:
        return int(text)
    except (TypeError, ValueError):
        return None


def _update_entities(session, ev):
    """Keep the entity tables current from the event stream (best effort; the event is the truth)."""
    eid = _int_or_none(ev["entity_id"])
    if eid is None:
        return
    src, etype, ts = ev["source"], ev["event_type"], ev["ts"]
    if src == "machine":
        m = session.get(Machine, eid)
        if m is None:
            kind = (ev["meta"] or {}).get("kind", "freezer")
            m = Machine(id=eid, store_id=ev["store_id"], kind=kind)
            session.add(m)
        if etype == "device_offline":
            m.status = "offline"
        else:
            m.status = "online"
            if etype in ("temperature", "compressor"):
                m.last_value = ev["value"]
        m.last_seen = ts
    elif src == "rider":
        r = session.get(Rider, eid)
        if r is None:
            r = Rider(id=eid, store_id=ev["store_id"])
            session.add(r)
        r.status = {"assigned": "assigned", "picked_up": "delivering", "delivered": "idle",
                    "idle": "idle", "cancelled": "idle"}.get(etype, r.status)
        r.last_seen = ts
    elif src == "order" and etype in ("placed", "cancelled"):
        o = session.get(Order, eid)
        if o is None and etype == "placed":
            session.add(Order(id=eid, store_id=ev["store_id"], status="placed", placed_at=ts,
                              total_inr=float(ev["value"] or 0)))
        elif o is not None and etype == "cancelled":
            o.status = "cancelled"


def ingest_events(raw_events, default_source=None, actor="api"):
    """Validate and store a list of events. Valid ones are saved even if others fail.
    Returns {"accepted": n, "rejected": n, "errors": [{"index": i, "error": text}, ...]}."""
    if len(raw_events) > MAX_BATCH:
        return {"accepted": 0, "rejected": len(raw_events), "errors": [{"index": 0, "error": "batch larger than %d" % MAX_BATCH}]}
    with Session() as s:
        stores = {row[0] for row in s.execute(select(Store.id))}
        clean, errors = [], []
        for i, raw in enumerate(raw_events):
            ev, err = validate_event(raw, default_source, stores)
            if err:
                errors.append({"index": i, "error": err})
            else:
                clean.append(ev)
        for ev in clean:
            s.add(Event(**ev))
            _update_entities(s, ev)
        if len(raw_events) > 50:     # audit only bulk loads, not every single sensor tick
            s.add(AuditLog(store_id=None, actor=actor, what="bulk ingest: %d accepted, %d rejected" % (len(clean), len(errors)),
                           why="source=%s" % (default_source or "mixed")))
        s.commit()
    return {"accepted": len(clean), "rejected": len(errors), "errors": errors[:50]}


def _respond(result):
    return jsonify(result), (200 if result["accepted"] or not result["rejected"] else 400)


@bp.before_request
def _require_key():
    ensure_db()
    from core import security
    limited = security.limit_post("ingest")
    if limited is not None:
        return limited
    if not _authorized():
        return jsonify(error="missing or invalid X-API-Key"), 401


@bp.post("/api/ingest/bulk")
def ingest_bulk():
    body = request.get_json(silent=True)
    if not isinstance(body, list):
        return jsonify(error="body must be a JSON list of events, each with a 'source'"), 400
    return _respond(ingest_events(body, None, actor="api:bulk"))


@bp.post("/api/ingest/csv")
def ingest_csv():
    source = request.args.get("source")
    if source not in SOURCES:
        return jsonify(error="query parameter source must be one of %s" % sorted(SOURCES)), 400
    if "file" in request.files:
        text = request.files["file"].read().decode("utf-8-sig", errors="replace")
    else:
        text = request.get_data(as_text=True)
    rows = []
    for rec in csv.DictReader(io.StringIO(text)):
        known = {k: rec.pop(k) for k in ("store_id", "ts", "entity_id", "event_type", "value") if k in rec}
        known["metadata"] = {k: v for k, v in rec.items() if k and v not in (None, "")} or None
        rows.append(known)
    if not rows:
        return jsonify(error="CSV has no data rows (needs a header: store_id,ts,entity_id,event_type,value,...)"), 400
    return _respond(ingest_events(rows, source, actor="api:csv"))


@bp.post("/api/ingest/<source>")
def ingest_source(source):
    if source not in SOURCES:
        return jsonify(error="unknown source %r; use one of %s" % (source, sorted(SOURCES))), 404
    body = request.get_json(silent=True)
    if isinstance(body, dict):
        body = [body]
    if not isinstance(body, list):
        return jsonify(error="body must be a JSON object or a list of objects"), 400
    return _respond(ingest_events(body, source, actor="api:" + source))
