"""
core/store360.py
"Store 360": one health view per dark store across ALL six domains, computed only from the
unified events table. Scores run 0-100 (100 = healthy). The rules are deliberately simple and
documented here so they can be explained in a viva:

  rider     late = delivered events with value (delivery minutes) > SLA_MIN ; cancelled share
  picking   average pack_time vs target seconds ; item_not_found per pack
  inventory stock_out and mismatch events
  machine   temperature readings above FREEZER_LIMIT ; machines currently offline
  customer  complaints (per placed order) and refunds
  payment   failure rate ; average gateway latency vs target

overall = 0.5 * mean(domain scores) + 0.5 * worst domain score, so one broken domain cannot
hide behind five healthy ones. Domains with no events in the window show "no data" and are
left out of the overall score (silence is reported, never counted as healthy).
"""
from datetime import datetime, timedelta, timezone

from flask import Blueprint, jsonify, render_template, request
from sqlalchemy import func, select

from core.models import Event, Session, Store, ensure_db

bp = Blueprint("store360", __name__)

SLA_MIN = 10.0            # promised delivery time in minutes
FREEZER_LIMIT = -10.0     # deg C, same limit as the legacy demo
PACK_TARGET_SEC = 120.0
GATEWAY_TARGET_MS = 800.0
DOMAINS = ["rider", "picking", "inventory", "machine", "customer", "payment"]
DOMAIN_SOURCE = {"rider": "rider", "picking": "picking", "inventory": "inventory",
                 "machine": "machine", "customer": "order", "payment": "payment"}


def _clamp(x, lo=0.0, hi=1.0):
    return max(lo, min(hi, x))


def _counts(session, store_id, start, end):
    """{(source, event_type): (count, avg_value)} for one store and window."""
    rows = session.execute(
        select(Event.source, Event.event_type, func.count(), func.avg(Event.value))
        .where(Event.store_id == store_id, Event.ts > start, Event.ts <= end)
        .group_by(Event.source, Event.event_type)).all()
    return {(r[0], r[1]): (r[2], r[3]) for r in rows}


def _count_where(session, store_id, start, end, source, etype, *conds):
    q = select(func.count()).where(Event.store_id == store_id, Event.ts > start, Event.ts <= end,
                                   Event.source == source, Event.event_type == etype, *conds)
    return session.execute(q).scalar() or 0


def score_store(session, store_id, end, window_min=30):
    start = end - timedelta(minutes=window_min)
    c = _counts(session, store_id, start, end)
    n = lambda s, t: c.get((s, t), (0, None))[0]
    avg = lambda s, t: c.get((s, t), (0, None))[1]
    out = {}

    # ---- rider
    delivered, cancelled = n("rider", "delivered"), n("rider", "cancelled")
    if delivered + cancelled:
        late = _count_where(session, store_id, start, end, "rider", "delivered", Event.value > SLA_MIN)
        late_rate, cancel_rate = late / max(delivered, 1), cancelled / (delivered + cancelled)
        score = 100 - 80 * late_rate - 100 * cancel_rate
        flags = []
        if late_rate > 0.2: flags.append("%.0f%% of deliveries were later than %d min" % (100 * late_rate, SLA_MIN))
        if cancel_rate > 0.1: flags.append("%.0f%% of rider jobs cancelled" % (100 * cancel_rate))
        out["rider"] = dict(score=score, flags=flags, late_rate=round(late_rate, 3), cancel_rate=round(cancel_rate, 3))

    # ---- picking
    packs = n("picking", "pack_time")
    if packs or n("picking", "pick_finished"):
        flags, pen = [], 0.0
        if packs:
            a = avg("picking", "pack_time")
            pen += _clamp((a - PACK_TARGET_SEC) / 240.0) * 60
            if a > PACK_TARGET_SEC * 1.3: flags.append("average pack time %.0f s (target %.0f s)" % (a, PACK_TARGET_SEC))
        nf = n("picking", "item_not_found")
        nf_rate = nf / max(packs, 1)
        pen += min(40, 80 * nf_rate)
        if nf_rate > 0.1: flags.append("%d items not found while picking" % nf)
        out["picking"] = dict(score=100 - pen, flags=flags, avg_pack_sec=round(avg("picking", "pack_time") or 0, 1))

    # ---- inventory
    so, mm = n("inventory", "stock_out"), n("inventory", "mismatch")
    if so + mm or n("inventory", "stock_count") or n("inventory", "expiry"):
        flags = []
        if so: flags.append("%d stock-out events" % so)
        if mm: flags.append("%d stock mismatches" % mm)
        out["inventory"] = dict(score=100 - min(60, 10 * so + 15 * mm), flags=flags, stock_outs=so, mismatches=mm)

    # ---- machine
    temps = n("machine", "temperature")
    off = max(0, n("machine", "device_offline") - n("machine", "device_online"))
    if temps or off or n("machine", "power"):
        flags, pen = [], 0.0
        if temps:
            hot = _count_where(session, store_id, start, end, "machine", "temperature", Event.value > FREEZER_LIMIT)
            pen += 100 * hot / temps          # every reading above the limit = frozen food unsafe = score 0
            if hot: flags.append("%d of %d temperature readings above %.0f C" % (hot, temps, FREEZER_LIMIT))
        if off:
            pen += min(60, 25 * off)
            flags.append("%d machine(s) offline" % off)
        out["machine"] = dict(score=100 - pen, flags=flags, offline=off)

    # ---- customer (complaints and refunds)
    placed, comp, ref = n("order", "placed"), n("order", "complaint"), n("order", "refund")
    if placed or comp or ref:
        rate = comp / max(placed, 10)
        pen = min(70, 400 * rate) + min(20, 5 * ref)
        flags = []
        if comp: flags.append("%d complaints in the last %d min" % (comp, window_min))
        if ref: flags.append("%d refunds" % ref)
        out["customer"] = dict(score=100 - pen, flags=flags, complaints=comp, refunds=ref)

    # ---- payment
    ok, bad = n("payment", "success"), n("payment", "failure")
    lat = avg("payment", "gateway_latency")
    if ok + bad or lat is not None:
        pen, flags = 0.0, []
        if ok + bad:
            fr = bad / (ok + bad)
            pen += 120 * fr
            if fr > 0.05: flags.append("%.0f%% of payments failed" % (100 * fr))
        if lat is not None:
            pen += _clamp((lat - GATEWAY_TARGET_MS) / 2000.0) * 40
            if lat > GATEWAY_TARGET_MS * 1.5: flags.append("gateway latency %.0f ms" % lat)
        out["payment"] = dict(score=100 - pen, flags=flags, failure_rate=round(bad / max(ok + bad, 1), 3))

    for d in out.values():
        d["score"] = round(_clamp(d["score"], 0, 100), 1)
    return out


def store_health(session, store, end, window_min=30):
    domains = score_store(session, store.id, end, window_min)
    result = {"store_id": store.id, "name": store.name, "city": store.city, "lat": store.lat, "lon": store.lon,
              "as_of": end.isoformat() + "Z", "window_min": window_min, "domains": {}}
    for d in DOMAINS:
        result["domains"][d] = domains.get(d, {"score": None, "flags": ["no data in this window"]})
    scores = [v["score"] for v in domains.values()]
    if scores:
        overall = 0.5 * sum(scores) / len(scores) + 0.5 * min(scores)
        worst = min(domains, key=lambda k: domains[k]["score"])
        result.update(overall=round(overall, 1), worst_domain=worst if domains[worst]["score"] < 80 else None,
                      status="green" if overall >= 80 else "amber" if overall >= 55 else "red")
    else:
        result.update(overall=None, worst_domain=None, status="no_data")
    result["signals"] = [("%s: %s" % (k, f)) for k, v in domains.items() for f in v["flags"]]
    return result


def _as_of(session):
    raw = request.args.get("as_of")
    if raw == "latest":     # handy for replaying generated history
        ts = session.execute(select(func.max(Event.ts))).scalar()
        return ts or datetime.now(timezone.utc).replace(tzinfo=None)
    if raw:
        dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        return dt.astimezone(timezone.utc).replace(tzinfo=None) if dt.tzinfo else dt
    return datetime.now(timezone.utc).replace(tzinfo=None)


def _window():
    try:
        return max(1, min(1440, int(request.args.get("window", 30))))
    except ValueError:
        return 30


@bp.before_request
def _prepare():
    from core import security
    ensure_db()
    return security.check_basic_auth()


@bp.get("/api/store360")
def all_stores():
    try:
        with Session() as s:
            end, w = _as_of(s), _window()
            rows = [store_health(s, st, end, w) for st in s.scalars(select(Store).order_by(Store.id))]
    except ValueError:
        return jsonify(error="as_of must be ISO-8601 or 'latest'"), 400
    return jsonify(stores=rows)


@bp.get("/api/store360/<int:store_id>")
def one_store(store_id):
    try:
        with Session() as s:
            st = s.get(Store, store_id)
            if st is None:
                return jsonify(error="unknown store"), 404
            return jsonify(store_health(s, st, _as_of(s), _window()))
    except ValueError:
        return jsonify(error="as_of must be ISO-8601 or 'latest'"), 400


@bp.get("/store360")
def page():
    return render_template("store360.html")
