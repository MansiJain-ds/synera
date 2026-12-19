"""
backend.py
Flask web server: serves the web app (templates/index.html) AND the JSON API it talks to.

What runs here:
  * The single-page web app at http://localhost:5000
  * An API for complaints, tickets, products and the live "AI decision pipeline"
  * The RULE ENGINE, which runs
        - INSTANTLY whenever a complaint arrives or a failure is simulated (so a live demo never waits), and
        - every 30 seconds in a background job (APScheduler) for all stores, as a safety net
  * The same background job also adds a new freezer reading per store (the "sensor")
    and retries ServiceNow updates that failed earlier (for example while the PDI was asleep).

Run with:   python backend.py
"""
import random
import sys
import threading

from apscheduler.schedulers.background import BackgroundScheduler
from flask import Flask, jsonify, render_template, request

import ai_engine
import database as db
import servicenow_client
from core import ingest as core_ingest          # unified data layer: ingestion API
from core import store360 as core_store360      # unified data layer: Store 360 health view
from core.seed import seed_demo_stores
from core import logging_setup, security
from engine import api as live_api

# Windows consoles can crash on special characters; replace them instead of raising an error
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(errors="replace")
    except Exception:
        pass

app = Flask(__name__)          # templates/index.html and static/ are found automatically
app.register_blueprint(core_ingest.bp)
app.register_blueprint(core_store360.bp)
app.register_blueprint(live_api.bp)
logging_setup.setup(app)

# Only one "state changing" action at a time (scheduler tick, a button click, a rule check, a reset ...).
# Reading data (the dashboard refresh) never waits for this lock.
ops_lock = threading.RLock()

WINDOW_MINUTES = 30
SPIKE_TEMP = -3.6          # what the sensor reads when a freezer breaks

# ---------------------------------------------------------------- the operational rules
# Each rule: "if at least min_count complaints of this category arrived in the last 30 minutes
# (and, for the freezer rule, the freezer is warmer than -10 C) then raise a ticket".
RULES = [
    {"issue": "freezer_failure", "label": "Freezer failure", "category": "spoilage", "min_count": 3, "needs_hot_freezer": True,
     "priority": "High", "urgency": "1", "impact": "2", "hide_frozen": True,
     "title": "Freezer failure at Store #{id} ({name})"},
    {"issue": "delivery_delay", "label": "Delivery bottleneck", "category": "late_delivery", "min_count": 4, "needs_hot_freezer": False,
     "priority": "Medium", "urgency": "2", "impact": "2", "hide_frozen": False,
     "title": "Delivery Delay Spike at Store #{id}"},
]

# Realistic Hinglish complaints pushed by the demo buttons
FAILURE_COMPLAINTS = [
    "ice cream ka cup pura pighla hua tha, bilkul paani",
    "frozen momos geele aur soft the, kharab lag rahe hain",
    "kulfi ki stick bahar aa gayi, sab pighal gaya",
    "sweet corn ka packet geela tha aur badbu aa rahi thi",
    "ice cream bhi melted aayi aur packet leak ho raha tha",
]
DELAY_COMPLAINTS = [
    "rider 50 minute se store ke bahar hi ghum raha hai",
    "order bahut late aaya, 10 min ka promise tha",
    "delivery mein 1 ghanta lag gaya, rider ka phone bhi nahi lag raha",
    "bhaiya itni der kyun, order abhi tak nahi pahuncha",
    "very late delivery, rider is stuck somewhere",
    "tracking mein rider kahin ruka hua dikh raha hai, bahut delay",
]
# A few normal complaints so the live feed is not empty (too few to trigger any rule)
STARTER_COMPLAINTS = [
    (102, "order 40 min late aaya, rider ka pata nahi"),
    (103, "ek item missing hai, curd nahi mila"),
    (104, "rider galat address pe chala gaya"),
    (101, "ek saman kam aaya, bag mein bread nahi tha"),
]


def store_label(store):
    return "#%d %s, %s" % (store["store_id"], store["name"], store["city"])


def guess_root_cause(category, temperature):
    """Connect the complaint category with the store data to name the likely cause."""
    if category == "spoilage":
        if temperature is not None and temperature > db.FREEZER_LIMIT:
            return "Freezer failure (sensor shows %.1f C)" % temperature
        return "Handling or expiry issue (freezer is normal)"
    return {"late_delivery": "Rider or route delay",
            "missing_item": "Packing mistake at the store",
            "wrong_address": "Address or navigation problem"}.get(category, "Unknown")


def save_complaint(store_id, text, log=True):
    """Classify one complaint with the AI, find its root cause, save it. Never crashes the caller."""
    try:
        category, confidence = ai_engine.classify(text)
    except Exception as error:
        print("[AI] classification failed:", error)
        category, confidence = "unclassified", 0.0
    root_cause = guess_root_cause(category, db.latest_temp(store_id))
    db.add_complaint(store_id, text, category, confidence, root_cause)
    if log:
        db.log_activity(store_id, "complaint", "Complaint read by AI: %s (%d%% sure) - \"%s\"" % (category.replace("_", " "), round(confidence * 100), text[:60]))
    return {"store_id": store_id, "text": text, "category": category, "confidence": confidence, "root_cause": root_cause}


# ---------------------------------------------------------------- tickets
def describe(rule, store, count, temperature):
    if rule["issue"] == "freezer_failure":
        return ("Auto-created by SYNERA AI.\nRoot cause: freezer failure.\nStore: #%d %s\n"
                "Latest freezer reading: %.1f C (safe limit is %.0f C)\n"
                "Evidence: %d spoilage complaints in the last %d minutes.\n"
                "Action taken: frozen products hidden in the customer app."
                % (store["store_id"], store["name"], temperature, db.FREEZER_LIMIT, count, WINDOW_MINUTES))
    return ("Auto-created by SYNERA AI.\nRoot cause: delivery bottleneck (riders or route).\nStore: #%d %s\n"
            "Evidence: %d late-delivery complaints in the last %d minutes.\n"
            "Action taken: delivery team alerted. Products stay visible (the freezer is fine)."
            % (store["store_id"], store["name"], count, WINDOW_MINUTES))


def evidence_and_cause(rule, store_id, count, temperature):
    """The two sentences the dashboard shows in pipeline steps 1 and 2."""
    if rule["issue"] == "freezer_failure":
        evidence = "%d spoilage complaints + %d sensor logs ingested (latest freezer reading %.1f °C)" % (count, db.count_sensor_logs(store_id), temperature)
        cause = "%d spoilage complaints + freezer at %.1f °C (limit %d °C)  →  Root cause: Freezer hardware failure" % (count, temperature, db.FREEZER_LIMIT)
    else:
        evidence = "%d late-delivery complaints ingested in the last %d minutes" % (count, WINDOW_MINUTES)
        cause = "%d late-delivery complaints in %d minutes, freezer is fine  →  Root cause: Delivery bottleneck (riders or route)" % (count, WINDOW_MINUTES)
    return evidence, cause


def raise_ticket(store, rule, count, temperature):
    """Create a ticket without ever creating a duplicate.
    Step 1: reserve the ticket row (the database refuses a 2nd open ticket for the same store + issue).
    Step 2: hide the products FIRST (instant, local), so the customer app reacts at once.
    Step 3: only then call ServiceNow, which may be slow, so a duplicate can never reach ServiceNow either."""
    store_id = store["store_id"]
    summary = rule["title"].format(id=store_id, name=store["name"])
    evidence, cause = evidence_and_cause(rule, store_id, count, temperature)
    ticket_id = db.claim_ticket(store_id, rule["issue"], summary, rule["priority"], evidence, cause)
    if ticket_id is None:
        return None
    db.log_activity(store_id, "rule", "AI matched the root cause: " + cause)
    if rule["hide_frozen"]:
        hidden = db.query("SELECT COUNT(*) AS n FROM inventory WHERE store_id=? AND category='frozen'", (store_id,))[0]["n"]
        db.set_frozen_visibility(store_id, False)
        db.set_ticket_hidden_count(ticket_id, hidden)
        db.log_activity(store_id, "hide", "%d frozen items hidden on the customer app" % hidden)
    try:
        result = servicenow_client.create_incident(summary, describe(rule, store, count, temperature), rule["urgency"], rule["impact"])
    except Exception as error:                      # whatever goes wrong, the demo continues with a mock ticket
        result = servicenow_client.mock_ticket("unexpected error: %s" % error)
    db.finish_ticket(ticket_id, result["number"], result["sys_id"], result["source"])
    db.log_activity(store_id, "ticket", ("ServiceNow incident %s created (%s priority)" if result["source"] == "servicenow"
                                         else "Local ticket %s created (ServiceNow not reachable) (%s priority)") % (result["number"], rule["priority"]))
    print("[AUTO] Store #%d: %s ticket %s created%s" % (store_id, rule["priority"], result["number"],
                                                        ", frozen items hidden" if rule["hide_frozen"] else ""))
    return result


def check_store(store):
    """Run every rule for ONE store. Returns the tickets it created."""
    created = []
    for rule in RULES:
        if db.get_open_ticket(store["store_id"], rule["issue"]):
            continue                                          # already being handled: no duplicate
        count = db.count_new_complaints(store["store_id"], rule["category"], WINDOW_MINUTES, rule["issue"])
        if count < rule["min_count"]:
            continue
        temperature = db.latest_temp(store["store_id"])
        if rule["needs_hot_freezer"] and not (temperature is not None and temperature > db.FREEZER_LIMIT):
            continue                                          # complaints alone are not enough: the sensor must agree
        result = raise_ticket(store, rule, count, temperature)
        if result:
            created.append(result)
    return created


def evaluate_store(store_id):
    """INSTANT rule check for one store (called right after a complaint or a simulated failure)."""
    with ops_lock:
        stores = db.query("SELECT * FROM stores WHERE store_id=?", (store_id,))
        return check_store(stores[0]) if stores else []


def evaluate_in_background(store_id):
    """Same check, but in a small thread, so the web page gets its answer immediately
    and then watches the pipeline light up step by step."""
    def work():
        try:
            evaluate_store(store_id)
        except Exception as error:
            print("[RULES] error:", error)
    threading.Thread(target=work, daemon=True).start()


def detect_and_act():
    """Safety net: check every store against every rule."""
    for store in db.query("SELECT * FROM stores"):
        check_store(store)


def resolve_tickets(tickets, notes):
    """Close tickets locally and in ServiceNow (state 6). If ServiceNow is down we still close locally."""
    closed = []
    for ticket in tickets:
        outcome = servicenow_client.resolve_incident(ticket["sn_sys_id"], notes)
        sync = {"mock": "n/a", "resolved": "ok", "pending": "pending", "failed": "failed"}[outcome]
        db.close_ticket(ticket["id"], sync)
        closed.append({"number": ticket["sn_number"], "issue": ticket["issue_type"], "servicenow_sync": sync})
        db.log_activity(ticket["store_id"], "recover", "Ticket %s resolved%s" % (ticket["sn_number"], " in ServiceNow" if sync == "ok" else ""))
    return closed


def retry_pending_syncs():
    """Tickets that were closed while ServiceNow was unreachable: tell ServiceNow now."""
    for ticket in db.tickets_waiting_for_sync():
        outcome = servicenow_client.resolve_incident(ticket["sn_sys_id"], "Resolved by SYNERA AI (delayed update).")
        if outcome == "resolved":
            db.set_sync(ticket["id"], "ok")
        elif outcome == "failed":
            db.set_sync(ticket["id"], "failed")


# ---------------------------------------------------------------- the background job
def simulate_sensor_readings():
    """Pretend to be the freezer sensors: one new reading per store."""
    for store in db.query("SELECT store_id, freezer_state FROM stores"):
        if store["freezer_state"] == "failed":
            temperature = round(random.uniform(-4.5, -3.5), 1)      # broken freezer stays warm
        else:
            temperature = round(random.uniform(-20, -18), 1)        # healthy freezer
        db.add_freezer_log(store["store_id"], temperature)


def monitoring_job():
    """This is what the scheduler runs every 30 seconds."""
    try:
        with ops_lock:
            simulate_sensor_readings()
            detect_and_act()
        retry_pending_syncs()           # outside the lock: it may wait for a sleepy ServiceNow
    except Exception as error:          # a crash here must never stop the scheduler
        print("[JOB] error:", error)


# ---------------------------------------------------------------- the live "AI decision pipeline"
def _stage(number, title, state, detail):
    return {"n": number, "title": title, "state": state, "detail": detail}


def build_pipeline(store, rule):
    """The 4-step story for one store and one rule:
         1 Data ingested  ->  2 AI root cause matched  ->  3 Autonomous action  ->  4 Self-healing ready
       Every step is 'idle', 'active' (happening now) or 'done'."""
    store_id = store["store_id"]
    temperature = db.latest_temp(store_id)
    count = db.count_new_complaints(store_id, rule["category"], WINDOW_MINUTES, rule["issue"])
    freezer_rule = rule["needs_hot_freezer"]
    hot = freezer_rule and temperature is not None and temperature > db.FREEZER_LIMIT
    ticket = db.latest_ticket(store_id, rule["issue"])
    words = rule["category"].replace("_", " ")

    meters = [{"label": "%s complaints (30 min)" % words.capitalize(), "value": count, "max": rule["min_count"], "ok": count >= rule["min_count"]}]
    if freezer_rule:
        meters.append({"label": "Freezer temperature", "text": "%.1f °C" % temperature if temperature is not None else "-", "ok": bool(hot),
                       "hint": "danger above %d °C" % db.FREEZER_LIMIT})

    recently_closed = bool(ticket and ticket["status"] == "Resolved" and ticket["closed_at"] and ticket["closed_at"] > db.minutes_ago_str(10))
    if ticket and ticket["status"] == "Open":
        mode = "incident"
    elif recently_closed and count == 0 and not hot:
        mode = "recovered"
    elif count > 0 or hot:
        mode = "building"
    else:
        mode = "idle"

    waiting = "Waiting for evidence"
    if mode == "idle":
        stages = [_stage(1, "Data ingested", "idle", "Watching complaints and freezer sensors. Everything is normal."),
                  _stage(2, "AI root-cause matched", "idle", waiting),
                  _stage(3, "Autonomous action taken", "idle", "A ticket will be raised here" + (" and frozen items hidden" if rule["hide_frozen"] else "")),
                  _stage(4, "Self-healing ready", "idle", "Recovery is offered after the action")]
    elif mode == "building":
        need = "%d %s complaints" % (rule["min_count"], words)
        if freezer_rule:
            need += " AND a freezer warmer than %d °C (now %s)" % (db.FREEZER_LIMIT, "%.1f °C" % temperature if temperature is not None else "unknown")
        stages = [_stage(1, "Data ingested", "done", "%d %s complaint(s) and %d sensor log(s) received so far" % (count, words, db.count_sensor_logs(store_id))),
                  _stage(2, "AI root-cause matched", "active", "Checking the rule: needs %s. Have %d." % (need, count)),
                  _stage(3, "Autonomous action taken", "idle", "Not triggered yet"),
                  _stage(4, "Self-healing ready", "idle", "Not triggered yet")]
    else:                                               # incident or recovered: the ticket remembers what the AI saw
        evidence = ticket["evidence"] or "Complaints and sensor logs ingested"
        cause = ticket["root_cause"] or rule["label"]
        number, source = ticket["sn_number"], ticket["source"]
        hidden = ticket["hidden_count"] or 0
        if not number:
            action = _stage(3, "Autonomous action taken", "active", ("Hiding %d frozen items and creating the ServiceNow incident…" % hidden) if rule["hide_frozen"]
                            else "Creating the ServiceNow incident…")
        else:
            text = "%s %s created (%s priority)" % ("ServiceNow incident" if source == "servicenow" else "Local ticket", number, ticket["priority"])
            text += (" + %d frozen items hidden on the customer app" % hidden) if rule["hide_frozen"] else ". Frozen items stay visible."
            action = _stage(3, "Autonomous action taken", "done", text)
        if mode == "incident":
            heal = _stage(4, "Self-healing ready", "active" if number else "idle",
                          "Waiting for the technician to confirm the fix" if rule["hide_frozen"] else "Waiting for the operations team to clear the delay")
        else:
            heal = _stage(4, "Self-healing ready", "done", "Recovered: ticket resolved%s%s" % (
                " in ServiceNow" if ticket["sn_sync"] == "ok" else "", (", freezer back to -18 °C, %d frozen items restored" % hidden) if rule["hide_frozen"] else ""))
        stages = [_stage(1, "Data ingested", "done", evidence), _stage(2, "AI root-cause matched", "done", cause), action, heal]
    shown_ticket = {"number": ticket["sn_number"], "source": ticket["source"], "priority": ticket["priority"], "status": ticket["status"]} if ticket and mode in ("incident", "recovered") else None
    return {"issue": rule["issue"], "label": rule["label"], "mode": mode, "meters": meters, "stages": stages, "ticket": shown_ticket}


# ---------------------------------------------------------------- quality numbers for the dashboard
METRICS = {}


def simulate_rule_quality(predictions, windows=600, seed=42):
    """How good are the RULES (not just the AI)? We replay 600 imaginary 30-minute windows
    (normal evenings, freezer failures, delivery spikes) using the AI's real answers on the unseen
    test sentences, and compare with what we KNOW is true.
      false alarm rate = tickets raised when there was no real problem / all windows without a problem
      detection rate   = real problems that got a ticket / all real problems"""
    rnd = random.Random(seed)
    pool = {c: [guess for _, truth, guess in predictions if truth == c] for c in ai_engine.CATEGORIES}
    evening = ["late_delivery"] * 4 + ["missing_item"] * 3 + ["wrong_address"] * 2 + ["spoilage"] * 2
    tp = fp = fn = tn = 0
    for _ in range(windows):
        kind = rnd.choice(["normal", "normal", "freezer", "delivery"])
        if kind == "freezer":
            truth_cats, temperature = ["spoilage"] * rnd.randint(3, 7) + rnd.choices(evening, k=rnd.randint(0, 3)), -4.0
        elif kind == "delivery":
            truth_cats, temperature = ["late_delivery"] * rnd.randint(4, 8) + rnd.choices(evening, k=rnd.randint(0, 3)), -19.0
        else:
            truth_cats, temperature = rnd.choices(evening, k=rnd.randint(0, 8)), -19.0
        guessed = [rnd.choice(pool[c]) for c in truth_cats]
        for rule in RULES:
            real = truth_cats.count(rule["category"]) >= rule["min_count"] and (not rule["needs_hot_freezer"] or temperature > db.FREEZER_LIMIT)
            fired = guessed.count(rule["category"]) >= rule["min_count"] and (not rule["needs_hot_freezer"] or temperature > db.FREEZER_LIMIT)
            if real and fired: tp += 1
            elif real: fn += 1
            elif fired: fp += 1
            else: tn += 1
    return {"windows": windows, "false_alarm_rate": fp / (fp + tn) if fp + tn else 0.0,
            "detection_rate": tp / (tp + fn) if tp + fn else 0.0, "false_alarms": fp, "missed": fn, "detected": tp}


def compute_metrics():
    evaluation = ai_engine.get_metrics()
    METRICS.clear()
    METRICS.update({"n": evaluation["n"], "accuracy": evaluation["accuracy"], "macro_f1": evaluation["macro_f1"],
                    "per_category": evaluation["per_category"], "backend": evaluation["backend"],
                    "rules": simulate_rule_quality(evaluation["predictions"])})


# ---------------------------------------------------------------- one call that feeds the whole screen
def build_state(selected=None):
    """Everything the web page needs, in ONE small JSON answer (so the page needs only one request per refresh)."""
    stores = db.query("SELECT * FROM stores ORDER BY store_id")
    ids = [s["store_id"] for s in stores]
    selected = selected if selected in ids else ids[0]
    names, alerts, temps, labels = {}, 0, {}, []
    for store in stores:
        sid = store["store_id"]
        names[sid] = store_label(store)
        store["label"] = names[sid]
        store["latest_temp"] = db.latest_temp(sid)
        tickets = db.get_open_tickets(sid)
        store["open_issues"] = [t["issue_type"] for t in tickets]
        store["hidden_items"] = db.query("SELECT COUNT(*) AS n FROM inventory WHERE store_id=? AND is_visible=0", (sid,))[0]["n"]
        store["status"] = "alert" if tickets or (store["latest_temp"] is not None and store["latest_temp"] > db.FREEZER_LIMIT) else "ok"
        alerts += store["status"] == "alert"
        rows = db.query("SELECT temperature, logged_at FROM freezer_logs WHERE store_id=? ORDER BY id DESC LIMIT 40", (sid,))[::-1]
        temps[sid] = [r["temperature"] for r in rows]
        if sid == selected:
            labels = [r["logged_at"][11:19] for r in rows]
    inventory = db.query("SELECT product_name AS name, category, price, stock_qty AS stock, is_visible, icon FROM inventory WHERE store_id=? ORDER BY id", (selected,))
    complaints = db.query("SELECT c.*, s.name AS store_name FROM complaints c JOIN stores s ON s.store_id=c.store_id ORDER BY c.id DESC LIMIT 14")
    tickets = db.query("SELECT t.*, s.name AS store_name FROM tickets t JOIN stores s ON s.store_id=t.store_id ORDER BY t.id DESC LIMIT 12")
    activity = db.recent_activity(30)
    rules = METRICS.get("rules", {})
    current = next(s for s in stores if s["store_id"] == selected)
    return {
        "selected": selected, "stores": stores, "temps": temps, "labels": labels, "threshold": db.FREEZER_LIMIT,
        "products": {"visible": [p for p in inventory if p["is_visible"]], "hidden": [p for p in inventory if not p["is_visible"]]},
        "complaints": [{"id": c["id"], "time": c["created_at"][11:19], "store": names.get(c["store_id"]), "store_id": c["store_id"], "text": c["text"],
                        "category": c["category"], "confidence": c["confidence"], "root_cause": c["root_cause"]} for c in complaints],
        "tickets": [{"id": t["id"], "number": t["sn_number"], "source": t["source"], "issue": t["issue_type"], "store": t["store_name"], "store_id": t["store_id"],
                     "priority": t["priority"], "status": t["status"], "sync": t["sn_sync"], "time": (t["opened_at"] or "")[11:19]} for t in tickets],
        "pipelines": [build_pipeline(current, rule) for rule in RULES],
        "activity": [{"id": a["id"], "time": a["created_at"][11:19], "kind": a["kind"], "message": a["message"], "store": names.get(a["store_id"])} for a in activity],
        "kpis": {"stores": len(stores), "alerts": alerts, "open_tickets": sum(1 for t in tickets if t["status"] == "Open"),
                 "accuracy": round(METRICS.get("accuracy", 0) * 100), "macro_f1": round(METRICS.get("macro_f1", 0) * 100),
                 "false_alarm_rate": round(rules.get("false_alarm_rate", 0) * 100, 1), "detection_rate": round(rules.get("detection_rate", 0) * 100, 1)},
        "meta": {"ai_backend": ai_engine.backend_name, "servicenow": servicenow_client.mode()},
    }


# ---------------------------------------------------------------- web page and API routes
@app.get("/")
def home():
    return render_template("index.html")


@app.get("/favicon.ico")
def favicon():
    return "", 204


@app.after_request
def no_cache_for_api(response):
    if request.path.startswith("/api/"):
        response.headers["Cache-Control"] = "no-store"
    return response


@app.get("/api/health")
def health():
    return jsonify(status="ok", ai=ai_engine.backend_name, servicenow=servicenow_client.mode())


@app.get("/api/state")
def state():
    try:
        selected = int(request.args.get("store_id", 0))
    except ValueError:
        selected = 0
    return jsonify(build_state(selected))


@app.get("/api/metrics")
def metrics():
    return jsonify(METRICS)


@app.get("/api/complaints")
def list_complaints():
    return jsonify(db.query("SELECT c.*, s.name AS store_name FROM complaints c JOIN stores s ON s.store_id=c.store_id "
                            "ORDER BY c.id DESC LIMIT 15"))


@app.get("/api/tickets")
def list_tickets():
    return jsonify(db.query("SELECT t.*, s.name AS store_name FROM tickets t JOIN stores s ON s.store_id=t.store_id "
                            "ORDER BY t.id DESC LIMIT 20"))


@app.get("/api/stores/<int:store_id>/products")
def products(store_id):
    """What the customer app shows: only the visible products."""
    rows = db.query("SELECT product_name, category, price, stock_qty, is_visible, icon FROM inventory WHERE store_id=?", (store_id,))
    return jsonify(visible=[r for r in rows if r["is_visible"]], hidden_count=len([r for r in rows if not r["is_visible"]]))


def _store_exists(store_id):
    return bool(db.query("SELECT store_id FROM stores WHERE store_id=?", (store_id,)))


def _wants_sync():
    """?sync=1 runs the rule check before answering (used by the tests). Normally it runs in a thread."""
    return request.args.get("sync") == "1"


def _after_change(store_id, **extra):
    return jsonify(ok=True, state=build_state(store_id), **extra)


@app.post("/api/complaints")
def new_complaint():
    """A customer sends a complaint: AI reads it, then the rules run IMMEDIATELY (no waiting for the scheduler)."""
    body = request.get_json(force=True, silent=True) or {}
    text = str(body.get("text") or "").strip()[:300]
    try:
        store_id = int(body.get("store_id"))
    except (TypeError, ValueError):
        return jsonify(error="store_id must be a number"), 400
    if not text:
        return jsonify(error="text is required"), 400
    if not _store_exists(store_id):
        return jsonify(error="unknown store"), 404
    with ops_lock:
        result = save_complaint(store_id, text)
    if _wants_sync():
        evaluate_store(store_id)
    else:
        evaluate_in_background(store_id)
    return jsonify(**result, state=build_state(store_id))


@app.post("/api/stores/<int:store_id>/inject-failure")
def inject_failure(store_id):
    """Demo button: break the freezer, spike the temperature and send spoilage complaints."""
    if not _store_exists(store_id):
        return jsonify(error="unknown store"), 404
    with ops_lock:
        db.set_freezer_state(store_id, "failed")
        db.add_freezer_log(store_id, SPIKE_TEMP)                 # temperature spikes straight away
        db.log_activity(store_id, "sensor", "Freezer sensor jumped to %.1f °C (danger limit %d °C)" % (SPIKE_TEMP, db.FREEZER_LIMIT))
        results = [save_complaint(store_id, text) for text in FAILURE_COMPLAINTS]
    spoilage = sum(1 for r in results if r["category"] == "spoilage")
    if _wants_sync():
        evaluate_store(store_id)
    else:
        evaluate_in_background(store_id)
    return _after_change(store_id, classified_as_spoilage=spoilage, complaints=results)


@app.post("/api/stores/<int:store_id>/spike-temp")
def spike_temp(store_id):
    """Demo button: only the sensor breaks (no complaints yet). Now you can type 3 spoilage complaints in the customer app."""
    if not _store_exists(store_id):
        return jsonify(error="unknown store"), 404
    with ops_lock:
        db.set_freezer_state(store_id, "failed")
        db.add_freezer_log(store_id, SPIKE_TEMP)
        db.log_activity(store_id, "sensor", "Freezer sensor jumped to %.1f °C (danger limit %d °C). No complaints yet." % (SPIKE_TEMP, db.FREEZER_LIMIT))
    return _after_change(store_id)


@app.post("/api/stores/<int:store_id>/inject-delay")
def inject_delay(store_id):
    """Demo button: a rider bottleneck. Several late-delivery complaints arrive."""
    if not _store_exists(store_id):
        return jsonify(error="unknown store"), 404
    with ops_lock:
        results = [save_complaint(store_id, text) for text in DELAY_COMPLAINTS]
    late = sum(1 for r in results if r["category"] == "late_delivery")
    if _wants_sync():
        evaluate_store(store_id)
    else:
        evaluate_in_background(store_id)
    return _after_change(store_id, classified_as_late=late, complaints=results)


@app.post("/api/stores/<int:store_id>/recover")
def recover(store_id):
    """Demo button: technician fixed the freezer. Products come back FIRST (instant), then the ticket is resolved."""
    if not _store_exists(store_id):
        return jsonify(error="unknown store"), 404
    with ops_lock:
        db.set_freezer_state(store_id, "normal")
        db.add_freezer_log(store_id, -18.0)                      # temperature back to normal
        db.set_frozen_visibility(store_id, True)                 # frozen products come back
        db.log_activity(store_id, "recover", "Technician confirmed the fix: freezer back to -18 °C, frozen items restored")
        closed = resolve_tickets(db.get_open_tickets(store_id, "freezer_failure"),
                                 "Freezer repaired by technician. Temperature back to -18 C. Closed by SYNERA AI.")
    return _after_change(store_id, closed_tickets=closed)


@app.post("/api/stores/<int:store_id>/clear-delay")
def clear_delay(store_id):
    """Demo button: the delivery bottleneck is solved."""
    if not _store_exists(store_id):
        return jsonify(error="unknown store"), 404
    with ops_lock:
        closed = resolve_tickets(db.get_open_tickets(store_id, "delivery_delay"),
                                 "Delivery bottleneck cleared by the operations team. Closed by SYNERA AI.")
        db.log_activity(store_id, "recover", "Delivery bottleneck cleared by the operations team")
    return _after_change(store_id, closed_tickets=closed)


def reset_demo_state():
    """Clean slate for practising the demo. Open ServiceNow incidents are resolved too, so your PDI stays tidy."""
    with ops_lock:
        leftovers = db.get_open_tickets() + db.tickets_waiting_for_sync()
        for ticket in leftovers:
            if ticket["sn_sys_id"]:
                servicenow_client.resolve_incident(ticket["sn_sys_id"], "Demo reset by SYNERA AI.")
        db.reset_demo_data()
        for store_id, text in STARTER_COMPLAINTS:
            save_complaint(store_id, text, log=False)
        db.log_activity(None, "info", "Demo state reset: all freezers at -18 °C, all products visible, no tickets")
    return len(leftovers)


@app.post("/api/reset-demo")
def reset_demo():
    cleared = reset_demo_state()
    return jsonify(ok=True, tickets_cleared=cleared, state=build_state(None))


def startup():
    """Prepare database and AI model. Called before the server starts."""
    db.create_tables()
    db.seed_data()
    seed_demo_stores()
    ai_engine.load_model()
    compute_metrics()
    if not db.query("SELECT id FROM complaints LIMIT 1"):
        for store_id, text in STARTER_COMPLAINTS:
            save_complaint(store_id, text, log=False)


if __name__ == "__main__":
    try:                                         # new engine: make sure data + models exist (rebuilds them if needed)
        from engine import bootstrap, live as _live
        bootstrap.ensure()
        _live.get_engine().start()
    except Exception as exc:
        print("[SYNERA] The new command center could not start: %s" % exc)
        print("[SYNERA] The original demo still works. Fix with:  python -m engine.bootstrap --force")
    startup()
    scheduler = BackgroundScheduler()
    scheduler.add_job(monitoring_job, "interval", seconds=30, max_instances=1, coalesce=True)
    scheduler.start()
    print("SYNERA is running.  Command center: http://localhost:5000/synera   |  Store 360: /store360   |  Original demo: /")
    print("Rules run INSTANTLY on every complaint, plus a 30-second safety net in the background.")
    # use_reloader=False so the scheduler is not started twice. 127.0.0.1 = this laptop only (no Windows firewall pop-up).
    app.run(host="127.0.0.1", port=5000, debug=False, use_reloader=False, threaded=True)
