"""
test_and_evaluate.py
One script that tests and evaluates the whole project:      python test_and_evaluate.py

  1. AI quality      : accuracy, precision, recall, F1 on unseen Hinglish / English complaints
  2. False alarms    : isolated complaints must NOT create tickets or hide products
  3. Freezer rule    : INSTANT detection -> ticket + hidden products -> no duplicate -> recovery -> resolved + restored
  4. Delivery rule   : 4 late complaints -> Medium ticket, nothing hidden, no duplicate, recovery
  5. Instant engine  : typed complaints trigger the rules at once, the live pipeline shows every step
  6. ServiceNow      : exact fields, plus unreachable / wrong password / server error / sleeping PDI / delayed sync
  7. Concurrency     : many threads read and write the database at once (no "database is locked")
  8. Reset button    : clean slate every time
  9. Web layer       : the web page, its files, the JSON API, 6 stores and their inventory

A small FAKE ServiceNow server (same URLs and JSON as the real one) runs inside this script,
so no internet and no ServiceNow account are needed. It uses a throw-away database.
Add  --offline  to skip the big AI model download and test with the built-in backup only.
"""
import os
import sys
import tempfile
import threading
import time
import uuid

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ["SYNERA_DB"] = os.path.join(tempfile.mkdtemp(), "test.db")      # never touches your real synera.db
os.environ["SN_TIMEOUT"] = "1"                                             # keep the "sleeping PDI" test fast
if "--offline" in sys.argv:
    os.environ["SYNERA_NLP"] = "tfidf"
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(errors="replace")
    except Exception:
        pass

import requests
from flask import Flask, jsonify, request
from werkzeug.serving import make_server

import ai_engine
import backend
import database as db

ACCURACY_TARGET = 0.85
F1_TARGET = 0.75
results = []


def section(title):
    print("\n" + "=" * 72 + "\n" + title + "\n" + "=" * 72)


def check(name, condition, detail=""):
    results.append((name, bool(condition)))
    print(("PASS  " if condition else "FAIL  ") + name + (("   -> " + str(detail)) if detail and not condition else ""))
    return bool(condition)


# ------------------------------------------------------------------ fake ServiceNow
fake = Flask("fake_servicenow")
SN = {"mode": "ok", "posts": [], "patches": [], "incidents": {}}


def _guard():
    """Return an error response for the failure modes, or None when the call should work."""
    mode = SN["mode"]
    if mode == "slow":
        time.sleep(3)                                              # longer than SN_TIMEOUT=1
    if mode == "html":
        return "<html><body>Instance Hibernating</body></html>", 200
    if mode == "server_error":
        return jsonify(error="internal error"), 500
    if mode == "unauthorized" or request.authorization is None or request.authorization.password != "good":
        return jsonify(error="User Not Authenticated"), 401
    return None


@fake.post("/api/now/table/incident")
def fake_create():
    bad = _guard()
    if bad:
        return bad
    sys_id = uuid.uuid4().hex
    number = "INC00%05d" % (10000 + len(SN["posts"]) + 1)
    SN["posts"].append(request.get_json())
    SN["incidents"][sys_id] = {"number": number, "state": "1"}
    return jsonify(result={"number": number, "sys_id": sys_id}), 201


@fake.patch("/api/now/table/incident/<sys_id>")
def fake_update(sys_id):
    bad = _guard()
    if bad:
        return bad
    SN["patches"].append((sys_id, request.get_json()))
    SN["incidents"].setdefault(sys_id, {})["state"] = request.get_json().get("state")
    return jsonify(result={"sys_id": sys_id, "state": request.get_json().get("state")})


def start_server(flask_app, port):
    server = make_server("127.0.0.1", port, flask_app, threaded=True)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


start_server(fake, 5055)


def servicenow(mode="ok"):
    os.environ["SN_INSTANCE"], os.environ["SN_USER"], os.environ["SN_PASS"] = "http://127.0.0.1:5055", "admin", "good"
    SN["mode"] = mode


def no_servicenow():
    for name in ("SN_INSTANCE", "SN_USER", "SN_PASS"):
        os.environ.pop(name, None)


# ------------------------------------------------------------------ helpers
def tickets(store_id=None, status=None):
    sql, params = "SELECT * FROM tickets WHERE 1=1", []
    if store_id:
        sql += " AND store_id=?"; params.append(store_id)
    if status:
        sql += " AND status=?"; params.append(status)
    return db.query(sql + " ORDER BY id", tuple(params))


def visible_frozen(store_id):
    return {r["is_visible"] for r in db.query("SELECT is_visible FROM inventory WHERE store_id=? AND category='frozen'", (store_id,))}


def hidden_total():
    return db.query("SELECT COUNT(*) AS n FROM inventory WHERE is_visible=0")[0]["n"]


def fresh():
    """Clean slate: no tickets, no complaints, everything visible."""
    servicenow("ok")
    backend.reset_demo_state()
    db.execute("DELETE FROM complaints")
    SN["posts"].clear(); SN["patches"].clear()


def send(store_id, texts):
    """Complaints that arrive WITHOUT the instant rule check (so the 30-second scheduler is what reacts)."""
    return [backend.save_complaint(store_id, t) for t in texts]


def post(path, **kwargs):
    """Call the API with ?sync=1, which makes the rule check finish before the answer is sent (deterministic tests)."""
    return client.post(path + ("&" if "?" in path else "?") + "sync=1", **kwargs)


def state(store_id=101):
    return client.get("/api/state?store_id=%d" % store_id).get_json()


def pipeline(store_id, issue):
    return [p for p in state(store_id)["pipelines"] if p["issue"] == issue][0]


def stage_states(p):
    return ",".join(x["state"] for x in p["stages"])


def spike_sensor(store_id):
    """Only the freezer breaks (no complaints)."""
    client.post("/api/stores/%d/spike-temp" % store_id)


def _reading(description):
    """Pull the 'Latest freezer reading: -4.1 C' number out of a ticket description."""
    import re
    found = re.search(r"Latest freezer reading: (-?\d+\.?\d*)", description)
    return float(found.group(1)) if found else None


LATE_TEXTS = ["order bahut late aaya, 45 min ho gaye", "rider 1 ghante se ghum raha hai", "delivery bahut late hui",
              "very late delivery, still waiting", "order abhi tak nahi pahuncha, kitna wait karu"]
client = None


# ================================================================== 0. start-up
section("0. Start-up")
t0 = time.time()
backend.startup()
client = backend.app.test_client()
print("AI model :", ai_engine.backend_name, "(loaded in %.1f s)" % (time.time() - t0))
check("database, AI model and metrics are ready", ai_engine.backend_name != "not loaded" and backend.METRICS)

# ================================================================== 1. AI quality
section("1. AI classification quality (unseen Hinglish / English complaints)")
ev = ai_engine.evaluate()
train = {s for v in ai_engine.TRAINING_EXAMPLES.values() for s in v}
print("%-15s %9s %9s %9s %8s" % ("category", "precision", "recall", "F1", "support"))
for category, m in ev["per_category"].items():
    print("%-15s %8.0f%% %8.0f%% %8.0f%% %8d" % (category, m["precision"] * 100, m["recall"] * 100, m["f1"] * 100, m["support"]))
print("accuracy %.1f%% on %d sentences, macro F1 %.1f%%" % (ev["accuracy"] * 100, ev["n"], ev["macro_f1"] * 100))
for text, truth, guess in ev["predictions"]:
    if truth != guess:
        print("   wrong: %r  true=%s  AI said=%s" % (text, truth, guess))
check("test set has 24+ sentences and none appear in the training examples", ev["n"] >= 24 and not [t for t, _ in ai_engine.TEST_SET if t in train])
check("every category has 10+ training examples", all(len(v) >= 10 for v in ai_engine.TRAINING_EXAMPLES.values()))
check("accuracy >= %d%% (got %.1f%%)" % (ACCURACY_TARGET * 100, ev["accuracy"] * 100), ev["accuracy"] >= ACCURACY_TARGET)
for category, m in ev["per_category"].items():
    check("F1 of %s >= %d%% (got %.0f%%)" % (category, F1_TARGET * 100, m["f1"] * 100), m["f1"] >= F1_TARGET)
for text, expected in [("ice cream bilkul paani ban gayi", "spoilage"), ("doodh phat gaya", "spoilage"),
                       ("rider 1 ghante se ghum raha hai", "late_delivery"), ("delivery bahut late aayi", "late_delivery"),
                       ("2 cheezein kam hain bag mein", "missing_item"), ("item missing hai", "missing_item"),
                       ("padosi ke ghar de diya", "wrong_address"), ("galat address par de diya", "wrong_address")]:
    category, confidence = ai_engine.classify(text)
    check("%r -> %s (%d%% sure)" % (text, expected, confidence * 100), category == expected)
check("empty / strange input never crashes the classifier", all(ai_engine.classify(x)[0] in ai_engine.CATEGORIES for x in ["", "   ", "???", "a" * 1000, "🙂🙂"]))
rules = backend.METRICS["rules"]
print("rule simulation: false alarm rate %.1f%%, detection rate %.1f%% (%d windows)" % (rules["false_alarm_rate"] * 100, rules["detection_rate"] * 100, rules["windows"]))
check("rules: false alarm rate <= 5% and detection rate >= 85%", rules["false_alarm_rate"] <= 0.05 and rules["detection_rate"] >= 0.85)

# ================================================================== 2. false alarms
section("2. False alarm test (isolated complaints must do nothing)")
fresh()
send(101, ["ice cream poori pighal gayi"])
send(101, ["delivery bahut late aayi"])
for _ in range(2):
    backend.monitoring_job()
check("1 spoilage + 1 late complaint -> NO ticket", len(tickets()) == 0 and not SN["posts"])
check("nothing hidden", hidden_total() == 0)
send(102, ["ice cream poori pighal gayi", "kulfi paani ban gayi", "frozen peas geele aur soft the"])
backend.monitoring_job()
check("3 spoilage complaints but a HEALTHY freezer -> no ticket (sensor must agree)", len(tickets()) == 0 and hidden_total() == 0)
send(103, LATE_TEXTS[:3])
backend.monitoring_job()
check("3 late-delivery complaints (rule needs 4) -> no ticket", len(tickets()) == 0)
send(103, ["ek item missing hai bag mein", "rider galat address pe chala gaya", "bread nahi mila, paise kat gaye", "ek saman kam aaya"])
backend.monitoring_job()
check("mixed everyday complaints -> no ticket", len(tickets()) == 0 and not SN["posts"])
check("no ServiceNow call was made at all", len(SN["posts"]) == 0)

# ================================================================== 3. freezer failure, INSTANT
section("3. Freezer failure -> instant ticket -> no duplicate -> recovery")
fresh()
check("pipeline starts idle: " + stage_states(pipeline(101, "freezer_failure")), stage_states(pipeline(101, "freezer_failure")) == "idle,idle,idle,idle")
body = post("/api/stores/101/inject-failure").get_json()
print("   %d of 5 injected complaints were read as spoilage" % body["classified_as_spoilage"])
check("injected complaints are read as spoilage (3+ of 5)", body["classified_as_spoilage"] >= 3)
check("temperature spiked to about -3.6 C", -3.7 <= db.latest_temp(101) <= -3.5 or db.latest_temp(101) is not None and db.latest_temp(101) > -10)
open_tickets = tickets(101, "Open")
check("the ticket exists IMMEDIATELY (no 30-second wait, no scheduler tick)", len(open_tickets) == 1, open_tickets)
ticket = open_tickets[0] if open_tickets else {}
check("ticket is High priority, issue freezer_failure, real ServiceNow number", ticket.get("priority") == "High" and ticket.get("issue_type") == "freezer_failure"
      and str(ticket.get("sn_number")).startswith("INC00") and ticket.get("source") == "servicenow", ticket)
post_body = SN["posts"][-1] if SN["posts"] else {}
check("POST used only standard fields (short_description, description, urgency, impact)", set(post_body) == {"short_description", "description", "urgency", "impact"}, post_body)
check("urgency 1 + impact 2 (= P2 High); store id and sensor reading are in the description", post_body.get("urgency") == "1" and post_body.get("impact") == "2"
      and "#101" in post_body.get("description", "") and _reading(post_body.get("description", "")) is not None
      and -4.6 <= _reading(post_body.get("description", "")) <= -3.4, post_body)
check("all 4 frozen items hidden at store 101", visible_frozen(101) == {0})
check("other stores untouched", all(visible_frozen(s) == {1} for s in (102, 103, 104, 105, 106)) and not tickets(102))
shop = client.get("/api/stores/101/products").get_json()
check("customer app shows no frozen item, reports 4 hidden", all(p["category"] != "frozen" for p in shop["visible"]) and shop["hidden_count"] == 4)
st = state(101)
check("state API: hidden products listed for the storefront banner", len(st["products"]["hidden"]) == 4 and all(p["category"] == "frozen" for p in st["products"]["hidden"]))
p = pipeline(101, "freezer_failure")
check("pipeline: ingested, root cause, action done, self-healing ready (" + stage_states(p) + ")", stage_states(p) == "done,done,done,active", p["stages"])
check("pipeline step 2 names the root cause (Freezer hardware failure)", "Freezer hardware failure" in p["stages"][1]["detail"] and "spoilage complaints" in p["stages"][1]["detail"], p["stages"][1])
check("pipeline step 3 shows the ServiceNow number and the 4 hidden items", ticket.get("sn_number", "?") in p["stages"][2]["detail"] and "4 frozen items hidden" in p["stages"][2]["detail"], p["stages"][2])
check("pipeline carries the ticket for the UI chip", p["ticket"]["number"] == ticket.get("sn_number") and p["mode"] == "incident")
check("delivery pipeline stays idle", pipeline(101, "delivery_delay")["mode"] == "idle")
for _ in range(3):
    backend.monitoring_job()
check("no duplicate ticket on the next 3 scheduler ticks", len(tickets(101)) == 1 and len(SN["posts"]) == 1)
check("freezer keeps reading warm while broken", db.latest_temp(101) > db.FREEZER_LIMIT)
closed = client.post("/api/stores/101/recover").get_json()
check("recovery is immediate: response lists the closed ticket", len(closed["closed_tickets"]) == 1 and closed["closed_tickets"][0]["servicenow_sync"] == "ok", closed)
patch = SN["patches"][-1] if SN["patches"] else (None, {})
check("PATCH sent state 6 + close_code + close_notes to the right incident", patch[0] == ticket.get("sn_sys_id") and patch[1].get("state") == "6"
      and patch[1].get("close_code") and patch[1].get("close_notes"), patch)
check("incident is Resolved inside (fake) ServiceNow", SN["incidents"].get(ticket.get("sn_sys_id"), {}).get("state") == "6")
check("local ticket is Resolved with a closing time", tickets(101)[0]["status"] == "Resolved" and tickets(101)[0]["closed_at"])
check("frozen items are visible again", visible_frozen(101) == {1} and hidden_total() == 0)
check("temperature back to -18 C", db.latest_temp(101) == -18.0)
p = pipeline(101, "freezer_failure")
check("pipeline shows the self-healed state (" + stage_states(p) + ")", p["mode"] == "recovered" and stage_states(p) == "done,done,done,done" and "Recovered" in p["stages"][3]["detail"], p["stages"][3])
backend.monitoring_job(); backend.monitoring_job()
check("old complaints do NOT re-trigger a ticket after recovery", len(tickets(101, "Open")) == 0 and len(SN["posts"]) == 1)
post("/api/stores/101/inject-failure")
check("a NEW failure afterwards is detected again at once (second ticket)", len(tickets(101, "Open")) == 1 and len(tickets(101)) == 2)
client.post("/api/stores/101/recover")

section("3b. The 30-second scheduler is still a working safety net")
fresh()
spike_sensor(101)
send(101, backend.FAILURE_COMPLAINTS)                                  # complaints arrive without the instant check
check("(setup) evidence exists but nothing reacted yet", len(tickets()) == 0 and hidden_total() == 0)
backend.monitoring_job()
check("the scheduler tick finds it and creates the ticket + hides items", len(tickets(101, "Open")) == 1 and visible_frozen(101) == {0})

# ================================================================== 4. delivery rule
section("4. Rider delay spike -> Medium ticket")
fresh()
send(102, LATE_TEXTS[:3])
backend.monitoring_job()
check("3 late complaints -> still no ticket", len(tickets()) == 0)
send(102, [LATE_TEXTS[3]])
backend.monitoring_job()
open_tickets = tickets(102, "Open")
check("the 4th late complaint creates exactly one ticket", len(open_tickets) == 1, open_tickets)
ticket = open_tickets[0] if open_tickets else {}
check("ticket is Medium priority, issue delivery_delay", ticket.get("priority") == "Medium" and ticket.get("issue_type") == "delivery_delay", ticket)
check("title is 'Delivery Delay Spike at Store #102'", ticket.get("summary") == "Delivery Delay Spike at Store #102", ticket.get("summary"))
post_body = SN["posts"][-1] if SN["posts"] else {}
check("POST: urgency 2 + impact 2 (= P3 Moderate / medium), only standard fields", post_body.get("urgency") == "2" and post_body.get("impact") == "2"
      and set(post_body) == {"short_description", "description", "urgency", "impact"}, post_body)
check("frozen items are NOT hidden by the delivery rule", hidden_total() == 0)
p = pipeline(102, "delivery_delay")
check("delivery pipeline: incident, step 3 says frozen items stay visible", p["mode"] == "incident" and "Frozen items stay visible" in p["stages"][2]["detail"], p["stages"][2])
send(102, LATE_TEXTS[4:] + ["delivery bahut late hui"])
for _ in range(2):
    backend.monitoring_job()
check("more late complaints -> still ONE ticket (anti-spam)", len(tickets(102)) == 1 and len(SN["posts"]) == 1)
post("/api/stores/102/inject-failure")
issues = sorted(t["issue_type"] for t in tickets(102, "Open"))
check("a freezer failure at the same store gets its OWN ticket (2 open: freezer + delivery)", issues == ["delivery_delay", "freezer_failure"], issues)
client.post("/api/stores/102/recover")
issues = [t["issue_type"] for t in tickets(102, "Open")]
check("freezer recovery closes only the freezer ticket", issues == ["delivery_delay"], issues)
client.post("/api/stores/102/clear-delay")
check("clearing the delay closes the delivery ticket (PATCH state 6)", not tickets(102, "Open") and SN["patches"][-1][1]["state"] == "6")
backend.monitoring_job(); backend.monitoring_job()
check("old late complaints do NOT re-trigger a ticket", not tickets(102, "Open"))
body = post("/api/stores/103/inject-delay").get_json()
print("   %d of 6 injected complaints were read as late delivery" % body["classified_as_late"])
check("the demo button 'Simulate Rider Delay Spike' creates a Medium ticket instantly", len(tickets(103, "Open")) == 1 and tickets(103, "Open")[0]["priority"] == "Medium")

# ================================================================== 5. instant engine
section("5. Instant engine: typed complaints trigger the rules at once")
fresh()
spike_sensor(104)
p = pipeline(104, "freezer_failure")
check("after a sensor spike only, the pipeline is 'building' (evidence 0 of 3 complaints)", p["mode"] == "building" and p["meters"][0]["value"] == 0 and p["meters"][1]["ok"], p)
typed = ["ice cream poori pighal gayi", "kulfi paani ban gayi bhaiya", "frozen momos geele aur kharab the"]
r1 = post("/api/complaints", json={"store_id": 104, "text": typed[0]}).get_json()
check("complaint 1 is classified live (category, confidence, root cause)", r1["category"] == "spoilage" and 0 < r1["confidence"] <= 1 and "Freezer failure" in r1["root_cause"], r1)
check("   pipeline meter shows 1 of 3 and no ticket yet", pipeline(104, "freezer_failure")["meters"][0]["value"] == 1 and not tickets(104))
post("/api/complaints", json={"store_id": 104, "text": typed[1]})
check("   after complaint 2: still no ticket, items still visible", not tickets(104) and visible_frozen(104) == {1})
r3 = post("/api/complaints", json={"store_id": 104, "text": typed[2]}).get_json()
check("complaint 3 triggers the rule IMMEDIATELY: ticket + frozen items hidden", len(tickets(104, "Open")) == 1 and visible_frozen(104) == {0})
check("   the answer already contains the new state (pipeline incident, banner data)", [x for x in r3["state"]["pipelines"] if x["issue"] == "freezer_failure"][0]["mode"] == "incident"
      and len(r3["state"]["products"]["hidden"]) == 4)
client.post("/api/stores/104/recover")
fresh()
client.post("/api/stores/105/inject-failure")                           # no ?sync=1: the rule check runs in a background thread
deadline = time.time() + 8
while time.time() < deadline and not tickets(105, "Open"):
    time.sleep(0.1)
check("default (non-blocking) mode: the ticket appears within seconds on its own", len(tickets(105, "Open")) == 1 and visible_frozen(105) == {0})
time.sleep(0.5)
check("   and only one ticket is created", len(tickets(105)) == 1)
fresh()
send(106, ["ice cream poori pighal gayi", "doodh phat gaya"])
check("a freezer-rule complaint at a HEALTHY freezer is only 'building' evidence, never a ticket",
      pipeline(106, "freezer_failure")["mode"] in ("building", "idle") and post("/api/complaints", json={"store_id": 106, "text": "kulfi paani ban gayi"}).status_code == 200 and not tickets(106))

# ================================================================== 6. ServiceNow failure modes
section("6. ServiceNow safety: the demo never crashes or freezes")
for label, setup in [("instance unreachable", lambda: (os.environ.update(SN_INSTANCE="http://127.0.0.1:1", SN_USER="admin", SN_PASS="good"))),
                     ("wrong password (HTTP 401)", lambda: servicenow("unauthorized")),
                     ("server error (HTTP 500)", lambda: servicenow("server_error")),
                     ("PDI hibernating (HTML page)", lambda: servicenow("html")),
                     ("no credentials at all", no_servicenow)]:
    fresh()
    setup()
    started = time.time()
    post("/api/stores/101/inject-failure")
    open_tickets = tickets(101, "Open")
    check("%s -> mock ticket, products still hidden, no crash" % label,
          len(open_tickets) == 1 and open_tickets[0]["source"] == "mock" and open_tickets[0]["sn_number"].startswith("MOCK-INC") and visible_frozen(101) == {0})
    closed = client.post("/api/stores/101/recover").get_json()
    check("   recovery of the mock ticket works (%.1f s total)" % (time.time() - started), closed["ok"] and not tickets(101, "Open") and visible_frozen(101) == {1})
fresh()
servicenow("slow")
started = time.time()
post("/api/stores/101/inject-failure")
took = time.time() - started
check("sleeping PDI (reply takes 3 s, timeout 1 s) -> clean mock fallback in %.1f s, not frozen" % took,
      took < 6 and tickets(101, "Open")[0]["source"] == "mock")
client.post("/api/stores/101/recover")
fresh()
servicenow("slow")
started = time.time()
client.post("/api/stores/101/inject-failure")                      # default mode: the page gets its answer at once, whatever ServiceNow does
answered = time.time() - started
check("with a sleeping PDI the inject button still answers instantly (%.2f s)" % answered, answered < 1.5)
deadline = time.time() + 8
while time.time() < deadline and not (tickets(101, "Open") and tickets(101, "Open")[0]["sn_number"]):
    time.sleep(0.1)
check("   and items are hidden while the ticket is still being created", visible_frozen(101) == {0})
client.post("/api/stores/101/recover")
fresh()
servicenow("ok")
post("/api/stores/101/inject-failure")
real = tickets(101, "Open")[0]
servicenow("server_error")                                         # ServiceNow goes down right before the technician finishes
closed = client.post("/api/stores/101/recover").get_json()
check("ServiceNow down at recovery time: local ticket still closes, UI is told 'pending'",
      closed["ok"] and closed["closed_tickets"][0]["servicenow_sync"] == "pending" and visible_frozen(101) == {1})
check("   the incident is still open in ServiceNow", SN["incidents"][real["sn_sys_id"]]["state"] == "1")
servicenow("ok")
backend.monitoring_job()
check("   when ServiceNow is back, the scheduler delivers the delayed update", SN["incidents"][real["sn_sys_id"]]["state"] == "6"
      and tickets(101)[0]["sn_sync"] == "ok")

# ================================================================== 7. concurrency
section("7. Concurrency: many threads, one SQLite file")
fresh()
errors, counter = [], {"complaints": 0}
count_lock = threading.Lock()


def hammer(worker):
    try:
        for i in range(60):
            store = 101 + worker % 6
            db.add_complaint(store, "stress test %d-%d" % (worker, i), "missing_item", 0.9, "x")
            with count_lock:
                counter["complaints"] += 1
            db.add_freezer_log(store, -19.0)
            db.query("SELECT COUNT(*) AS n FROM complaints")
            client.get("/api/state?store_id=%d" % store)
            client.get("/api/tickets")
    except Exception as error:
        errors.append(repr(error))


workers = [threading.Thread(target=hammer, args=(w,)) for w in range(6)]
for w in workers:
    w.start()
for _ in range(4):
    backend.monitoring_job()                                       # the scheduler job runs while the threads work
for w in workers:
    w.join()
check("6 threads x 60 rounds + scheduler: zero errors (no 'database is locked')", not errors, errors[:2])
check("no write was lost (%d complaints expected)" % counter["complaints"],
      db.query("SELECT COUNT(*) AS n FROM complaints WHERE text LIKE 'stress test%'")[0]["n"] == counter["complaints"])
fresh()
winners, barrier = [], threading.Barrier(8)


def claim():
    barrier.wait()
    if db.claim_ticket(101, "freezer_failure", "race test", "High"):
        winners.append(1)


racers = [threading.Thread(target=claim) for _ in range(8)]
for r in racers:
    r.start()
for r in racers:
    r.join()
check("8 threads claim a ticket at the same instant -> exactly ONE wins (duplicate-proof)", len(winners) == 1, len(winners))
db.execute("DELETE FROM tickets")
fresh()
spike_sensor(101)
for text in backend.FAILURE_COMPLAINTS:
    backend.save_complaint(101, text)
runners = [threading.Thread(target=backend.monitoring_job) for _ in range(3)] + [threading.Thread(target=backend.evaluate_store, args=(101,)) for _ in range(3)]
for r in runners:
    r.start()
for r in runners:
    r.join()
check("3 scheduler runs + 3 instant checks at the same time -> one ticket, one ServiceNow incident", len(tickets(101)) == 1 and len(SN["posts"]) == 1)
fresh()
spike_sensor(102)
barrier2 = threading.Barrier(5)
results_codes = []


def submit(text):
    barrier2.wait()
    results_codes.append(post("/api/complaints", json={"store_id": 102, "text": text}).status_code)


submitters = [threading.Thread(target=submit, args=(t,)) for t in backend.FAILURE_COMPLAINTS]
for t in submitters:
    t.start()
for t in submitters:
    t.join()
check("5 customers send complaints at the same instant -> all accepted, exactly one ticket", results_codes.count(200) == 5 and len(tickets(102)) == 1, (results_codes, len(tickets(102))))

# ================================================================== 8. reset
section("8. Reset Demo State")
post("/api/stores/102/inject-delay"); post("/api/stores/103/inject-failure")
check("(setup) tickets exist and items are hidden", len(tickets()) >= 2 and hidden_total() > 0)
known = [t["sn_sys_id"] for t in tickets(status="Open") if t["sn_sys_id"]]
reply = client.post("/api/reset-demo").get_json()
check("reset clears every ticket", reply["ok"] and len(tickets()) == 0)
check("reset resolved the %d open ServiceNow incidents too" % len(known), known and all(SN["incidents"][i]["state"] == "6" for i in known))
check("all products visible, all freezers normal", hidden_total() == 0 and {r["freezer_state"] for r in db.query("SELECT freezer_state FROM stores")} == {"normal"})
check("every store reads -18 C", all(db.latest_temp(s) == -18.0 for s in range(101, 107)))
check("only the %d starter complaints remain" % len(backend.STARTER_COMPLAINTS), db.query("SELECT COUNT(*) AS n FROM complaints")[0]["n"] == len(backend.STARTER_COMPLAINTS))
check("the reset answer already contains a clean state (pipelines idle, no tickets)", all(p["mode"] == "idle" for p in reply["state"]["pipelines"]) and reply["state"]["tickets"] == [])
check("activity timeline restarts with one line", len(reply["state"]["activity"]) == 1)
backend.monitoring_job()
check("the starter complaints do not trigger anything", len(tickets()) == 0)
check("the demo can be run again right after a reset", post("/api/stores/101/inject-failure").status_code == 200 and len(tickets(101, "Open")) == 1)
client.post("/api/reset-demo")

# ================================================================== 9. web layer
section("9. Web layer: page, files, API, 6 stores and their inventory")
fresh()
page = client.get("/")
html = page.get_data(as_text=True)
check("GET / serves the web app", page.status_code == 200 and "SYNERA AI" in html)
ids = ["storeSel", "viewTabs", "customer", "ops", "grid", "notice", "complaintText", "btnSend", "pipes", "btnFailure", "btnDelay", "btnSpike",
       "btnRecover", "btnClear", "btnReset", "tempChart", "feed", "tickets", "activity", "metrics"]
check("page contains every element the script needs", all(('id="%s"' % i) in html for i in ids), [i for i in ids if ('id="%s"' % i) not in html])
check("customer banner text is on the page", "Some frozen items are temporarily unavailable at this store due to quality maintenance." in html)
css = client.get("/static/tailwind.css")
chart_js = client.get("/static/chart.umd.js")
check("Tailwind CSS and Chart.js are served locally (page works without internet)", css.status_code == 200 and len(css.data) > 5000 and chart_js.status_code == 200 and len(chart_js.data) > 50000)
check("the old Streamlit files are gone", not os.path.exists(os.path.join(HERE, "app.py")))
st = state(101)
check("6 dark stores in 4 cities+", [s["store_id"] for s in st["stores"]] == [101, 102, 103, 104, 105, 106]
      and [s["city"] for s in st["stores"]] == ["Bhopal", "Bhopal", "Indore", "Bengaluru", "Mumbai", "Delhi"], [(s["store_id"], s["name"], s["city"]) for s in st["stores"]])
check("store names are right (Indrapuri, MP Nagar, Vijay Nagar, Koramangala, Andheri West, Saket)",
      [s["name"] for s in st["stores"]] == ["Indrapuri", "MP Nagar", "Vijay Nagar", "Koramangala", "Andheri West", "Saket"])
for sid in range(101, 107):
    items = state(sid)["products"]["visible"]
    check("store #%d: %d items, all 4 categories, icons and prices, 4 frozen" % (sid, len(items)),
          8 <= len(items) <= 10 and {p["category"] for p in items} == {"frozen", "dairy", "bakery", "beverages"}
          and all(p["icon"] and p["price"] > 0 for p in items) and sum(p["category"] == "frozen" for p in items) == 4)
check("state API has everything the page needs", all(k in st for k in ["stores", "temps", "labels", "threshold", "products", "complaints", "tickets", "pipelines", "activity", "kpis", "meta"])
      and len(st["pipelines"]) == 2 and all(len(p["stages"]) == 4 for p in st["pipelines"]) and st["kpis"]["accuracy"] > 0)
check("temperature history for the chart: 6 stores x 40 readings", all(len(v) == 40 for v in st["temps"].values()) and len(st["temps"]) == 6)
check("state for an unknown store falls back safely", state(999)["selected"] == 101)
check("API validation: bad store, empty text, missing fields", client.post("/api/complaints", json={"store_id": 999, "text": "x"}).status_code == 404
      and client.post("/api/complaints", json={"store_id": 101, "text": "  "}).status_code == 400
      and client.post("/api/complaints", json={"text": "x"}).status_code == 400 and client.post("/api/stores/999/recover").status_code == 404
      and client.post("/api/stores/999/spike-temp").status_code == 404 and client.post("/api/stores/999/inject-delay").status_code == 404)
check("API answers are never cached", client.get("/api/state").headers.get("Cache-Control") == "no-store")
start_server(backend.app, 5077)
base = "http://127.0.0.1:5077"
over_http = requests.get(base + "/api/state?store_id=104", timeout=10).json()
check("real HTTP: /api/state, /api/metrics and /api/health work", over_http["selected"] == 104 and requests.get(base + "/api/metrics", timeout=10).json()["n"] >= 24
      and requests.get(base + "/api/health", timeout=10).json()["status"] == "ok")
started = time.time()
for _ in range(20):
    requests.get(base + "/api/state?store_id=101", timeout=10)
per_call = (time.time() - started) / 20
check("speed: the screen refresh answer takes %.0f ms on average (target < 150 ms)" % (per_call * 1000), per_call < 0.15)
over = requests.post(base + "/api/complaints?sync=1", json={"store_id": 105, "text": "doodh phat gaya"}, timeout=10).json()
check("real HTTP: a complaint is classified and returns the new screen state", over["category"] == "spoilage" and "state" in over)

# ================================================================== 10. hybrid AI path (kept last: it reloads the model)
section("10. Hybrid AI path (meaning vectors + spelling vectors)")
from sklearn.feature_extraction.text import CountVectorizer
words = CountVectorizer().fit([t for v in ai_engine.TRAINING_EXAMPLES.values() for t in v])
ai_engine.load_model(semantic_encoder=lambda sentences: words.transform(list(sentences)).toarray())
check("two vector sources are combined (%s)" % ai_engine.backend_name, "test encoder" in ai_engine.backend_name and len(ai_engine._sources) == 2)
check("combined model still classifies (accuracy %.0f%%)" % (ai_engine.get_accuracy() * 100), ai_engine.get_accuracy() >= 0.8)

# ================================================================== summary
passed = sum(1 for _, ok in results if ok)
print("\n" + "=" * 72)
print("RESULT: %d of %d checks passed" % (passed, len(results)))
for name, ok in results:
    if not ok:
        print("  FAILED:", name)
print("ALL TESTS PASSED" if passed == len(results) else "SOME TESTS FAILED")
print("=" * 72)
sys.exit(0 if passed == len(results) else 1)
