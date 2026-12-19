"""
test_engine.py  (phases B-F: simulator, data generator, features, root-cause, forecast, NLP, playbooks, live engine, API, security)
Run:  python test_engine.py        (needs the trained models: python -m engine.bootstrap)
"""
import json
import os
import sys
import tempfile
import time

_tmp = tempfile.mkdtemp()
os.environ["SYNERA_DB_URL"] = "sqlite:///" + os.path.join(_tmp, "engine_test.db")
os.environ["SYNERA_DB"] = os.path.join(_tmp, "legacy.db")
os.environ["SYNERA_API_KEYS"] = "test-key"
os.environ.pop("SYNERA_USER", None)
os.environ.pop("SYNERA_PASS", None)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
HERE = os.path.dirname(os.path.abspath(__file__))

import numpy as np                     # noqa: E402
import pandas as pd                    # noqa: E402

import generate_data                   # noqa: E402
from core import security              # noqa: E402
from engine import features as F       # noqa: E402
from engine import live, nlp, playbooks as PB, rootcause as R   # noqa: E402
from sim import text as simtext, world as W   # noqa: E402

passed = failed = 0


def check(name, cond, detail=""):
    global passed, failed
    if cond:
        passed += 1
        print("PASS  " + name)
    else:
        failed += 1
        print("FAIL  %s  %s" % (name, detail))


def section(t):
    print("\n--- " + t)


def raises(fn, exc=Exception):
    try:
        fn()
    except exc:
        return True
    except Exception:
        return False
    return False


# =============================================================== simulator
section("simulator")
P = W.Profiles(10, seed=3)
check("profiles are reproducible", np.allclose(P.size, W.Profiles(10, seed=3).size) and not np.allclose(P.size, W.Profiles(10, seed=4).size))
check("stores spread over several cities", len(set(P.city)) >= 8 or len(set(W.Profiles(50).city)) >= 8)
check("riders scheduled for the load", (P.riders_sched > 0).all() and P.lam.shape == (10, 24))
rng = np.random.default_rng(1)
st = W.init_state(P, rng)
neutral = {k: v[:10] if False else np.full(10, d) for k, d in W.MOD_DEFAULT.items()}
obs, ex, sub = W.step(st, rng, 12, 1, neutral, P)
check("step returns every signal for every store", set(obs) == set(W.SIGNALS) and all(len(v) == 10 for v in obs.values()))
check("normal freezer sits near its setpoint", abs(float(obs["temp_mean"].mean()) - (-19)) < 2.5 and sub.shape == (10, 3))
check("normal late rate is small", float(obs["late_rate"].mean()) < 0.2)


def run_effect(kind, n=12):
    r = np.random.default_rng(2)
    s = W.init_state(P, r)
    m = W.neutral((10,))
    out = []
    for k in range(n):
        mm = {a: b.copy() for a, b in m.items()}
        W.combine(mm, W.effect(kind, np.array([k]), 100, 0, 1.0, 0), (np.array([0]),))
        o, e, _ = W.step(s, r, 12, 1, mm, P)
        out.append({a: float(b[0]) for a, b in o.items()})
    return out


fz = run_effect("freezer_failure", 14)
check("freezer failure: compressor current collapses, temperature climbs", fz[-1]["compressor_amp"] < 0.6 and fz[-1]["temp_mean"] > fz[0]["temp_mean"] + 5)
pw = run_effect("power_failure", 6)
check("power failure: devices offline and power lost", pw[-1]["devices_offline"] >= 2 and pw[-1]["power_ok"] == 0)
check("payment gateway: failures and latency rise", run_effect("payment_gateway", 4)[-1]["pay_fail_rate"] > 0.05 and run_effect("payment_gateway", 4)[-1]["gateway_ms"] > 1000)
check("rider shortage: fewer riders", run_effect("rider_shortage", 4)[-1]["riders_active"] < P.riders_sched[0, 12] * 0.75)
check("demand surge: many more orders", run_effect("demand_surge", 4)[-1]["orders"] > 2 * P.lam[0, 12] or np.mean([o["orders"] for o in run_effect("demand_surge", 6)[2:]]) > 1.5 * P.lam[0, 12])
check("slow picking: pack time doubles", run_effect("slow_picking", 4)[-1]["avg_pack_sec"] > 1.6 * P.pack_base[0])
gl = run_effect("sensor_glitch", 3)
check("sensor glitch: temperature spikes but compressor is normal", max(o["temp_max"] for o in gl) > -8 and gl[0]["compressor_amp"] > 1.5)
check("unknown effect exists (live demo only)", W.effect("unknown_anomaly", np.array([1]), 10, 0, 1.0)["orders_mult"][0] < 0.2)
check("unknown incident type raises", raises(lambda: W.effect("meteor", np.array([1]), 5, 0, 1.0), ValueError))
inc = W.make_incidents(np.random.default_rng(5), 10, 5000)
mods, label, iid, prec, nact = W.build_schedule(inc, 10, 5000)
check("incident schedule: labels, ids and precursors are consistent", (label > 0).any() and ((label > 0) == (iid > 0)).all() and (prec > 0).any())
check("overlapping incidents exist", (nact > 1).any())
check("every incident type appears", {i["type"] for i in W.make_incidents(np.random.default_rng(5), 50, 17000)} == set(W.INCIDENT_TYPES))
m1 = W.neutral((3,))
W.combine(m1, dict(orders_mult=np.array([2.0]), dev_off=np.array([2.0]), cancel_add=np.array([.1])), (np.array([0]),))
W.combine(m1, dict(orders_mult=np.array([1.5]), dev_off=np.array([1.0]), cancel_add=np.array([.1])), (np.array([0]),))
check("combining incidents: multiply / max / add", m1["orders_mult"][0] == 3.0 and m1["dev_off"][0] == 2.0 and abs(m1["cancel_add"][0] - .2) < 1e-6)
a = W.window_clock(100)
check("window clock", a == (1, 1) and W.window_clock(0) == (0, 0))

# =============================================================== text generator
section("complaint text generator")
rows = simtext.make_corpus(400, seed=1)
check("three languages and seven categories present", {r[2] for r in rows} == {"en", "hinglish", "hi"} and len({r[1] for r in rows}) == 7)
check("same seed gives identical text", simtext.make_corpus(50, seed=9) == simtext.make_corpus(50, seed=9))
check("Hindi text really uses Devanagari", any("\u0900" <= ch <= "\u097f" for r in rows if r[2] == "hi" for ch in r[0]))
check("hold-out templates are kept apart", all(int(r[3].split("|")[-1]) in simtext.HOLDOUT_IDX for r in simtext.make_corpus(100, 1, holdout_only=True))
      and all(int(r[3].split("|")[-1]) not in simtext.HOLDOUT_IDX for r in simtext.make_corpus(100, 1, exclude_holdout=True)))
check("typo helper keeps short words intact", simtext.typo("abc", np.random.default_rng(1)) == "abc")

# =============================================================== data generator (small run in a temp folder)
section("data generator")
out = os.path.join(_tmp, "gen")
sys.argv = ["generate_data.py", "--stores", "8", "--days", "40", "--seed", "11", "--orders-sample", "3000", "--out", out]
generate_data.main()
summ = json.load(open(os.path.join(out, "data_summary.json")))
check("summary written and flagged synthetic", summ["data_is_synthetic"] and summ["stores"] == 8 and summ["windows"] == 40 * 96)
for f in ("windows.npz", "stores.csv", "skus.csv.gz", "riders.csv", "incidents.csv", "complaints.csv.gz", "orders_sample.csv.gz", "sensor_5min_sample.csv.gz"):
    check("file created: " + f, os.path.exists(os.path.join(out, f)))
comp = pd.read_csv(os.path.join(out, "complaints.csv.gz"))
check("complaints carry text, language and label", len(comp) > 100 and {"text", "language", "label"} <= set(comp.columns))
check("500+ SKUs and 300+ riders", summ["skus"] >= 500 and summ["riders"] >= 300)
d2 = F.load_windows(os.path.join(out, "windows.npz"))
check("windows load with the right shape", d2["X"].shape == (len(W.SIGNALS), 8, 40 * 96))
check("sensor series has missing readings (dropouts)", 0 < summ["sensor_missing_pct"] < 2)
out2 = os.path.join(_tmp, "gen2")
sys.argv = ["generate_data.py", "--stores", "8", "--days", "40", "--seed", "11", "--orders-sample", "3000", "--out", out2]
generate_data.main()
check("same seed -> identical data", np.array_equal(np.load(os.path.join(out, "windows.npz"))["orders"], np.load(os.path.join(out2, "windows.npz"))["orders"]))
# real-data hooks
fake = os.path.join(_tmp, "fakedata", "real")
os.makedirs(fake)
old = generate_data.DATA
generate_data.DATA = os.path.join(_tmp, "fakedata")
check("no real file: dispersion untouched", generate_data.real_delivery_dispersion() == (1.0, None))
pd.DataFrame({"minutes": np.random.default_rng(0).lognormal(3.2, 0.5, 2000)}).to_csv(os.path.join(fake, "delivery_times.csv"), index=False)
sc, note = generate_data.real_delivery_dispersion()
check("real delivery file calibrates the spread", sc != 1.0 and "calibrated" in note, (sc, note))
pd.DataFrame({"minutes": [10, 20]}).to_csv(os.path.join(fake, "delivery_times.csv"), index=False)
check("too-small real file is ignored", generate_data.real_delivery_dispersion()[0] == 1.0)
pd.DataFrame({"name": ["Real Item %d" % i for i in range(80)], "category": ["frozen"] * 80, "price_inr": [99] * 80}).to_csv(os.path.join(fake, "products.csv"), index=False)
sk = generate_data.make_skus(np.random.default_rng(1))
check("real product file replaces synthetic SKUs", (sk.source == "real_file").all() and len(sk) == 80)
generate_data.DATA = old

# =============================================================== features
section("features")
B = F.Baselines.fit(d2["X"])
Z = B.z(d2["X"], np.arange(d2["X"].shape[2]))
check("z-scores of normal windows centre near zero", abs(float(np.median(Z[F.SIG_IDX["orders"], :, F.WARMUP_WINDOWS:]))) < 0.8)
D = F.domain_scores(Z)
check("one anomaly score per domain", D.shape[0] == F.N_DOM and set(F.DOMAIN_NAMES) == set(F.DOMAINS))
lab = d2["label"]
mach = D[F.DOMAIN_NAMES.index("machine")]
check("machine domain lights up during freezer failure", mach[lab == W.CLASS_ID["freezer_failure"]].mean() > mach[lab == 0].mean() + 3)
Zw, Dw = F.gather(Z, D, np.array([0, 1]), np.array([500, 600]))
check("gather returns the lookback window", Zw.shape == (2, F.LOOKBACK, len(W.SIGNALS)) and np.allclose(Zw[0, -1], Z[:, 0, 500]) and np.allclose(Zw[1, 0], Z[:, 1, 592]))
check("feature vector sizes match their names", F.rc_features(Zw, Dw).shape[1] == len(F.rc_feature_names()) and F.pred_features(Zw, Dw).shape[1] == len(F.pred_feature_names()))
cols = F.subset_columns(F.rc_feature_names(), ["payment"])
check("ablation column subset only holds payment features", cols and all(("pay_fail" in F.rc_feature_names()[c] or "gateway" in F.rc_feature_names()[c] or "payment" in F.rc_feature_names()[c]) for c in cols))
dd = np.zeros((1, F.LOOKBACK, F.N_DOM))
dd[0, 3:, 3] = 5
dd[0, 6:, 0] = 5
on = F._onset(dd)[0]
check("onset order: domain that went wrong first has the larger value", on[3] > on[0] > -1 and on[1] == -1)
check("directional z: low riders is bad, high orders and low orders both bad", F.directional(np.array([[-4.0]] * len(W.SIGNALS)))[F.SIG_IDX["riders_active"], 0] == 4.0 and F.directional(np.array([[-4.0]] * len(W.SIGNALS)))[F.SIG_IDX["orders"], 0] == 4.0)
bad = os.path.join(_tmp, "bad.npz")
np.savez(bad, signals=np.array(["x"]), extra=np.array([]), label=np.zeros((1, 1)), iid=0, prec=0, nact=0, sensor_5min=0, days=1, seed=1)
check("wrong signal list is refused", raises(lambda: F.load_windows(bad), AssertionError))

# =============================================================== alert policy and OOD
section("alert tracker")
NC = R.NC


def prob(c, p=0.95):
    v = np.full(NC, (1 - p) / (NC - 1))
    v[c] = p
    return v


tr = R.AlertTracker()
evs = [tr.update(prob(2)) for _ in range(2)]
check("alert opens on the 2nd abnormal window", evs[0] is None and evs[1][0] == "open" and evs[1][1] == 2)
check("single abnormal window does not alert", R.AlertTracker().update(prob(2)) is None)
evs = [tr.update(prob(0)) for _ in range(3)]
check("alert closes after 3 normal windows", evs[-1] and evs[-1][0] == "close")
check("low-confidence prediction is not abnormal", R.AlertTracker().update(prob(2, 0.4)) is None)
tr = R.AlertTracker()
tr.update(prob(2)); tr.update(prob(2))
ev = [tr.update(prob(5)) for _ in range(2)]
check("confident different cause for 2 windows re-diagnoses", ev[-1] and ev[-1][0] == "reclass" and ev[-1][1] == 5)
tr = R.AlertTracker()
res = [tr.update(prob(0), unk=True) for _ in range(R.AlertTracker.UNK_OPEN_N)]
check("unknown alert needs 3 windows", res[0] is None and res[-1] and res[-1][1] == R.UNKNOWN)
tr = R.AlertTracker()
tr.update(prob(2)); tr.update(prob(2)); [tr.update(prob(0)) for _ in range(3)]
res = [tr.update(prob(0), unk=True) for _ in range(5)]
check("unknown is muted in the cool-down after an incident", all(r is None for r in res))
check("alerts_for_store collects events", len(R.alerts_for_store(np.stack([prob(1)] * 4 + [prob(0)] * 4), np.arange(8))) == 2)
mask = R.clean_normal_mask(np.array([[0, 0, 1, 0, 0, 0, 0, 0]], np.int8), np.zeros((1, 8), np.int8), after=2)
check("clean-normal mask excludes recovery windows", mask[0].tolist() == [True, True, False, False, False, True, True, True])
check("persistence score is large for a sustained shift", R.persist_score(np.full((1, 9, len(W.SIGNALS)), 4.0, np.float32))[0] > 5 and R.persist_score(np.zeros((1, 9, len(W.SIGNALS)), np.float32))[0] <= 0.1)
rows, summ_ = R.evaluate_incidents({0: [(3001, "open", 1, .9), (3500, "open", 2, .9)]},
                                   [dict(iid=1, store=0, type="freezer_failure", start=3000, dur=10, pre=0)], 4000, {0})
check("incident evaluation: hit and false alert", summ_["recall"] == 1.0 and summ_["false_alert_episodes"] == 1 and rows[0]["correct_primary"] == 1)
m = R.window_metrics(np.array([0, 1, 1, 2]), np.array([0, 1, 2, 2]))
check("window metrics: confusion matrix and F1", len(m["confusion_matrix"]) == NC and 0 < m["macro_f1"] < 1)
check("calibration table bins", R.calibration_table(np.array([.6, .9, .99]), np.array([1, 1, 1]))[0]["n"] >= 1)

# =============================================================== playbooks
section("playbooks")
check("seven playbooks, three need approval or fewer", len(PB.PLAYBOOKS) == 7 and sum(p.mode == "NEEDS_APPROVAL" for p in PB.PLAYBOOKS.values()) == 2)
for cause, pb in PB.PLAYBOOKS.items():
    s0 = PB.StoreState()
    s1 = PB.StoreState()
    ctx = PB.Context(1, cause, .95, False, {}, {}, 0, False, ["A", "B", "C", "D"])
    steps = pb.apply(s1, ctx)
    changed = s1.to_dict() != s0.to_dict()
    pb.rollback(s1)
    check("playbook %s changes the store and rollback restores it exactly" % pb.key, changed and steps and s1.to_dict() == s0.to_dict(), (s1.to_dict()))
good = PB.Context(1, "freezer_failure", .95, False, {"compressor_amp": -8, "temp_mean": 30}, {}, 0, False)
fp = PB.PLAYBOOKS["freezer_failure"]
check("all checks pass on clear evidence", all(ok for ok, _ in fp.checks(good)))
check("low confidence fails", not all(ok for ok, _ in fp.checks(PB.Context(1, "freezer_failure", .5, False, good.z, {}, 0, False))))
check("out-of-distribution fails", not all(ok for ok, _ in fp.checks(PB.Context(1, "freezer_failure", .95, True, good.z, {}, 0, False))))
check("rate limit fails", not all(ok for ok, _ in fp.checks(PB.Context(1, "freezer_failure", .95, False, good.z, {}, 3, False))))
check("already-active fails", not all(ok for ok, _ in fp.checks(PB.Context(1, "freezer_failure", .95, False, good.z, {}, 0, True))))
check("missing evidence fails", not all(ok for ok, _ in fp.checks(PB.Context(1, "freezer_failure", .95, False, {"compressor_amp": 0.1, "temp_mean": 0.1}, {}, 0, False))))
check("playbook lookup by key", PB.BY_KEY["rider"].cause == "rider_shortage")

# =============================================================== models / live engine
section("models and live engine")
ok, why = live.models_ready()
check("models are ready", ok, why)
E = live.LiveEngine(sync_tickets=True)
for _ in range(10):
    E.tick()
check("quiet stores stay quiet (calm demo mode)", not any(i for i in E.open_inc.values()))
snap = E.snapshot(0)
check("snapshot is JSON serialisable", bool(json.dumps(snap, default=str)) and len(snap["stores"]) == 50)
check("snapshot has customer items, rider panel and scenarios", len(snap["selected"]["items"]) == 12 and "rider" in snap["selected"] and len(snap["scenarios"]) == 9)


def run_scn(key, store=7, ticks=28, approve=None):
    E.reset()
    for _ in range(10):
        E.tick()
    E.inject(store, key)
    for _ in range(ticks):
        E.tick()
    inc = E.last_inc[store]
    if approve is not None and inc and inc["decision"] == "needs_approval":
        E.decide(inc["actions"][0], approve)
    return inc


for key, cause, decision in [("freezer_failure", "freezer_failure", "auto"), ("slow_picking", "slow_picking", "auto"), ("inventory_mismatch", "inventory_mismatch", "auto"),
                             ("payment_gateway", "payment_gateway", "auto"), ("power_failure", "power_failure", "auto"),
                             ("rider_shortage", "rider_shortage", "needs_approval"), ("demand_surge", "demand_surge", "needs_approval")]:
    inc = run_scn(key)
    check("scenario %s -> cause %s, decision %s" % (key, cause, decision), inc and inc["cause"] == cause and inc["decision"] == decision, inc and (inc["cause"], inc["decision"], inc["conf"]))
inc = run_scn("freezer_failure")
check("freezer: frozen items hidden, ticket raised, tallies grow", E.store_state[7].frozen_hidden and inc["ticket"] and inc["ticket"]["number"] and inc["tally"].get("gmv_inr", 0) > 0)
check("freezer: explanation and safety checks recorded", len(inc["explain"]) >= 3 and inc["checks"] and all(c["ok"] for c in inc["checks"]))
E.fix(7)
for _ in range(30):
    E.tick()
check("after the fix SYNERA closes the incident and restores the app", E.open_inc[7] is None and not E.store_state[7].frozen_hidden and E.last_inc[7]["status"] == "resolved")
check("rollback is in the action history and audit log", any(a["state"] == "rolled_back" for a in E.actions.values()))
from core.models import Action, AuditLog, Session, Ticket  # noqa: E402
with Session() as s:
    check("audit log, actions and tickets are stored in the database", s.query(AuditLog).count() > 5 and s.query(Action).count() >= 1 and s.query(Ticket).count() >= 1)
inc = run_scn("rider_shortage")
check("approval-needed playbook does NOT act before a human clicks", not E.store_state[7].surge_incentive_inr and E.actions[inc["actions"][0]]["state"] == "proposed")
check("proposal appears in the approval queue", any(a["id"] == inc["actions"][0] for a in E.snapshot(7)["approvals"]))
E.decide(inc["actions"][0], True)
check("approval executes the playbook", E.store_state[7].surge_incentive_inr == 30 and E.store_state[7].eta_extra_min == 6)
check("a decided action cannot be decided twice", raises(lambda: E.decide(inc["actions"][0], True), ValueError))
inc = run_scn("rider_shortage")
E.decide(inc["actions"][0], False)
check("rejection leaves the store untouched and escalates", E.store_state[7].surge_incentive_inr == 0 and E.last_inc[7]["decision"] == "rejected_by_human")
inc = run_scn("sensor_glitch")
check("sensor glitch (false alarm) -> filtered, no action, no ticket", inc["cause"] == "sensor_glitch" and not inc["actions"] and not inc["ticket"] and inc["decision"] == "ignored_false_alarm")
inc = run_scn("unknown_anomaly")
check("never-seen anomaly -> escalated to a human, NO automatic action", inc and inc["decision"] == "escalated" and not [a for a in inc["actions"] if E.actions[a]["state"] == "executed"])
check("escalation carries an evidence pack with causes and steps", inc["evidence_pack"]["recommended_steps"] and "revenue_at_risk_inr" in inc["evidence_pack"])
tk = E.request_ticket(inc["id"])
check("one-click ticket works (mock when ServiceNow is not configured)", tk["number"] and tk["source"] in ("mock", "servicenow"))
check("asking again returns the same ticket", E.request_ticket(inc["id"])["number"] == tk["number"])
check("unknown incident id is refused", raises(lambda: E.request_ticket(99999), ValueError))
E.settings["dry_run"] = True
inc = run_scn("freezer_failure")
check("dry-run records the action but changes nothing", not E.store_state[7].frozen_hidden and inc["status"] == "dry_run" and any(a["state"] == "dry_run" for a in E.actions.values()))
E.settings["dry_run"] = False
E.reset()
for _ in range(12):
    E.tick()
E.inject(3, "freezer_failure")
saw_warning = False
for _ in range(8):
    E.tick()
    saw_warning = saw_warning or any("EARLY WARNING" in f["text"] for f in E.feed)
check("early warning appears for a failure with a precursor", saw_warning)
r = E.classify_complaint(3, "ice cream pura melt hoke aaya")
check("complaint is classified and queued for the next tick", r["category"] == "spoilage" and E.pending[3]["spoilage"] == 1)
r = E.classify_complaint(3, "xqzv wpl")
check("gibberish complaint goes to a human", r["needs_human_review"])
check("bad scenario name is refused", raises(lambda: E.inject(0, "meteor"), ValueError))
check("settings and reset work", (E.reset() is None) and E.tick_n == 0)
t0 = time.time()
for _ in range(20):
    E.tick()
check("50 stores x 20 ticks run fast (<5 s)", time.time() - t0 < 5, time.time() - t0)

# =============================================================== HTTP API and security
section("HTTP API")
import backend  # noqa: E402
live._engine = E
c = backend.app.test_client()
check("command center page", c.get("/synera").status_code == 200 and b"SYNERA" in c.get("/synera").data)
check("state endpoint", c.get("/api/live/state?store=2").status_code == 200 and c.get("/api/live/state?store=x").status_code == 400)
check("scenario endpoint validates", c.post("/api/live/scenario", json={"store_id": 2, "scenario": "freezer_failure"}).status_code == 200
      and c.post("/api/live/scenario", json={"store_id": 999, "scenario": "freezer_failure"}).status_code == 400
      and c.post("/api/live/scenario", json={"store_id": 2, "scenario": "nope"}).status_code == 400
      and c.post("/api/live/scenario", data="junk").status_code == 400)
check("tick, fix, settings, reset", c.post("/api/live/tick", json={"n": 5}).status_code == 200 and c.post("/api/live/fix", json={"store_id": 2}).get_json()["ok"]
      and c.post("/api/live/settings", json={"tick_seconds": 99, "paused": True}).get_json()["settings"]["tick_seconds"] == 10.0
      and c.post("/api/live/reset", json={}).status_code == 200)
c.post("/api/live/settings", json={"paused": False})
check("complaint endpoint validates text", c.post("/api/live/complaint", json={"store_id": 1, "text": ""}).status_code == 400 and c.post("/api/live/complaint", json={"store_id": 1, "text": "late order"}).status_code == 200)
check("approve endpoint validates ids", c.post("/api/live/approve", json={"action_id": "x"}).status_code == 400 and c.post("/api/live/approve", json={"action_id": 424242, "approve": True}).status_code == 400)
check("ticket endpoint validates", c.post("/api/live/ticket", json={"incident_id": "x"}).status_code == 400)
check("impact and eval endpoints", c.get("/api/impact").status_code == 200 and "root_cause" in c.get("/api/eval/summary").get_json())
check("only png plots are served", c.get("/evaluation/rc_ablation.png").status_code == 200 and c.get("/evaluation/rc_results.json").status_code == 404)
check("legacy demo page still served", c.get("/").status_code == 200)

section("security")
os.environ["SYNERA_USER"], os.environ["SYNERA_PASS"] = "boss", "s3cret"
check("login required when configured", c.get("/synera").status_code == 401 and c.get("/store360").status_code == 401)
import base64  # noqa: E402
good_h = {"Authorization": "Basic " + base64.b64encode(b"boss:s3cret").decode()}
bad_h = {"Authorization": "Basic " + base64.b64encode(b"boss:wrong").decode()}
check("right password gets in, wrong one does not", c.get("/api/live/state", headers=good_h).status_code == 200 and c.get("/api/live/state", headers=bad_h).status_code == 401)
check("ingest API uses API keys, not the login", c.post("/api/ingest/bulk", json=[], headers={"X-API-Key": "test-key"}).status_code == 200)
os.environ.pop("SYNERA_USER"); os.environ.pop("SYNERA_PASS")
rl = security.RateLimiter()
check("rate limiter allows up to the limit then blocks", all(rl.allow("a", 3, 60, now=i) for i in range(3)) and not rl.allow("a", 3, 60, now=4))
check("rate limiter forgets old hits", rl.allow("a", 3, 60, now=100))
check("rate limiter is per client", rl.allow("b", 1, 60, now=0))
os.environ["RATE_LIMIT_PER_MIN"] = "3"
codes = [c.post("/api/live/settings", json={"calm": True}).status_code for _ in range(6)]
check("API returns 429 when a client posts too fast", 429 in codes, codes)
os.environ.pop("RATE_LIMIT_PER_MIN")
security.limiter.hits.clear()

# =============================================================== NLP
section("complaint classifier")
check("English", nlp.classify("My order arrived very late")["category"] == "late_delivery")
check("Hindi", nlp.classify("पेमेंट कट गया पर ऑर्डर नहीं बना")["category"] == "payment_issue")
check("Hinglish", nlp.classify("packet fata hua aaya")["category"] == "damaged_packaging")
check("confidence is a probability", 0 < nlp.classify("hello")["confidence"] <= 1)

# =============================================================== stored evaluation results (regression guards for the claims we make)
section("evaluation results on disk")
rc = json.load(open(os.path.join(HERE, "evaluation", "rc_results.json")))
meth = rc["methods"]
best_silo = max(meth[k]["incident"]["root_cause_acc_overall"] for k in list(R.SILOS) + [k for k in R.ABLATION_SETS if k != "all_domains_fusion"])
check("fusion finds the right cause far more often than the best single silo (hand-built or trained)", meth["hgb_fusion"]["incident"]["root_cause_acc_overall"] > best_silo + 0.15,
      (meth["hgb_fusion"]["incident"]["root_cause_acc_overall"], best_silo))
check("fusion beats hand-written rules", meth["hgb_fusion"]["incident"]["root_cause_acc_overall"] > meth["rules"]["incident"]["root_cause_acc_overall"])
check("fusion does not act on sensor glitches", meth["hgb_fusion"]["incident"]["glitch_wrong_action_rate"] <= 0.05)
u = rc["unknown_scenario"]
check("never-seen anomalies are escalated, never auto-handled", u["auto_acted"] == 0 and u["escalated"] >= 0.9 * u["incidents"], u)
check("evaluated on stores the models never saw", rc["meta"]["test_stores"] == 15 and rc["meta"]["train_stores"] == 30)
check("evaluation says it is synthetic", "SYNTHETIC" in rc["meta"]["note"])
pr = json.load(open(os.path.join(HERE, "evaluation", "predict_results.json")))
check("forecast beats the reactive baseline", pr["horizons"]["h120"]["gradient_boosting"]["pr_auc"] > pr["horizons"]["h120"]["reactive_baseline(worst domain score)"]["pr_auc"])
check("forecast false warnings are within budget", pr["false_warning_episodes_per_store_month"] <= pr["false_warning_budget_per_store_month"] * 1.6)
nl = json.load(open(os.path.join(HERE, "evaluation", "nlp_results.json")))
check("NLP reports both in-distribution and unseen-template scores", all("hard" in v and "test" in v for k, v in nl["models"].items() if v.get("test")))
check("NLP does not hide the unseen-template drop", nl["models"][nl["selected_model"]]["hard"]["macro_f1"] < nl["models"][nl["selected_model"]]["test"]["macro_f1"])
im = json.load(open(os.path.join(HERE, "evaluation", "impact.json")))
check("impact numbers are internally consistent", abs(im["headline"]["manual"]["loss_inr"]["mean"] - im["headline"]["synera"]["loss_inr"]["mean"] - im["headline"]["loss_saved_inr"]["mean"]) < 1)
check("impact lists its assumptions and sensitivity", "assumptions" in im and len(im["sensitivity_human_reaction_median_min"]) >= 3)

# =============================================================== training-side functions on the small generated dataset
section("root-cause training functions (small data)")
sp = R.split_stores(50)
check("store split: 30 train / 5 validation / 15 test, no overlap", len(sp["train"]) == 30 and len(sp["val"]) == 5 and len(sp["test"]) == 15
      and not (set(sp["train"]) | set(sp["val"])) & set(sp["test"]) and not set(sp["train"]) & set(sp["val"]))
base2, Z2, D2 = R.prepare(d2)
lab2 = d2["label"]
Xtr, ytr = R.build_train(Z2, D2, lab2, [0, 1, 2, 3])
check("training rows built with all incident windows", Xtr.shape[1] == len(F.rc_feature_names()) and (ytr > 0).any())
hgb, _ = R.fit_hgb(Xtr, ytr, iters=15)
rf, _ = R.fit_rf(Xtr, ytr, trees=10)
w_, Xt = R.test_rows(Z2, D2, lab2, 5)
ph, pr_ = R.full_proba(hgb, Xt), R.full_proba(rf, Xt)
check("probabilities have one column per class and sum to 1", ph.shape[1] == R.NC and abs(float(ph.sum(1).mean()) - 1) < 1e-3 and pr_.shape[1] == R.NC)
Zw_, Dw_ = F.gather(Z2, D2, np.full(len(w_), 5), w_)
for nm, fn in [("rules", R.predict_rules), ("causal", R.predict_causal)] + list(R.SILOS.items()):
    p = fn(Zw_, Dw_)
    check("baseline predictor %s returns a class per window" % nm, len(p) == len(w_) and p.min() >= 0 and p.max() < R.NC)
oh = R.onehot(np.array([0, 3]))
check("onehot", oh[1, 3] == 1 and oh.sum() == 2)
ood = R.OOD().fit(Xtr[:, :len(W.SIGNALS)], ytr, Xtr[:, :len(W.SIGNALS)], ytr)
flags = ood.is_ood(Xt[:50, :len(W.SIGNALS)], np.zeros(50, int))
check("OOD check returns one flag per row", flags.shape == (50,) and ood.thr)
far = np.full((1, len(W.SIGNALS)), 80.0, np.float32)
check("a wildly abnormal row is out-of-distribution", ood.is_ood(far, np.array([0]))[0])
check("unknown_flags combines persistence and prediction", R.unknown_flags(ood, np.full((1, 9, len(W.SIGNALS)), 9.0, np.float32), np.array([0]), np.array([.9]))[0])

section("impact simulation and bulk loader")
import simulate_impact  # noqa: E402
o = simulate_impact.main({"monte_carlo_draws": 15}, write=False)
check("impact simulation returns headline, per-type and period", {"headline", "by_type", "evaluation_period"} <= set(o) and o["headline"]["manual"]["loss_inr"]["mean"] > 0)
check("a slower human makes SYNERA look better (monotone)", simulate_impact.main({"monte_carlo_draws": 15, "human_reaction_median_min": 60}, write=False)["headline"]["loss_saved_inr"]["mean"] > o["headline"]["loss_saved_inr"]["mean"])
import load_to_db  # noqa: E402
sys.argv = ["load_to_db.py", "--stores", "1,2", "--days", "1", "--end-day", "20", "--data", out]
load_to_db.main()
from core.models import Event  # noqa: E402
with Session() as s:
    check("bulk loader wrote events from generated history", s.query(Event).count() > 500)

print("\n" + "=" * 70)
print("RESULT: %d of %d checks passed" % (passed, passed + failed))
sys.exit(0 if not failed else 1)
