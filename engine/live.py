"""
engine/live.py  -  the LIVE SYNERA engine behind the command center.
One tick = one 15-minute window for ALL stores (the demo clock is held inside the lunch / evening rush, because that is when
problems hurt most and when scenarios are most visible). Each tick:
  simulate signals -> z-scores -> root-cause model + unknown-pattern check -> forecast risk -> alert policy ->
  decision (act / ask for approval / escalate / ignore false alarm) -> playbook (safety checks, apply, rollback) -> audit log.
Incidents are created by the SAME simulator as the training data, using scenarios the demo buttons inject.
"""
import collections
import os
import threading
import time
from datetime import datetime, timedelta

import joblib
import numpy as np
import sklearn

import servicenow_client
from core.models import Action, AuditLog, Session, Ticket, ensure_db
from core.seed import seed_generated_stores
from core.window_events import window_events
from engine import features as F
from engine import playbooks as PB
from engine import rootcause as R
from sim import world as W

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS = os.path.join(HERE, "models")
HIST = 60
SCENARIOS = {"freezer_failure": "Freezer failure", "rider_shortage": "Rider shortage", "slow_picking": "Slow picking",
             "inventory_mismatch": "Inventory mismatch", "payment_gateway": "Payment gateway slow", "power_failure": "Power / UPS failure",
             "demand_surge": "Demand surge", "sensor_glitch": "False alarm (sensor glitch)", "unknown_anomaly": "Unexpected anomaly (never trained)"}
GLITCH_TICKS = 2


class ModelsMissing(RuntimeError):
    pass


def models_ready():
    """(ok, reason). Models are re-trained automatically by backend.py when this is False."""
    try:
        for f in ("rc.joblib", "predict.joblib", "nlp.joblib"):
            if not os.path.exists(os.path.join(MODELS, f)):
                return False, "missing models/%s" % f
        b = joblib.load(os.path.join(MODELS, "rc.joblib"))
        if b.get("sklearn") != sklearn.__version__:
            return False, "models were trained with scikit-learn %s, you have %s" % (b.get("sklearn"), sklearn.__version__)
        return True, ""
    except Exception as exc:
        return False, "cannot load models: %s" % exc


class LiveEngine:
    def __init__(self, seed=5, tick_seconds=2.0, sync_tickets=False, load_db=True):
        ok, why = models_ready()
        if not ok:
            raise ModelsMissing(why)
        rc = joblib.load(os.path.join(MODELS, "rc.joblib"))
        pr = joblib.load(os.path.join(MODELS, "predict.joblib"))
        self.clf, self.ood = rc["clf"], rc["ood"]
        self.base = F.Baselines(rc["baselines"]["median"], rc["baselines"]["scale"])
        self.h30, self.h120, self.thr = pr["h30"], pr["h120"], pr["thresholds"]
        self.P = W.Profiles(rc["n_stores"], rc["seed"])
        self.S = self.P.n
        self.seed, self.sync_tickets = seed, sync_tickets
        self.settings = dict(dry_run=False, paused=False, tick_seconds=tick_seconds, calm=True)
        self.lock = threading.RLock()
        self._thread = None
        self._stop = threading.Event()
        self.skus = self._load_skus()
        if load_db:
            ensure_db()
            seed_generated_stores(os.path.join(HERE, "data", "stores.csv"))
        self.reset()

    # ------------------------------------------------------------------ setup
    def _load_skus(self):
        names = [("Vanilla Ice Cream", "frozen", 120), ("Kulfi", "frozen", 60), ("Frozen Momos", "frozen", 140), ("Frozen Sweet Corn", "frozen", 85),
                 ("Amul Milk 500 ml", "dairy", 29), ("Fresh Paneer 200 g", "dairy", 95), ("Bread", "bakery", 40), ("Potato Chips", "snacks", 20),
                 ("Cola 750 ml", "beverages", 40), ("Banana 6 pc", "fruits_veg", 45), ("Atta 1 kg", "staples", 55), ("Eggs 6 pc", "dairy", 60)]
        return [dict(name=n, category=c, price=p) for n, c, p in names]

    def reset(self):
        with self.lock:
            self.rng = np.random.default_rng(self.seed)
            self.state = W.init_state(self.P, self.rng)
            self.tick_n = 0
            L = F.LOOKBACK
            self.histZ = np.zeros((self.S, L, len(W.SIGNALS)), np.float32)
            self.histD = np.zeros((self.S, L, F.N_DOM), np.float32)
            self.trackers = [R.AlertTracker() for _ in range(self.S)]
            self.scenarios = {s: [] for s in range(self.S)}
            self.store_state = {s: PB.StoreState() for s in range(self.S)}
            self.incidents, self.actions = {}, {}
            self.open_inc = {s: None for s in range(self.S)}
            self.last_inc = {s: None for s in range(self.S)}
            self.feed = collections.deque(maxlen=300)
            self.timeline = {s: collections.deque(maxlen=HIST) for s in range(self.S)}
            self.pending = {s: collections.Counter() for s in range(self.S)}
            self.exec_ticks = {s: collections.deque(maxlen=20) for s in range(self.S)}
            self.last_warn = {s: -999 for s in range(self.S)}
            self.warn_active = {s: False for s in range(self.S)}
            self.last_obs = {}
            self.stats = dict(suppressed_background_alerts=0, filtered_false_alarms=0, auto_actions=0, escalations=0, approvals=0, rejections=0)
            self._seq = 0
            self.watch = 0
            for _ in range(F.LOOKBACK + 2):                       # warm-up so every store has history
                self._tick(silent=True)
            self.tick_n = 0

    # ------------------------------------------------------------------ helpers
    def _id(self):
        self._seq += 1
        return self._seq

    def clock(self, n=None):
        n = self.tick_n if n is None else n
        h = 11 + (n // 4) % 4
        return "%02d:%02d" % (h, (n % 4) * 15)

    def _log(self, store, level, text, inc=None):
        self.feed.appendleft(dict(id=self._id(), tick=self.tick_n, clock=self.clock(), store=int(store) + 1, store_name=self.P.name[store],
                                  level=level, text=text, incident=inc))

    def _audit(self, store, actor, what, why=""):
        try:
            with Session() as s:
                s.add(AuditLog(store_id=int(store) + 1 if store is not None else None, actor=actor, what=what[:200], why=why[:1000]))
                s.commit()
        except Exception as exc:
            print("[live] audit log write failed:", exc)

    # ------------------------------------------------------------------ scenarios (what the demo buttons do)
    def inject(self, store, key):
        with self.lock:
            if key not in SCENARIOS:
                raise ValueError("unknown scenario %r" % key)
            lo, hi = W.PRECURSOR.get(key, (0, 0))
            pre = int(self.rng.integers(lo, hi + 1)) if hi else 0
            pre = min(pre, 3)                                       # live demo: short warm-up so the audience does not wait
            dur = GLITCH_TICKS if key == "sensor_glitch" else None
            self.scenarios[store].append(dict(type=key, t0=self.tick_n, pre=pre, sev=float(self.rng.uniform(.8, 1.2)), flavour=0, dur=dur, fixed_at=None))
            self._log(store, "info", "DEMO: injected '%s' (root cause is hidden from SYNERA)" % SCENARIOS[key])
            self._audit(store, "user:demo", "inject scenario %s" % key)

    def fix(self, store):
        """The real-world fix happened (technician arrived, riders came back ...). The cause stops; SYNERA must notice and roll back."""
        with self.lock:
            n = 0
            for sc in self.scenarios[store]:
                if sc["fixed_at"] is None:
                    sc["fixed_at"] = self.tick_n
                    n += 1
            self._log(store, "info", "DEMO: root cause fixed in the real world (%d scenario(s) ended)" % n)
            self._audit(store, "user:demo", "root cause fixed")
            return n

    def _mods(self, n):
        mods = W.neutral((self.S,))
        for s, scs in self.scenarios.items():
            keep = []
            for sc in scs:
                k = n - sc["t0"] - sc["pre"]
                dur = (sc["fixed_at"] - sc["t0"] - sc["pre"]) if sc["fixed_at"] is not None else (sc["dur"] if sc["dur"] is not None else 10 ** 6)
                if k >= dur + 40:
                    continue
                keep.append(sc)
                W.combine(mods, W.effect(sc["type"], np.array([k]), dur, sc["pre"], sc["sev"], sc["flavour"]), (np.array([s]),))
            self.scenarios[s] = keep
        return mods

    # ------------------------------------------------------------------ the tick
    def tick(self):
        with self.lock:
            self._tick()

    def _tick(self, silent=False):
        n = self.tick_n
        hour = 11 + (n // 4) % 4
        mods = self._mods(n)
        obs, extra, _ = W.step(self.state, self.rng, hour, 1, mods, self.P)
        for s in range(self.S):
            for cat, c in self.pending[s].items():
                obs["c_" + cat][s] += c
                obs["complaints_total"][s] += c
            self.pending[s].clear()
        X = np.stack([obs[k] for k in W.SIGNALS], axis=0).astype(np.float32)
        Zc = self.base.z_single(X, hour)
        Dc = F.domain_scores(Zc)
        self.histZ = np.concatenate([self.histZ[:, 1:], Zc.T[:, None, :]], axis=1)
        self.histD = np.concatenate([self.histD[:, 1:], Dc.T[:, None, :]], axis=1)
        proba = R.full_proba(self.clf, F.rc_features(self.histZ, self.histD))
        pf = F.pred_features(self.histZ, self.histD)
        p120, p30 = self.h120.predict_proba(pf)[:, 1], self.h30.predict_proba(pf)[:, 1]
        pred, conf = proba.argmax(1), proba.max(1)
        unk = R.unknown_flags(self.ood, self.histZ, pred, conf)
        self.last_obs = dict(obs=obs, extra=extra)
        for s in range(self.S):
            inc = self.open_inc[s]
            if inc is not None:                                    # running tally of the damage while an incident is open
                for k in ("ex_late_orders", "ex_cancel_orders", "ex_lost_orders", "ex_complaints", "ex_spoil_inr", "gmv_inr"):
                    inc["tally"][k] = inc["tally"].get(k, 0.0) + float(extra[k][s])
            ev = self.trackers[s].update(proba[s], bool(unk[s]))
            self.timeline[s].append(dict(t=n, clock=self.clock(n), D=[round(float(v), 2) for v in Dc[:, s]], pred=R.ALLC[int(pred[s])],
                                         conf=round(float(conf[s]), 3), risk=int(round(100 * float(p120[s]))), warn=bool(p120[s] >= self.thr["h120"]),
                                         probs=[round(float(v), 3) for v in proba[s]]))
            warn = bool(p120[s] >= self.thr["h120"])
            if not silent and warn and not self.warn_active[s] and self.open_inc[s] is None and self.trackers[s].cool == 0:
                horizon = "30 minutes" if p30[s] >= self.thr["h30"] else "2 hours"
                if self.scenarios[s] or not self.settings["calm"]:
                    self.last_warn[s] = n
                    self._log(s, "warn", "EARLY WARNING: incident likely within %s (risk %d%%); no customer complaint yet" % (horizon, int(100 * p120[s])))
            self.warn_active[s] = warn
            if ev and not silent:
                self._handle(s, ev, n, Zc[:, s], proba[s])
        if not silent:
            self._write_events(obs)
        self.tick_n += 1

    # ------------------------------------------------------------------ alert -> decision -> action
    def _handle(self, s, ev, n, z_now, probs):
        kind, cid, conf = ev
        name = R.ALLC[cid]
        if kind == "open":
            if self.settings["calm"] and not self.scenarios[s] and self.open_inc[s] is None:
                self.stats["suppressed_background_alerts"] += 1          # demo calm-mode: background false alert hidden (but counted)
                self.trackers[s].reset()
                return
            self._open(s, name, cid, conf, n, probs)
        elif kind == "reclass" and self.open_inc[s] is not None:
            inc = self.open_inc[s]
            self._log(s, "warn", "Re-diagnosed: %s -> %s (%.0f%%)" % (inc["cause"], name, 100 * conf), inc["id"])
            self._audit(s, "synera-ai", "re-diagnose %s -> %s" % (inc["cause"], name))
            self._rollback_actions(inc, "re-diagnosed")
            self._close(s, inc, n, "re-diagnosed", reopen=False)
            self._open(s, name, cid, conf, n, probs)
        elif kind == "close" and self.open_inc[s] is not None:
            inc = self.open_inc[s]
            self._rollback_actions(inc, "signals back to normal")
            self._close(s, inc, n, "resolved")

    def _top_signals(self, s, k=6):
        z = self.histZ[s, -2:].mean(axis=0)
        d = F.directional(z[:, None])[:, 0]
        order = np.argsort(-np.abs(d))[:k]
        return [dict(signal=W.SIGNALS[i], z=round(float(z[i]), 1)) for i in order if abs(d[i]) > 1.5]

    def _onsets(self, s):
        on = F._onset(self.histD[s:s + 1])[0]
        rows = [(F.DOMAIN_NAMES[i], int(v)) for i, v in enumerate(on) if v >= 0]
        return [dict(domain=d, windows_ago=v) for d, v in sorted(rows, key=lambda r: -r[1])]

    def _open(self, s, name, cid, conf, n, probs):
        iid = self._id()
        zavg = self.histZ[s, -2:].mean(axis=0)
        zd = {W.SIGNALS[i]: float(zavg[i]) for i in range(len(W.SIGNALS))}
        dom = {F.DOMAIN_NAMES[i]: float(self.histD[s, -1, i]) for i in range(F.N_DOM)}
        is_ood = cid != R.UNKNOWN and bool(self.ood.is_ood(self.histZ[s, -1][None, :], np.array([cid]))[0])
        top3 = [dict(cause=W.CLASSES[i], p=round(float(probs[i]), 3)) for i in np.argsort(-probs)[:3] if i > 0]
        early = (n - self.last_warn[s]) <= 16 and self.last_warn[s] >= 0 and float(zd["complaints_total"]) < 3.0
        inc = dict(id=iid, store=s, store_id=s + 1, store_name=self.P.name[s], city=self.P.city[s], cause=name, conf=round(float(conf), 3), ood=is_ood,
                   opened_tick=n, opened_clock=self.clock(n), closed_tick=None, status="open", decision="", reason="", playbook=None, actions=[],
                   ticket=None, top3=top3, signals=self._top_signals(s), onsets=self._onsets(s), predicted_early=bool(early),
                   complaints_z=round(float(zd["complaints_total"]), 1), tally={}, checks=[], recommend=[], steps_done=[], explain=[])
        z_txt = ", ".join("%s %+.1f" % (x["signal"], x["z"]) for x in inc["signals"][:4]) or "no single signal stands out"
        inc["explain"].append("Matched pattern: %s with %.0f%% confidence." % (name.replace("_", " "), 100 * conf) if cid != R.UNKNOWN
                              else "No known cause fits, but the store has stayed far from its normal behaviour for 3 windows.")
        inc["explain"].append("Biggest deviations from this store's own normal (z-score): %s." % z_txt)
        if inc["onsets"]:
            inc["explain"].append("Order of onset: " + " -> ".join("%s (%d windows ago)" % (o["domain"], o["windows_ago"]) for o in inc["onsets"][:4]) + ".")
        if early:
            inc["explain"].append("SYNERA warned about this before the first customer complaint.")
        self.incidents[iid] = inc
        self.open_inc[s] = inc
        self.last_inc[s] = inc
        if name == "sensor_glitch":
            inc.update(status="filtered", decision="ignored_false_alarm", reason="Only the sensor reading jumped; compressor current and complaints are normal")
            inc["explain"].append("Treated as a sensor fault, NOT a freezer failure: the compressor current did not change, so no action was taken.")
            self.stats["filtered_false_alarms"] += 1
            self._log(s, "ok", "False alarm filtered: temperature spike looks like a sensor glitch (compressor normal). No action taken.", iid)
            self._audit(s, "synera-ai", "filtered false alarm (sensor glitch)", inc["reason"])
            return
        pb = PB.PLAYBOOKS.get(name)
        if cid == R.UNKNOWN or pb is None or conf < R.CONF_AUTO or is_ood:
            why = ("unfamiliar pattern" if cid == R.UNKNOWN else "out-of-distribution pattern" if is_ood else "confidence %.0f%% is below %.0f%%" % (100 * conf, 100 * R.CONF_AUTO))
            self._escalate(inc, why)
            return
        ctx = PB.Context(store_id=s + 1, cls=name, conf=float(conf), ood=is_ood, z=zd, dom=dom,
                         recent_actions=sum(1 for t in self.exec_ticks[s] if n - t <= 4), already_active=False,
                         sku_pool=[x["name"] for x in self.skus if x["category"] != "frozen"])
        checks = pb.checks(ctx)
        inc["checks"] = [dict(ok=bool(ok), text=txt) for ok, txt in checks]
        inc["playbook"], inc["recommend"] = pb.key, pb.recommend
        if not all(ok for ok, _ in checks):
            self._escalate(inc, "safety check failed: " + "; ".join(t for ok, t in checks if not ok))
            return
        if pb.mode == "AUTO":
            inc["decision"] = "auto"
            self._execute(inc, pb, ctx, actor="synera-ai")
        else:
            inc["decision"] = "needs_approval"
            aid = self._id()
            act = dict(id=aid, incident=iid, store=s, store_id=s + 1, store_name=self.P.name[s], playbook=pb.key, title=pb.title, mode=pb.mode, state="proposed",
                       confidence=round(float(conf), 3), steps=pb.steps, created_tick=n, result=[], ctx=ctx)
            self.actions[aid] = act
            inc["actions"].append(aid)
            inc["status"] = "awaiting_approval"
            self._persist_action(act)
            self._log(s, "approval", "%s detected (%.0f%%). Proposed: %s. Waiting for human approval." % (pb.title, 100 * conf, "; ".join(pb.steps[:2])), iid)
            self._audit(s, "synera-ai", "proposed playbook %s (needs approval)" % pb.key, "confidence %.2f" % conf)

    def _execute(self, inc, pb, ctx, actor, act=None):
        s = inc["store"]
        dry = self.settings["dry_run"]
        done = pb.apply(PB.StoreState(), ctx) if dry else pb.apply(self.store_state[s], ctx)
        if act is None:
            aid = self._id()
            act = dict(id=aid, incident=inc["id"], store=s, store_id=s + 1, store_name=self.P.name[s], playbook=pb.key, title=pb.title, mode=pb.mode,
                       state="proposed", confidence=inc["conf"], steps=pb.steps, created_tick=self.tick_n, result=[], ctx=ctx)
            self.actions[aid] = act
            inc["actions"].append(aid)
        act["state"] = "dry_run" if dry else "executed"
        act["result"], act["executed_tick"] = done, self.tick_n
        inc["steps_done"] = done
        inc["status"] = "dry_run" if dry else "mitigating"
        self.exec_ticks[s].append(self.tick_n)
        self.stats["auto_actions"] += 0 if dry else 1
        self._persist_action(act)
        self._log(s, "act", ("[DRY RUN] would run: " if dry else "ACTION: ") + "%s. %s" % (pb.title, "; ".join(done)), inc["id"])
        self._audit(s, actor, "%s playbook %s" % ("dry-run" if dry else "executed", pb.key), "; ".join(done))
        if pb.ticket:
            self._ticket(inc, "SYNERA: %s at %s" % (pb.title, self.P.name[s]), "Auto-raised by SYNERA. Confidence %.0f%%. Evidence: %s" % (100 * inc["conf"], "; ".join(inc["explain"][:3])))

    def _escalate(self, inc, why):
        s = inc["store"]
        inc.update(decision="escalated", status="needs_human", reason=why)
        pb = PB.PLAYBOOKS.get(inc["cause"])
        inc["recommend"] = (pb.recommend if pb else PB.UNKNOWN_RECOMMEND)
        self.stats["escalations"] += 1
        inc["evidence_pack"] = self.evidence_pack(inc)
        self._log(s, "escalate", "ESCALATED to a human (%s). No automatic action. Evidence pack ready." % why, inc["id"])
        self._audit(s, "synera-ai", "escalated to human", why)

    def _rollback_actions(self, inc, reason):
        for aid in inc["actions"]:
            act = self.actions[aid]
            if act["state"] == "executed":
                PB.BY_KEY[act["playbook"]].rollback(self.store_state[inc["store"]])
                act["state"] = "rolled_back"
                self._persist_action(act)
                self._log(inc["store"], "ok", "ROLLBACK: %s undone (%s)" % (act["title"], reason), inc["id"])
                self._audit(inc["store"], "synera-ai", "rolled back %s" % act["playbook"], reason)
            elif act["state"] == "proposed":
                act["state"] = "expired"
                self._persist_action(act)

    def _close(self, s, inc, n, status, reopen=False):
        inc["closed_tick"], inc["status"] = n, status
        self.open_inc[s] = None
        if status == "resolved":
            self._log(s, "ok", "Incident closed: %s back to normal after %d windows (%d min)." % (inc["cause"].replace("_", " "), n - inc["opened_tick"], 15 * (n - inc["opened_tick"])), inc["id"])
            self._audit(s, "synera-ai", "incident resolved", inc["cause"])
            if inc.get("ticket") and inc["ticket"].get("sys_id"):
                self._bg(lambda: servicenow_client.resolve_incident(inc["ticket"]["sys_id"], "Resolved: signals back to normal (SYNERA)"))

    # ------------------------------------------------------------------ humans in the loop
    def decide(self, action_id, approve, user="user:manager"):
        with self.lock:
            act = self.actions.get(action_id)
            if act is None or act["state"] != "proposed":
                raise ValueError("action is not waiting for approval")
            inc = self.incidents[act["incident"]]
            if approve:
                self.stats["approvals"] += 1
                if self.open_inc[inc["store"]] is not inc:
                    act["state"] = "expired"
                    raise ValueError("the incident already ended")
                self._audit(act["store"], user, "approved playbook %s" % act["playbook"])
                self._execute(inc, PB.BY_KEY[act["playbook"]], act["ctx"], actor=user, act=act)
            else:
                self.stats["rejections"] += 1
                act["state"] = "rejected"
                inc["status"], inc["decision"] = "needs_human", "rejected_by_human"
                self._persist_action(act)
                self._log(act["store"], "info", "Human REJECTED %s. Escalated for manual handling." % act["title"], inc["id"])
                self._audit(act["store"], user, "rejected playbook %s" % act["playbook"])
            return act["state"]

    def request_ticket(self, incident_id):
        with self.lock:
            inc = self.incidents.get(incident_id)
            if inc is None:
                raise ValueError("unknown incident")
            if inc.get("ticket"):
                return inc["ticket"]
            pack = inc.get("evidence_pack") or self.evidence_pack(inc)
            self._ticket(inc, "SYNERA escalation: %s at %s" % (inc["cause"].replace("_", " "), inc["store_name"]),
                         "Raised from the SYNERA command center.\n" + "\n".join(inc["explain"]) + "\nSuggested: " + "; ".join(inc["recommend"]) +
                         "\nRevenue at risk (estimate): Rs %d" % pack["revenue_at_risk_inr"], force_sync=True)
            return inc["ticket"]

    def _bg(self, fn):
        if self.sync_tickets:
            fn()
        else:
            threading.Thread(target=fn, daemon=True).start()

    def _ticket(self, inc, short, desc, force_sync=False):
        inc["ticket"] = dict(number="...", source="pending", sys_id=None)

        def work():
            try:
                t = servicenow_client.create_incident(short, desc, urgency="1" if inc["decision"] != "escalated" else "2", impact="2")
            except Exception as exc:                          # the demo must never crash because of a ticket
                t = dict(number="MOCK-ERR", sys_id=None, source="mock", note=str(exc))
            inc["ticket"] = t
            self._log(inc["store"], "info", "Ticket %s created (%s)" % (t["number"], t["source"]), inc["id"])
            try:
                with Session() as s:
                    s.add(Ticket(store_id=inc["store_id"], issue_type=inc["cause"], external_number=t["number"], source=t["source"], evidence="; ".join(inc["explain"])[:2000]))
                    s.commit()
            except Exception as exc:
                print("[live] ticket row failed:", exc)
        if self.sync_tickets or force_sync:
            work()
        else:
            self._bg(work)

    def classify_complaint(self, store, text):
        from engine import nlp
        res = nlp.classify(text)
        with self.lock:
            if res["needs_human_review"]:
                self._log(store, "info", "Complaint needs human review (low confidence %.0f%%): %.60s" % (100 * res["confidence"], text))
            else:
                self.pending[store][res["category"]] += 1
                self._log(store, "info", "Customer complaint classified as '%s' (%.0f%%)" % (res["category"], 100 * res["confidence"]))
        return res

    # ------------------------------------------------------------------ evidence pack / persistence / events
    def evidence_pack(self, inc):
        s, t = inc["store"], inc["tally"]
        affected = t.get("ex_late_orders", 0) + t.get("ex_cancel_orders", 0) + t.get("ex_lost_orders", 0)
        revenue = affected * float(self.P.aov[s]) + t.get("ex_spoil_inr", 0)
        tl = list(self.timeline[s])[-8:]
        sigs = [x["signal"] for x in inc["signals"][:6]]
        idx = [W.SIGNALS.index(x) for x in sigs]
        return dict(incident=inc["id"], store=inc["store_name"], city=inc["city"], opened=inc["opened_clock"], suspected_causes=inc["top3"],
                    orders_affected_est=int(round(affected)), revenue_at_risk_inr=int(round(revenue)),
                    estimate_note="Estimated from simulator ground truth since the incident opened; a real deployment would estimate from order data.",
                    timeline=dict(clock=[x["clock"] for x in tl], domain_scores={d: [x["D"][i] for x in tl] for i, d in enumerate(F.DOMAIN_NAMES)}),
                    top_signals=inc["signals"], onsets=inc["onsets"], recommended_steps=inc["recommend"], reason=inc.get("reason", ""), signal_idx=idx)

    def _persist_action(self, act):
        try:
            with Session() as s:
                row = s.get(Action, act["id"])
                payload = dict(title=act["title"], steps=act["steps"], result=act["result"], incident=act["incident"])
                if row is None:
                    s.add(Action(id=act["id"], store_id=act["store_id"], playbook=act["playbook"], mode=act["mode"], state=act["state"], confidence=act["confidence"], payload=payload))
                else:
                    row.state, row.payload = act["state"], payload
                s.commit()
        except Exception as exc:
            print("[live] action row failed:", exc)

    def _write_events(self, obs):
        """Mirror a few summary events of the watched store(s) into the unified `events` table (single source of truth)."""
        from core.ingest import ingest_events
        watched = {self.watch} | {s for s, i in self.open_inc.items() if i}
        ts = (datetime(2026, 1, 5, 11) + timedelta(minutes=15 * self.tick_n)).isoformat()
        evs = []
        for s in sorted(watched)[:4]:
            evs += window_events(s + 1, ts, {k: float(v[s]) for k, v in obs.items()})
        try:
            ingest_events(evs, actor="live-sim")
        except Exception as exc:
            print("[live] event mirror failed:", exc)

    # ------------------------------------------------------------------ view for the UI
    def _status(self, s):
        inc = self.open_inc[s]
        if inc is None:
            return "warning" if self.warn_active[s] and (self.scenarios[s] or not self.settings["calm"]) else "ok"
        if inc["status"] == "filtered":
            return "ok"
        return {"mitigating": "mitigated", "dry_run": "mitigated"}.get(inc["status"], "incident")

    def snapshot(self, sel=0):
        with self.lock:
            sel = int(np.clip(sel, 0, self.S - 1))
            self.watch = sel
            stores = []
            for s in range(self.S):
                tl = self.timeline[s][-1] if self.timeline[s] else None
                inc = self.open_inc[s]
                stores.append(dict(id=s + 1, name=self.P.name[s], city=self.P.city[s], lat=self.P.lat[s], lon=self.P.lon[s], status=self._status(s),
                                   issue=(inc["cause"] if inc and inc["status"] != "filtered" else None), risk=tl["risk"] if tl else 0,
                                   health=int(max(0, 100 - 9 * max(0, (max(tl["D"]) if tl else 0) - 2)))))
            ss = self.store_state[sel]
            tl = list(self.timeline[sel])
            inc = self.open_inc[sel] or self.last_inc[sel]
            obs = {k: round(float(v[sel]), 2) for k, v in self.last_obs.get("obs", {}).items()}
            items = []
            for x in self.skus:
                hidden = (ss.frozen_hidden and x["category"] == "frozen")
                items.append(dict(**x, hidden=hidden, unavailable=x["name"] in ss.unavailable_skus))
            approvals = [dict(id=a["id"], incident=a["incident"], store_id=a["store_id"], store=a["store_name"], title=a["title"], steps=a["steps"],
                              confidence=a["confidence"]) for a in self.actions.values() if a["state"] == "proposed"]
            s_inc = None
            if inc:
                s_inc = {k: v for k, v in inc.items() if k not in ("tally",)}
                s_inc["tally"] = {k: round(v, 1) for k, v in inc["tally"].items()}
                s_inc["actions"] = [dict(id=a, state=self.actions[a]["state"], title=self.actions[a]["title"], mode=self.actions[a]["mode"],
                                         result=self.actions[a]["result"]) for a in inc["actions"]]
                if inc["decision"] == "escalated":
                    s_inc["evidence_pack"] = self.evidence_pack(inc)
            return dict(tick=self.tick_n, clock=self.clock(), settings=dict(self.settings), servicenow=servicenow_client.mode(), stats=dict(self.stats),
                        stores=stores, selected=dict(id=sel + 1, name=self.P.name[sel], city=self.P.city[sel], timeline=tl, domains=F.DOMAIN_NAMES,
                                                     state=ss.to_dict(), incident=s_inc, obs=obs, items=items,
                                                     rider=dict(active=obs.get("riders_active"), idle_pct=obs.get("rider_idle_pct"), orders=obs.get("orders"),
                                                                incentive=ss.surge_incentive_inr, radius=ss.rider_radius_km, borrowed=ss.borrowed_riders),
                                                     scenarios=[SCENARIOS.get(x["type"]) for x in self.scenarios[sel]]),
                        feed=list(self.feed)[:60], approvals=approvals, scenarios=SCENARIOS)

    # ------------------------------------------------------------------ background clock
    def start(self):
        if self._thread and self._thread.is_alive():
            return

        def loop():
            while not self._stop.is_set():
                if not self.settings["paused"]:
                    try:
                        self.tick()
                    except Exception as exc:
                        print("[live] tick failed:", repr(exc))
                self._stop.wait(max(0.2, float(self.settings["tick_seconds"])))
        self._thread = threading.Thread(target=loop, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()


_engine = None
_engine_lock = threading.Lock()


def get_engine(**kw):
    global _engine
    with _engine_lock:
        if _engine is None:
            _engine = LiveEngine(**kw)
        return _engine
