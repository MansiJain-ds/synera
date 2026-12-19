"""
engine/playbooks.py  -  what SYNERA is allowed to DO about each root cause.
Every playbook has: the cause it answers, a mode (AUTO = may act alone, NEEDS_APPROVAL = a human must click Approve),
safety checks that must all pass, an apply() that changes the store's operating state, a rollback() that exactly undoes it,
and the steps shown to people. Actuators (hiding items in the app, raising rider incentives ...) are SIMULATED in this
project: apply() edits a StoreState object that the demo customer / rider app screens read.
Dry-run mode records what WOULD be done and changes nothing.
"""
from dataclasses import dataclass, field

MAX_ACTIONS_PER_HOUR = 3      # per store; stops a confused engine from piling up actions


@dataclass
class StoreState:
    frozen_hidden: bool = False
    eta_extra_min: int = 0
    surge_incentive_inr: int = 0
    rider_radius_km: float = 2.0
    borrowed_riders: int = 0
    pick_priority: str = "fifo"          # fifo / urgent_first
    extra_pickers: int = 0
    unavailable_skus: list = field(default_factory=list)
    recount_task: bool = False
    payment_mode: str = "default"        # default / upi_first / fallback_gateway
    backup_power: bool = False
    promos_paused: bool = False
    order_throttle_pct: int = 0
    banners: list = field(default_factory=list)

    def to_dict(self):
        return dict(self.__dict__)


@dataclass
class Context:
    store_id: int
    cls: str
    conf: float
    ood: bool
    z: dict            # signal -> z-score (average of the last 2 windows)
    dom: dict          # domain -> anomaly score
    recent_actions: int
    already_active: bool
    sku_pool: list = field(default_factory=list)


def _evidence(sig_conds):
    def check(ctx):
        bad = [n for n, f in sig_conds if not f(ctx.z)]
        return (not bad, "evidence confirms: " + ", ".join(n for n, _ in sig_conds) if not bad else "evidence missing: " + ", ".join(bad))
    return check


def _generic(ctx, pb):
    out = []
    out.append((ctx.conf >= pb.min_conf, "confidence %.0f%% >= required %.0f%%" % (100 * ctx.conf, 100 * pb.min_conf)))
    out.append((not ctx.ood, "pattern is familiar (not out-of-distribution)"))
    out.append((ctx.recent_actions < MAX_ACTIONS_PER_HOUR, "rate limit: %d of %d actions used this hour" % (ctx.recent_actions, MAX_ACTIONS_PER_HOUR)))
    out.append((not ctx.already_active, "no identical action already active"))
    return out


@dataclass
class Playbook:
    key: str
    cause: str
    title: str
    mode: str
    min_conf: float
    steps: list
    recommend: list
    evidence: object
    apply: object
    rollback: object
    ticket: bool = False
    urgency: str = "1"
    effectiveness: float = 0.0          # share of the incident's customer impact removed once applied (ASSUMPTION used by simulate_impact.py)
    action_seconds: float = 5.0         # time from decision to effect, in the impact simulation

    def checks(self, ctx):
        res = _generic(ctx, self)
        ok, msg = self.evidence(ctx)
        res.append((ok, msg))
        return res


def _freezer_apply(s, ctx):
    s.frozen_hidden = True
    s.banners.append("Frozen items temporarily unavailable")
    return ["Hid all frozen SKUs in the customer app", "Raised ServiceNow ticket for the refrigeration technician", "Told the store manager to move stock to a working freezer"]


def _freezer_rollback(s):
    s.frozen_hidden = False
    s.banners = [b for b in s.banners if "Frozen" not in b]


def _rider_apply(s, ctx):
    s.surge_incentive_inr, s.rider_radius_km, s.borrowed_riders, s.eta_extra_min = 30, 3.5, 4, 6
    s.banners.append("High demand: delivery may take a few extra minutes")
    return ["Rider incentive +Rs 30 per order", "Rider assignment radius 2.0 km -> 3.5 km", "Requested 4 riders from the nearest store", "Customer ETA +6 min"]


def _rider_rollback(s):
    s.surge_incentive_inr, s.rider_radius_km, s.borrowed_riders, s.eta_extra_min = 0, 2.0, 0, 0
    s.banners = [b for b in s.banners if "High demand" not in b]


def _pick_apply(s, ctx):
    s.pick_priority, s.extra_pickers = "urgent_first", 2
    return ["Pick queue re-ordered: oldest / promised-10-min orders first", "2 floor staff reassigned to picking", "Manager alerted about pack-time slowdown"]


def _pick_rollback(s):
    s.pick_priority, s.extra_pickers = "fifo", 0


def _inv_apply(s, ctx):
    s.unavailable_skus = list(ctx.sku_pool[:3])
    s.recount_task = True
    return ["Marked %d suspect SKUs unavailable (stops wrong / missing items)" % len(s.unavailable_skus), "Created a stock recount task for the picker team",
            "Substitution suggestions switched to same-brand only"]


def _inv_rollback(s):
    s.unavailable_skus, s.recount_task = [], False


def _pay_apply(s, ctx):
    s.payment_mode = "upi_first"
    s.banners.append("Cards are slow right now. UPI is fastest")
    return ["Checkout now shows UPI first", "Gateway health alert sent to the payments team"]


def _pay_rollback(s):
    s.payment_mode = "default"
    s.banners = [b for b in s.banners if "Cards" not in b]


def _power_apply(s, ctx):
    s.backup_power, s.frozen_hidden = True, True
    s.banners.append("Some items temporarily unavailable")
    return ["Switched critical loads to backup power (simulated actuator)", "Hid frozen SKUs to protect cold-chain promises", "Raised ServiceNow ticket for the electrician"]


def _power_rollback(s):
    s.backup_power, s.frozen_hidden = False, False
    s.banners = [b for b in s.banners if "Some items" not in b]


def _surge_apply(s, ctx):
    s.promos_paused, s.order_throttle_pct = True, 20
    s.banners.append("Very busy right now. Thanks for your patience")
    return ["Paused low-margin promotions", "Throttled new orders by 20% to protect the 10-minute promise"]


def _surge_rollback(s):
    s.promos_paused, s.order_throttle_pct = False, 0
    s.banners = [b for b in s.banners if "Very busy" not in b]


Z = lambda k: (lambda z: z.get(k, 0))
PLAYBOOKS = {pb.cause: pb for pb in [
    Playbook("freezer", "freezer_failure", "Freezer failure", "AUTO", 0.75,
             ["Hide frozen SKUs", "Raise technician ticket", "Notify manager", "Auto-restore when temperature is back"],
             ["Move frozen stock to a working unit", "Send the refrigeration technician", "Check the compressor and power supply"],
             _evidence([("compressor current abnormal or temperature far above normal", lambda z: abs(z.get("compressor_amp", 0)) > 3 or z.get("temp_mean", 0) > 4)]),
             _freezer_apply, _freezer_rollback, ticket=True, effectiveness=0.85, action_seconds=4),
    Playbook("rider", "rider_shortage", "Rider shortage", "NEEDS_APPROVAL", 0.75,
             ["Raise rider incentive", "Widen assignment radius", "Borrow riders from nearby store", "Extend customer ETA"],
             ["Call standby riders", "Check for rain / strike / local event", "Consider pausing far-away pincodes"],
             _evidence([("fewer riders than usual", lambda z: z.get("riders_active", 0) < -1.5)]),
             _rider_apply, _rider_rollback, effectiveness=0.55, action_seconds=300),
    Playbook("picking", "slow_picking", "Slow picking", "AUTO", 0.75,
             ["Re-prioritise pick queue", "Reassign pickers", "Alert manager"],
             ["Check picker headcount and layout changes", "Look for a blocked aisle or broken scanner"],
             _evidence([("pack time above normal", lambda z: z.get("avg_pack_sec", 0) > 3)]),
             _pick_apply, _pick_rollback, effectiveness=0.5, action_seconds=10),
    Playbook("inventory", "inventory_mismatch", "Inventory mismatch", "AUTO", 0.75,
             ["Mark suspect SKUs unavailable", "Create recount task", "Restrict substitutions"],
             ["Run a cycle count on the affected shelves", "Check the last GRN / put-away"],
             _evidence([("items not found while picking", lambda z: z.get("nf_rate", 0) > 2.5 or z.get("stockouts", 0) > 2.5)]),
             _inv_apply, _inv_rollback, effectiveness=0.6, action_seconds=8),
    Playbook("payment", "payment_gateway", "Payment gateway degradation", "AUTO", 0.75,
             ["Show UPI first", "Alert payments team"],
             ["Check the gateway status page", "Switch to the secondary gateway if it persists"],
             _evidence([("payment failures or slow gateway", lambda z: z.get("pay_fail_rate", 0) > 3 or z.get("gateway_ms", 0) > 3)]),
             _pay_apply, _pay_rollback, effectiveness=0.6, action_seconds=3),
    Playbook("power", "power_failure", "Power / UPS failure", "AUTO", 0.75,
             ["Switch to backup", "Protect cold chain", "Raise electrician ticket"],
             ["Check mains supply and the UPS battery", "Keep freezer doors closed"],
             _evidence([("devices offline / power lost", lambda z: z.get("devices_offline", 0) > 2.5 or z.get("power_ok", 0) < -2.0)]),
             _power_apply, _power_rollback, ticket=True, effectiveness=0.6, action_seconds=6),
    Playbook("surge", "demand_surge", "Demand surge", "NEEDS_APPROVAL", 0.75,
             ["Pause low-margin promos", "Throttle new orders"],
             ["Bring in extra pickers / riders", "Check whether a match or festival is driving demand"],
             _evidence([("orders far above normal", lambda z: z.get("orders", 0) > 2.0)]),
             _surge_apply, _surge_rollback, effectiveness=0.45, action_seconds=300),
]}
UNKNOWN_RECOMMEND = ["Check the customer app, order intake and payment flow", "Look at the signals that moved first (timeline)", "Call the store manager to describe what they see"]

BY_KEY = {pb.key: pb for pb in PLAYBOOKS.values()}
