"""
simulate_impact.py  -  replays the incidents of the 15 UNSEEN test stores twice and compares:
  (a) TODAY: data sits in silos. A person notices an incident only when ONE silo's own alarm fires, then needs time to react
      (and extra time to work out the cause if that silo's guess was wrong).
  (b) SYNERA: all silos fused; AUTO playbooks act within seconds, NEEDS_APPROVAL ones wait for a human click,
      low-confidence / unfamiliar cases go to a human WITH an evidence pack. If SYNERA misses an incident or acts on the wrong
      cause, the human process of (a) takes over.
Damage per window (late orders, cancellations, lost orders, extra complaints, spoiled stock) is the simulator's ground-truth excess.
A mitigation removes a share (`effectiveness`) of the damage from the moment it takes effect.
THIS IS A MODEL, NOT A MEASUREMENT: every assumption is in ASSUMPTIONS below and is written into evaluation/impact.json.
Run:  python simulate_impact.py
"""
import json
import os

import numpy as np
import pandas as pd

from engine import features as F
from engine import playbooks as PB
from sim import world as W

HERE = os.path.dirname(os.path.abspath(__file__))
EVAL = os.path.join(HERE, "evaluation")
SILOS = ["silo_sensors", "silo_complaints", "silo_rider_app", "silo_warehouse", "silo_payments"]
SYN = "hgb_fusion_plus_unknown_escalation"
ASSUMPTIONS = dict(
    human_reaction_median_min=20.0, human_reaction_sigma=0.6,        # from "an alarm fired in one silo" to "a person acts"
    extra_diagnosis_min_if_silo_guess_wrong=30.0,                    # a silo's alarm pointed at the wrong cause
    approval_click_median_min=5.0, approval_click_sigma=0.6,         # NEEDS_APPROVAL playbooks wait for a manager
    human_with_evidence_median_min=8.0, human_with_evidence_sigma=0.5,   # escalated cases come with an evidence pack
    refund_share_of_order_value_per_complaint=0.6,
    effectiveness_per_playbook={pb.cause: pb.effectiveness for pb in PB.PLAYBOOKS.values()},
    action_seconds_per_playbook={pb.cause: pb.action_seconds for pb in PB.PLAYBOOKS.values()},
    monte_carlo_draws=300, seed=2026,
    note="Reaction times and playbook effectiveness are ASSUMPTIONS, not measurements. Change them and re-run to see the sensitivity.")


def lognorm(rng, median, sigma, n):
    return np.exp(np.log(median) + sigma * rng.standard_normal(n))


def main(overrides=None, write=True):
    A = dict(ASSUMPTIONS)
    A.update(overrides or {})
    rng = np.random.default_rng(A["seed"])
    d = F.load_windows(os.path.join(HERE, "data", "windows.npz"))
    X, ex = d["X"], d["ex"]
    S, Wn = d["label"].shape
    P = W.Profiles(S, d["seed"])
    ir = pd.read_csv(os.path.join(EVAL, "incident_results.csv"))
    rc = json.load(open(os.path.join(EVAL, "rc_results.json")))
    real = ir[ir.type != "sensor_glitch"].reset_index(drop=True)
    test_stores = sorted(ir.store.unique())
    n_inc = len(real)
    # per-incident damage streams (cumulative, so "mitigate at window m" is a subtraction)
    streams = []
    for r in real.itertuples():
        a, b = r.start, min(Wn, r.start + r.dur)
        s = r.store
        aov = P.aov[s]
        late, canc, lost, comp, spoil = (ex[k][s, a:b] for k in ("ex_late_orders", "ex_cancel_orders", "ex_lost_orders", "ex_complaints", "ex_spoil_inr"))
        loss = (canc + lost) * aov + comp * A["refund_share_of_order_value_per_complaint"] * aov + spoil
        streams.append(dict(n=b - a, late=np.concatenate([[0], np.cumsum(late)]), comp=np.concatenate([[0], np.cumsum(comp)]),
                            loss=np.concatenate([[0], np.cumsum(loss)]), orders=np.concatenate([[0], np.cumsum(X[0, s, a:b])])))
    eff = np.array([A["effectiveness_per_playbook"][t] for t in real.type])
    act_s = np.array([A["action_seconds_per_playbook"][t] for t in real.type])
    mode = np.array([PB.PLAYBOOKS[t].mode for t in real.type])
    start = real.start.values
    # ---------- manual world: earliest single-silo alarm, then human reaction
    sil_w = np.stack([real[s + "_alert_w"].values for s in SILOS], axis=1).astype(float)
    sil_w[sil_w < 0] = np.inf
    first = sil_w.argmin(axis=1)
    man_det = sil_w.min(axis=1)
    man_correct = np.array([real[SILOS[f] + "_correct"].values[i] if np.isfinite(man_det[i]) else 0 for i, f in enumerate(first)])
    man_detected = np.isfinite(man_det) & (man_det < start + real.dur.values + 3)
    # ---------- SYNERA world
    sy_w = real[SYN + "_alert_w"].values.astype(float)
    sy_det = sy_w >= 0
    pred = real[SYN + "_pred"].values
    conf = real[SYN + "_conf"].values
    ood = real.hgb_ood.values == 1
    escalated = sy_det & ((pred == "unknown") | (conf < 0.7) | ood)
    correct_auto = sy_det & ~escalated & (pred == real.type.values)
    wrong_auto = sy_det & ~escalated & (pred != real.type.values)
    is_auto_mode = mode == "AUTO"

    D = A["monte_carlo_draws"]
    res_draws = []
    for _ in range(D):
        human = lognorm(rng, A["human_reaction_median_min"], A["human_reaction_sigma"], n_inc)
        extra = np.where(man_correct == 1, 0.0, A["extra_diagnosis_min_if_silo_guess_wrong"])
        man_m = np.where(man_detected, man_det + (human + extra) / 15.0, np.inf)          # mitigation window (float)
        evid = lognorm(rng, A["human_with_evidence_median_min"], A["human_with_evidence_sigma"], n_inc)
        appr = lognorm(rng, A["approval_click_median_min"], A["approval_click_sigma"], n_inc)
        sy_m = np.full(n_inc, np.inf)
        sy_m = np.where(correct_auto & is_auto_mode, sy_w + act_s / 900.0, sy_m)
        sy_m = np.where(correct_auto & ~is_auto_mode, sy_w + (appr * 60 + act_s) / 900.0, sy_m)
        sy_m = np.where(escalated, sy_w + evid / 15.0, sy_m)
        sy_m = np.where(~sy_det | wrong_auto, man_m, sy_m)                                  # fall back to the human process
        out = {}
        for tag, m in (("manual", man_m), ("synera", sy_m)):
            late = comp = loss = 0.0
            per_type = {t: [0.0, 0.0] for t in W.INCIDENT_TYPES}
            for i, st in enumerate(streams):
                k = int(np.clip(np.ceil(m[i] - start[i]), 0, st["n"]))
                saved = eff[i] if np.isfinite(m[i]) else 0.0
                late += st["late"][-1] - saved * (st["late"][-1] - st["late"][k])
                comp += st["comp"][-1] - saved * (st["comp"][-1] - st["comp"][k])
                l = st["loss"][-1] - saved * (st["loss"][-1] - st["loss"][k])
                loss += l
                per_type[real.type.values[i]][0] += l
                per_type[real.type.values[i]][1] += st["comp"][-1] - saved * (st["comp"][-1] - st["comp"][k])
            out[tag] = dict(late_orders=late, complaints=comp, loss_inr=loss, per_type=per_type,
                            mttm_min=float(np.nanmedian(np.where(np.isfinite(m), (m - start) * 15, np.nan))), never=int((~np.isfinite(m)).sum()))
        res_draws.append(out)

    def agg(tag, key):
        v = np.array([r[tag][key] for r in res_draws])
        return dict(mean=float(v.mean()), p5=float(np.percentile(v, 5)), p95=float(np.percentile(v, 95)))
    post = slice(F.WARMUP_WINDOWS, Wn)
    tot_orders = float(sum(X[0, s, post].sum() for s in test_stores))
    obs_late = float(sum((X[1, s, post] * X[0, s, post]).sum() for s in test_stores))
    months = len(test_stores) * (Wn - F.WARMUP_WINDOWS) / 96 / 30.0
    hl = {}
    for tag in ("manual", "synera"):
        hl[tag] = dict(loss_inr=agg(tag, "loss_inr"), extra_complaints=agg(tag, "complaints"), late_orders_in_incidents=agg(tag, "late_orders"),
                       median_minutes_to_mitigate=agg(tag, "mttm_min"), incidents_never_mitigated=float(np.mean([r[tag]["never"] for r in res_draws])))
    base_late_non_incident = obs_late - float(sum(s["late"][-1] for s in streams))
    sla = {}
    for tag in ("manual", "synera"):
        late_total = base_late_non_incident + hl[tag]["late_orders_in_incidents"]["mean"]
        sla[tag] = round(1 - late_total / tot_orders, 4)
    by_type = {}
    for t in W.INCIDENT_TYPES[:-1]:
        idx = [i for i, ty in enumerate(real.type.values) if ty == t]
        if not idx:
            continue
        mi = np.mean([r["manual"]["per_type"][t][0] for r in res_draws])
        si = np.mean([r["synera"]["per_type"][t][0] for r in res_draws])
        by_type[t] = dict(incidents=len(idx), loss_manual_inr=round(float(mi)), loss_synera_inr=round(float(si)), saved_inr=round(float(mi - si)),
                          synera_auto_share=round(float(np.mean(correct_auto[idx] & is_auto_mode[idx])), 3),
                          synera_approval_share=round(float(np.mean(correct_auto[idx] & ~is_auto_mode[idx])), 3),
                          synera_escalated_share=round(float(np.mean(escalated[idx])), 3), synera_missed_share=round(float(np.mean(~sy_det[idx])), 3))
    sm, sy = rc["methods"]["silo_sensors"]["incident"], rc["methods"][SYN]["incident"]
    gl_total = sy["glitches"]
    out = dict(
        assumptions=A, evaluation_period=dict(test_stores=len(test_stores), store_months=round(months, 1), real_incidents=n_inc, orders_total=round(tot_orders)),
        headline=dict(
            manual=hl["manual"], synera=hl["synera"],
            loss_saved_inr=dict(mean=hl["manual"]["loss_inr"]["mean"] - hl["synera"]["loss_inr"]["mean"],
                                p5=float(np.percentile([r["manual"]["loss_inr"] - r["synera"]["loss_inr"] for r in res_draws], 5)),
                                p95=float(np.percentile([r["manual"]["loss_inr"] - r["synera"]["loss_inr"] for r in res_draws], 95))),
            complaints_avoided=dict(mean=hl["manual"]["extra_complaints"]["mean"] - hl["synera"]["extra_complaints"]["mean"]),
            sla_10min_compliance=sla,
            auto_resolved_pct=round(float(np.mean(correct_auto & is_auto_mode)) * 100, 1),
            approved_by_human_pct=round(float(np.mean(correct_auto & ~is_auto_mode)) * 100, 1),
            escalated_with_evidence_pct=round(float(np.mean(escalated)) * 100, 1),
            missed_by_synera_pct=round(float(np.mean(~sy_det)) * 100, 1),
            wrong_auto_action_pct=round(float(np.mean(wrong_auto)) * 100, 1),
            root_cause_correct_pct=dict(manual_first_silo=round(float(np.mean(man_correct)) * 100, 1),
                                        synera=round(float(np.mean(real[SYN + "_correct"].values)) * 100, 1)),
            median_minutes_to_detect=dict(manual_incl_reaction=round(float(np.nanmedian(np.where(man_detected, (man_det - start) * 15 + A["human_reaction_median_min"], np.nan))), 1),
                                          synera=round(float(np.nanmedian(np.where(sy_det, (sy_w - start) * 15, np.nan))), 1)),
            false_alarms=dict(synera_false_alert_episodes=int(sy["false_alert_episodes"]), synera_glitches_wrongly_acted_on=int(round(sy["glitch_wrong_action_rate"] * gl_total)),
                              sensor_silo_false_alert_episodes=int(sm["false_alert_episodes"]),
                              sensor_silo_glitches_wrongly_acted_on=int(round(sm["glitch_wrong_action_rate"] * gl_total)), glitches_in_period=gl_total)),
        by_type=by_type)
    if not write:
        return out
    out["sensitivity_human_reaction_median_min"] = {}
    for med in (10, 20, 40, 60):
        o = main({"human_reaction_median_min": med, "monte_carlo_draws": 60}, write=False)
        out["sensitivity_human_reaction_median_min"][str(med)] = dict(
            loss_saved_inr=round(o["headline"]["loss_saved_inr"]["mean"]), saved_pct_of_manual_loss=round(100 * o["headline"]["loss_saved_inr"]["mean"] / o["headline"]["manual"]["loss_inr"]["mean"], 1))
    out["not_counted"] = ("Forecast-based pre-emption (acting on the 30-120 minute warning before an incident starts) is NOT counted. "
                          "Only reaction after the incident starts is modelled, so the saving is conservative on that point; "
                          "the manual world is generous to humans (it assumes every silo has its own working alarm).")
    json.dump(out, open(os.path.join(EVAL, "impact.json"), "w"), indent=2)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
        ax[0].bar(["Today (silos)", "SYNERA"], [hl["manual"]["loss_inr"]["mean"] / 1e5, hl["synera"]["loss_inr"]["mean"] / 1e5], color=["#c0504d", "#2e7d32"])
        ax[0].set_ylabel("loss during incidents (Rs lakh)"); ax[0].set_title("Modelled loss, %d real incidents, 15 stores" % n_inc)
        ts = list(by_type)
        ax[1].barh(ts, [by_type[t]["saved_inr"] / 1e3 for t in ts], color="#2e7d32"); ax[1].set_xlabel("modelled saving (Rs thousand)")
        ax[1].set_title("Saving by incident type"); fig.tight_layout(); fig.savefig(os.path.join(EVAL, "impact.png"), dpi=130); plt.close(fig)
    except Exception as exc:
        print("[plot skipped]", exc)
    h = out["headline"]
    print("incidents %d | loss manual Rs %.0f  synera Rs %.0f  saved Rs %.0f (p5-p95 %.0f - %.0f)" % (
        n_inc, hl["manual"]["loss_inr"]["mean"], hl["synera"]["loss_inr"]["mean"], h["loss_saved_inr"]["mean"], h["loss_saved_inr"]["p5"], h["loss_saved_inr"]["p95"]))
    print("SLA manual %.4f synera %.4f | auto %.1f%% approved %.1f%% escalated %.1f%% missed %.1f%% wrong-auto %.1f%%" % (
        sla["manual"], sla["synera"], h["auto_resolved_pct"], h["approved_by_human_pct"], h["escalated_with_evidence_pct"], h["missed_by_synera_pct"], h["wrong_auto_action_pct"]))
    print("median detect min: ", h["median_minutes_to_detect"], "| RC correct:", h["root_cause_correct_pct"])
    print("sensitivity:", out["sensitivity_human_reaction_median_min"])
    return out


if __name__ == "__main__":
    main()
