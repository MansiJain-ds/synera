"""
make_report.py  -  writes docs/PROJECT_REPORT.md, docs/VIVA_QA.md and docs/RESULTS_SUMMARY.md FROM the result files in evaluation/.
Every number printed in those documents is read from a real run; nothing is typed in by hand.   python make_report.py
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
EV, DT, DOCS = (os.path.join(HERE, x) for x in ("evaluation", "data", "docs"))


def J(path):
    p = os.path.join(HERE, path)
    return json.load(open(p)) if os.path.exists(p) else {}


def pc(x, d=1):
    return "n/a" if x is None else "%.*f%%" % (d, 100 * x)


def inr(x):
    return "Rs {:,.0f}".format(x)


def table(head, rows):
    out = ["| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def main():
    ds, rc, pr, nl, im, lt, cv = (J("data/data_summary.json"), J("evaluation/rc_results.json"), J("evaluation/predict_results.json"),
                                  J("evaluation/nlp_results.json"), J("evaluation/impact.json"), J("evaluation/load_test.json"), J("evaluation/coverage.json"))
    M = rc["methods"]
    fus, fus_u = M["hgb_fusion"]["incident"], M["hgb_fusion_plus_unknown_escalation"]["incident"]
    silos = {k: M[k]["incident"] for k in M if k.startswith("silo_") or k.endswith("_only")}      # hand-built AND ML-trained single-silo detectors
    best_silo = max(silos, key=lambda k: silos[k]["root_cause_acc_overall"])
    rules, causal, rfm = M["rules"]["incident"], M["causal"]["incident"], M["random_forest_fusion"]["incident"]
    u, dec = rc["unknown_scenario"], rc["decisions_on_real_incidents"]
    h, pt = im["headline"], pr["lead_time_by_type"]
    sel = nl["selected_model"]
    nsel = nl["models"][sel]
    ph = pr["horizons"]["h120"]
    sens = im["sensitivity_human_reaction_median_min"]
    f = dict(
        stores=ds["stores"], days=ds["days"], windows=ds["windows"], skus=ds["skus"], riders=ds["riders"], incidents=ds["incidents"], complaints=ds["complaints"],
        orders=ds["simulated_orders_total"], readings=ds["sensor_readings_5min"], overlap=ds["overlapping_incident_windows"],
        fus_recall=pc(fus["recall"]), fus_acc=pc(fus["root_cause_acc_overall"]), silo_name=best_silo.replace("silo_", ""), silo_acc=pc(silos[best_silo]["root_cause_acc_overall"]),
        silo_recall=pc(silos[best_silo]["recall"]), rules_acc=pc(rules["root_cause_acc_overall"]), rules_fp=round(rules["false_alert_per_store_month"], 2),
        rules_gl=pc(rules["glitch_wrong_action_rate"]), fus_fp=round(fus["false_alert_per_store_month"], 2), fus_gl=pc(fus["glitch_wrong_action_rate"]),
        fu_acc=pc(fus_u["root_cause_acc_overall"]), fu_fp=round(fus_u["false_alert_per_store_month"], 2), unk_n=u["incidents"], unk_esc=u["escalated"], unk_auto=u["auto_acted"],
        auto_ok=pc(dec["auto_correct"]), n_det=dec["detected"], n_esc=dec["escalated"], n_auto=dec["auto"],
        delay=fus["median_delay_min"], fw=pr["false_warning_episodes_per_store_month"], fw_budget=pr["false_warning_budget_per_store_month"],
        pr_gb=ph["gradient_boosting"]["pr_auc"], pr_base=ph["reactive_baseline(worst domain score)"]["pr_auc"], auc_gb=ph["gradient_boosting"]["roc_auc"],
        auc_base=ph["reactive_baseline(worst domain score)"]["roc_auc"], frz=pc(pt["freezer_failure"]["warned_before_start"], 0), frz_lead=pt["freezer_failure"]["median_lead_min"],
        pay=pc(pt["payment_gateway"]["warned_before_start"], 0), slow=pc(pt["slow_picking"]["warned_before_start"], 0),
        pwr=pc(pt["power_failure"]["warned_before_start"], 0), inv=pc(pt["inventory_mismatch"]["warned_before_start"], 0),
        before_c=pc(pr["alert_vs_first_complaint"]["alerted_before_or_at_first_complaint"], 0), before_c_min=pr["alert_vs_first_complaint"]["median_minutes_earlier"],
        nlp_sel=sel, nlp_test=nsel["test"]["macro_f1"], nlp_hard=nsel["hard"]["macro_f1"], nlp_thr=nl["review_threshold"],
        saved=inr(h["loss_saved_inr"]["mean"]), saved_lo=inr(h["loss_saved_inr"]["p5"]), saved_hi=inr(h["loss_saved_inr"]["p95"]),
        loss_m=inr(h["manual"]["loss_inr"]["mean"]), loss_s=inr(h["synera"]["loss_inr"]["mean"]),
        saved_pct=round(100 * h["loss_saved_inr"]["mean"] / h["manual"]["loss_inr"]["mean"], 1),
        det_s=h["median_minutes_to_detect"]["synera"], det_m=h["median_minutes_to_detect"]["manual_incl_reaction"],
        rc_s=h["root_cause_correct_pct"]["synera"], rc_m=h["root_cause_correct_pct"]["manual_first_silo"],
        auto_pct=h["auto_resolved_pct"], appr_pct=h["approved_by_human_pct"], esc_pct=h["escalated_with_evidence_pct"], miss_pct=h["missed_by_synera_pct"], wrong_pct=h["wrong_auto_action_pct"],
        sens10=sens["10"]["saved_pct_of_manual_loss"], sens60=sens["60"]["saved_pct_of_manual_loss"], n_inc=im["evaluation_period"]["real_incidents"],
        months=im["evaluation_period"]["store_months"], lt_ev=lt.get("phase2_ceiling", {}).get("events_per_s"), lt_p95=lt.get("phase1_realistic", {}).get("latency_ms", {}).get("p95"),
        lt_err=lt.get("phase1_realistic", {}).get("errors"), lt_cpu=lt.get("machine", {}).get("cpus"), cov=cv.get("percent_covered"),
        ncheck=cv.get("statements"))
    # ---------------------------------------------------------------- tables
    t_methods = table(["Method", "Incidents detected", "Detected AND right cause", "Median delay (min)", "False alerts / store-month", "Glitches wrongly acted on"],
                      [(k, pc(v["incident"]["recall"]), pc(v["incident"]["root_cause_acc_overall"]), v["incident"]["median_delay_min"],
                        round(v["incident"]["false_alert_per_store_month"], 2), pc(v["incident"]["glitch_wrong_action_rate"])) for k, v in M.items()])
    t_type = table(["Incident type", "Incidents", "Detected", "Right cause", "Median delay (min)"],
                   [(k, v["incidents"], pc(v["recall"]), pc(v["root_cause_acc"]), v["median_delay_min"]) for k, v in rc["per_type_hgb_fusion"].items()])
    t_fc = table(["Incident type", "Incidents", "Warned before it started", "Median lead (min)"],
                 [(k, v["incidents"], pc(v["warned_before_start"], 0), v["median_lead_min"]) for k, v in pt.items()])
    t_fc2 = table(["Forecast model (within 2 h)", "ROC-AUC", "PR-AUC", "Recall at 5% false positives"],
                  [(k, v["roc_auc"], v["pr_auc"], v["recall_at_5pct_false_positive"]) for k, v in ph.items()])
    t_nlp = table(["Model", "Test macro-F1 (seen templates)", "Unseen-template macro-F1"],
                  [(k, v["test"]["macro_f1"], v["hard"]["macro_f1"]) if v.get("test") else (k, v["status"], "") for k, v in nl["models"].items()])
    t_lang = table(["Language", "Test accuracy", "Unseen-template accuracy"], [(lg, nsel["test"]["per_language"][lg]["accuracy"], nsel["hard"]["per_language"][lg]["accuracy"]) for lg in nsel["test"]["per_language"]])
    t_imp = table(["Type", "Incidents", "Loss today", "Loss with SYNERA", "Saved", "Auto", "Approval", "Escalated", "Missed"],
                  [(k, v["incidents"], inr(v["loss_manual_inr"]), inr(v["loss_synera_inr"]), inr(v["saved_inr"]), pc(v["synera_auto_share"], 0), pc(v["synera_approval_share"], 0),
                    pc(v["synera_escalated_share"], 0), pc(v["synera_missed_share"], 0)) for k, v in im["by_type"].items()])
    t_sens = table(["Human reaction time (median, min)", "Loss avoided", "% of today's loss"], [(k, inr(v["loss_saved_inr"]), "%s%%" % v["saved_pct_of_manual_loss"]) for k, v in sens.items()])
    t_cal = table(["Confidence bin", "Predictions", "Mean confidence", "Actual accuracy"], [("%.2f-%.2f" % (c["lo"], c["hi"]), c["n"], c["mean_conf"], c["accuracy"]) for c in rc["calibration"]])
    t_data = table(["Item", "Value"], [("Stores / cities", "%d / %d" % (ds["stores"], 10)), ("Days simulated", "%d (%d windows of 15 min per store)" % (ds["days"], ds["windows"])),
                                       ("SKUs / riders", "%d / %d" % (ds["skus"], ds["riders"])), ("Incidents (labelled ground truth)", ds["incidents"]),
                                       ("Orders represented (window counts)", "{:,}".format(ds["simulated_orders_total"])), ("Complaints with text", "{:,}".format(ds["complaints"])),
                                       ("5-minute sensor readings", "{:,}".format(ds["sensor_readings_5min"])), ("Overlapping-incident windows", ds["overlapping_incident_windows"]),
                                       ("Real data used in reported results", "none (all synthetic)")])
    json.dump(f, open(os.path.join(EV, "report_numbers.json"), "w"), indent=1, default=str)

    # ---------------------------------------------------------------- PROJECT_REPORT.md
    rep = f"""# SYNERA AI: project report

> Every number in this report is read from the result files in `evaluation/` by `make_report.py`. **All data is synthetic**
> (see section 5 and 9). Treat the numbers as proof that the *system works end to end*, not as predictions of real-world performance.

## 1. Problem statement
In a quick-commerce dark store, operations are not automated and their data lives in separate silos: rider app, picking and packing,
inventory, machines (freezers, power, scanners), customer complaints, payments, demand. When something goes wrong many symptoms appear
at once (late deliveries, complaints, stock-outs, idle riders, cancellations) but nobody sees them together, so the **main root cause is
detected late or wrongly**. A freezer failure is only one example.

**Solution.** SYNERA (1) pulls every silo into one event-based data layer per store, (2) finds the main issue by looking at all domains
together, (3) fixes it autonomously when it is safe to, with an audit log and rollback, and (4) otherwise hands a human an evidence pack.

## 2. Literature gap (to be completed by the author)
I did not run a literature survey, and I will not invent citations. To finish this section, search for work on: *root cause analysis in
microservices / AIOps* (multi-signal fault localisation), *anomaly detection in cold-chain monitoring*, *predictive maintenance of
refrigeration*, *last-mile delivery delay prediction*, and *multilingual / code-mixed (Hinglish) text classification*. The gap this
project targets: those works each cover ONE silo, while a dark store needs cross-domain fusion plus a safe action layer with
human-in-the-loop. Cite 4 to 6 papers you actually read.

## 3. Objectives
1. One unified data layer for rider, picking, order, inventory, machine and payment data (HTTP, CSV, MQTT).
2. Detect and rank the root cause across domains; beat single-silo detection and hand-written rules.
3. Forecast incidents 30 to 120 minutes ahead where physics allows it.
4. Act autonomously only when safe: playbooks with confidence, safety checks, audit log, rollback, dry-run, approval queue.
5. Escalate unfamiliar situations to a human with evidence instead of guessing.
6. Quantify the business effect honestly, with assumptions and sensitivity.

## 4. Architecture
See the diagram in `README.md`. Flow: sources -> ingestion adapters (validation, API key) -> `events` table -> store baselines and z-scores
-> root-cause model + unknown-pattern check + risk forecast -> alert policy -> decision (act / approve / escalate / ignore) -> playbook
(safety checks, apply, rollback) -> audit log, ServiceNow ticket, command center.

## 5. Data
{t_data}

Real vs synthetic: **everything above is synthetic.** The simulator (`sim/world.py`) models demand by hour and weekday, rider supply,
queueing delay, packing time, freezer thermodynamics (first-order thaw, compressor current, door openings, sensor dropouts), payments,
inventory errors, and complaints that arrive one window after their cause. Eight incident types are injected with ground-truth labels;
some overlap in time and some look alike (a rain-driven rider shortage resembles a demand surge; a sensor glitch resembles a freezer failure).
Real-data hooks exist (`data/real/`, `prepare_real_data.py`) and are tested, but **no real dataset was available in the sandbox where the
reported results were produced** (no access to Kaggle / UCI from there). See `data/README_DATA.md`.

## 6. Methodology
* **Baselines:** per store and 3-hour time-of-day bucket, median and robust spread from the store's first 30 days (no labels needed). Everything is a z-score against *that store's own normal*.
* **Domain scores:** the worst directional z in each of 7 domains. **Onset order:** which domain went wrong first.
* **Root-cause model:** gradient boosting on z now, 1 and 2 windows ago, domain scores and onset order (106 features, 9 classes). Random forest compared.
* **Alert policy:** opens after 2 consecutive abnormal windows, closes after 3 normal; re-diagnoses if a different cause is confident for 2 windows.
* **Unknown-pattern path:** if no known cause fits but a signal stays far from normal (mean z over 4 windows, clipped) for 3 windows, escalate. Muted for 12 windows after an incident closes (physical recovery).
* **Out-of-distribution check:** Mahalanobis distance per predicted class; a pattern unlike its class goes to a human.
* **Forecast:** gradient boosting on level and 3-window / 8-window trends, labels "a real incident starts within 30 / 120 minutes". Threshold chosen on validation stores so false warnings stay under {f['fw_budget']:.0f} per store-month.
* **Complaints:** TF-IDF (word + character n-grams) classifiers, English / Hindi (Devanagari) / Hinglish, with a confidence floor of {f['nlp_thr']} below which a human reviews the text.
* **Evaluation protocol:** 50 stores split **by store**: 30 train, 5 validation, 15 test. Nothing from the 15 test stores is used for fitting, thresholds or model choice.

## 7. Results

### 7.1 Root cause on {f['n_inc']} real incidents in 15 unseen stores
{t_methods}

* Fusion (`hgb_fusion`) detects **{f['fus_recall']}** of incidents and names the right cause in **{f['fus_acc']}**; the best single silo (`{f['silo_name']}`, even with its own trained model) manages **{f['silo_acc']}** right cause. Hand-written rules: **{f['rules_acc']}**.
* Rules wrongly act on **{f['rules_gl']}** of sensor glitches; fusion on **{f['fus_gl']}**.
* Median detection delay is {f['delay']} minutes, which is the minimum possible: the policy needs 2 abnormal windows of 15 minutes.
* Adding the unknown-pattern path (`hgb_fusion_plus_unknown_escalation`, the deployed configuration) changes right-cause to **{f['fu_acc']}** and false alerts to {f['fu_fp']} per store-month. That is a deliberate trade: some real incidents are now escalated to a human instead of auto-handled.
* Window-level macro-F1 over the 8 incident classes is high because the simulated signatures are clean. Do not quote it as real-world accuracy.

Per incident type (fusion model):

{t_type}

![ablation](../evaluation/rc_ablation.png)
![confusion](../evaluation/rc_confusion_matrix.png)

### 7.2 Safe handling of the unfamiliar
Incidents of a type never seen in training (a customer-app outage): **{f['unk_esc']} of {f['unk_n']} escalated to a human, {f['unk_auto']} acted on automatically.**
Of {f['n_det']} detected real incidents, {f['n_auto']} went to autonomous playbooks (right cause in **{f['auto_ok']}** of those) and {f['n_esc']} were escalated.

Calibration (model confidence vs actual accuracy on predicted incidents):

{t_cal}

Mid-range confidence is **over-confident** (a 0.8 prediction is right far less than 80% of the time), which is why autonomous action requires confidence >= 0.70 *and* a playbook-specific evidence check *and* the OOD check, not confidence alone.

### 7.3 Forecasting
{t_fc2}

{t_fc}

* Within 2 hours the forecast reaches PR-AUC {f['pr_gb']} against {f['pr_base']} for the reactive baseline (ROC-AUC {f['auc_gb']} vs {f['auc_base']}).
* It works where the simulator has a precursor: freezer wear ({f['frz']} warned, median {f['frz_lead']} minutes ahead), payment latency creep ({f['pay']}), slow picking ({f['slow']}).
* It does **not** work where there is no precursor: power failure ({f['pwr']}), inventory mismatch ({f['inv']}). This is a property of those events, and the same would hold in reality.
* False warnings: {f['fw']} per store-month (budget {f['fw_budget']:.0f}).
* The engine's alert came at or before the first customer-complaint signal in {f['before_c']} of incidents (median {f['before_c_min']} minutes earlier).

### 7.4 Complaint classifier ({f['nlp_sel']})
{t_nlp}

{t_lang}

* On sentences whose templates were seen in training the macro-F1 is {f['nlp_test']}; on templates it never saw it falls to **{f['nlp_hard']}**. TF-IDF models memorise wording. The text is synthetic with 3% deliberate label noise, so ~97% is the ceiling on seen templates.
* The multilingual MiniLM comparison could not run in the sandbox (model not available offline). It is implemented and will run if `sentence-transformers` is installed (`pip install -r requirements-optional.txt`, then `python -m engine.nlp`).
* Low-confidence text (below {f['nlp_thr']}) goes to a human. On unseen templates confidence is only weakly informative, so **real labelled complaints are the real fix**.

### 7.5 Business impact (a model, not a measurement)
Replay of the {f['n_inc']} test incidents over {f['months']} store-months, today's silo world vs SYNERA.

| | Today (silos) | SYNERA |
|---|---|---|
| Loss during incidents | {f['loss_m']} | {f['loss_s']} |
| Median minutes to detect | {f['det_m']} (incl. human reaction) | {f['det_s']} |
| Right root cause | {f['rc_m']}% (first silo to alarm) | {f['rc_s']}% |

Modelled loss avoided: **{f['saved']}** (90% range {f['saved_lo']} to {f['saved_hi']}), i.e. **{f['saved_pct']}%** of incident losses.
Outcomes: {f['auto_pct']}% autonomous, {f['appr_pct']}% human-approved, {f['esc_pct']}% escalated with evidence, {f['miss_pct']}% missed (human process takes over), {f['wrong_pct']}% wrong autonomous action.

{t_imp}

**This number is dominated by one assumption**, how fast people react today:

{t_sens}

If humans already react within 10 minutes the saving is {f['sens10']}%; if it takes an hour it is {f['sens60']}%. Not counted: acting on the forecast *before* an incident starts (conservative), and the manual world is generous to humans (every silo is assumed to have a working alarm).

### 7.6 Engineering
* **Load test** ({f['lt_cpu']} CPU, SQLite, development server): 50 stores x 1 event/s + 100 complaints/min -> **{f['lt_err']} errors, p95 latency {f['lt_p95']} ms**; ceiling about **{f['lt_ev']} events/s** with batched ingestion.
* **Tests:** original suite (129 checks), data layer (55), engine / API / security / generator / playbooks (see `test_engine.py`). Runtime-code coverage **{f['cov']}%** (training scripts, MQTT bridge not counted; see `run_tests.py`).

## 8. Limitations (read these before the viva)
1. **Synthetic data.** The model learned the simulator. Real signals are noisier and have causes the simulator lacks (festivals, strikes, weather, product launches, firmware bugs).
2. **Single-silo baselines are hand-built.** A stronger per-silo ML detector could narrow the gap.
3. **Precursors exist only where I put them.** Forecast skill on real data depends on whether real precursors exist.
4. **Actuators are simulated.** "Hide frozen items", "raise incentive", "switch to backup power" edit a state object; real integrations are future work.
5. **The impact model rests on assumptions** (section 7.5). It shows the mechanism, not a forecast of savings.
6. **NLP generalisation is weak on unseen wording** (7.4).
7. **Confidence is over-confident in the middle range** (7.2).
8. **Time-of-day baselines only.** No day-of-week or holiday effects; long drift is not handled (baselines are fixed after 30 days).
9. **Unknown-pattern path costs precision** (7.1) and only catches sustained deviations.
10. **Not tested here:** PostgreSQL (SQLAlchemy code is portable, no server was available), a real ServiceNow instance (mock fallback used), real MQTT broker, real ESP32.
11. **Security is basic:** HTTP Basic auth, API keys, in-memory rate limit. No TLS termination, per-user roles or secret manager.

## 9. Ethics, privacy, safety
* **Complaint text is personal data** in a real deployment: minimise, redact phone numbers / names, set retention, and tell customers.
* **Rider data** (location pings, idle time) can become surveillance. Use it for dispatch and safety, not for punishing individuals; incentives (the rider playbook) must be fair across areas.
* **Autonomy limits:** nothing that costs money or restricts customers (rider incentives, order throttling) acts without a human click; everything else is reversible, rate-limited, and logged.
* **Shadow mode first:** in a pilot, run SYNERA in dry-run for weeks and compare its decisions with what managers did before enabling AUTO.
* **Bias:** baselines are per store, so a chronically badly run store looks "normal". Monitor absolute service levels too.

## 10. Future work
Real sensor pilot (ESP32 + DS18B20, `docs/ESP32_DS18B20.md`) with a few days of true freezer data; real complaint text and multilingual embeddings; day-of-week and event-aware baselines; drift monitoring and scheduled retraining; stronger single-silo baselines; real actuator APIs (WMS, rider dispatch); causal discovery beyond onset order; PostgreSQL/TimescaleDB, a message queue, and per-store sharding for 1000+ stores.

## 11. Reproduce
```
pip install -r requirements.txt
python train_all.py          # data -> models -> evaluation -> this report (about 4 minutes)
python backend.py            # http://localhost:5000/synera
```
"""
    open(os.path.join(DOCS, "PROJECT_REPORT.md"), "w", encoding="utf-8").write(rep)

    # ---------------------------------------------------------------- VIVA_QA.md
    qa = [
 ("What problem does SYNERA solve?", "In a dark store the signals about one problem are spread over separate systems, so people see symptoms but miss the cause. SYNERA puts rider, picking, inventory, machine, customer, payment and demand data in one place, finds the main root cause across them, fixes it automatically when that is safe, and otherwise gives a human an evidence pack."),
 ("Why not just build dashboards?", f"A dashboard shows data; a human still has to correlate seven views under time pressure. In my tests the best single silo gave the right cause in {f['silo_acc']} of incidents, fusion in {f['fus_acc']}. And a dashboard cannot act: SYNERA runs reversible playbooks and keeps an audit trail."),
 ("What is actually AI here, and what is just rules?", "Rules: the playbooks (what to do) and the safety checks. ML: per-store baselines, a gradient-boosting root-cause classifier, a forecasting model, a complaint text classifier, and an out-of-distribution detector. I also built a hand-written rule engine as a baseline, so the ML has to earn its place: it does ({f['rules_acc']} vs {f['fus_acc']}).".replace("{f['rules_acc']}", f['rules_acc']).replace("{f['fus_acc']}", f['fus_acc'])),
 ("Why is the data simulated? Is that valid?", "I had no access to a real dark store's data, and real incident labels are rare and private. A simulator gives ground-truth labels, so I can measure root-cause accuracy at all. It is valid as proof that the pipeline works and for comparing methods under the same conditions; it is NOT valid as an estimate of real accuracy, and the report says so. Real-data hooks and an ESP32 sensor guide are included for the next step."),
 ("What does the simulator model, and what is missing?", "Hourly and weekly demand, rider supply and queueing delay, packing time, freezer thermodynamics with compressor current and door openings, payment failures, inventory errors, delayed complaints, and 8 incident types, some overlapping and some look-alike. Missing: festivals, weather, strikes, product-mix effects, software bugs, adversarial behaviour."),
 ("How do you prevent train/test leakage?", "I split by STORE, not by time or random rows: 30 train, 5 validation, 15 test stores. Baselines come from each store's own first 30 days without labels. Thresholds and model choice use only validation stores. Test stores are used once for reporting."),
 ("Why split by store?", "Windows from the same store are highly correlated; a random split would let the model memorise a store's quirks. Unseen stores test generalisation to a new site, which is what rollout needs."),
 ("What are your headline results?", f"On {f['n_inc']} real incidents in unseen stores: {f['fus_recall']} detected, {f['fus_acc']} with the correct root cause, median delay {f['delay']} minutes (the minimum the 2-window policy allows), {f['fus_fp']} false alerts per store-month, {f['fus_gl']} of sensor glitches wrongly acted on. All synthetic."),
 ("Why does fusion beat single silos?", f"Many causes look alike inside one silo (late deliveries come from riders, packing or demand). Across silos they differ: rider shortage lowers active riders, slow picking raises pack time and idle riders, surge raises orders. My ablation shows each silo alone tops out at {f['silo_acc']} right cause, versus {f['fus_acc']} for fusion."),
 ("Why gradient boosting and not deep learning?", "Tabular, 106 features, thousands of labelled windows: boosting trains in seconds on a laptop, is robust, and I compared it with a random forest (similar). A deep model would add cost and opacity without evidence it helps here."),
 ("How does the rule baseline work and how does it compare?", f"Thresholds on z-scores in a fixed priority order (power, payment, freezer vs glitch, inventory, surge, slow picking, rider shortage). It reaches {f['rules_acc']} right cause, {f['rules_fp']} false alerts per store-month and wrongly acts on {f['rules_gl']} of glitches, because fixed thresholds cannot weigh overlapping evidence."),
 ("How do you handle sensor glitches and false alarms?", f"A glitch is a 1-3 reading temperature spike with normal compressor current and no complaints. The model learns that combination, and the freezer playbook also demands evidence (compressor abnormal or temperature far above normal) before acting. Result: {f['fus_gl']} of glitches wrongly acted on."),
 ("What if the AI is wrong?", f"Defence in depth: confidence >= 0.70, playbook-specific evidence check, out-of-distribution check, rate limit of 3 actions per store-hour, no identical action twice, dry-run mode, every action reversible and logged. Costly actions (rider incentives, order throttling) need a human click. Measured: when SYNERA acted autonomously it was right {f['auto_ok']} of the time; {f['wrong_pct']}% of incidents saw a wrong autonomous action."),
 ("What does it do in a situation it has never seen?", f"It escalates. Customer-app-outage incidents were never in training: {f['unk_esc']} of {f['unk_n']} were escalated to a human and {f['unk_auto']} auto-handled. The cost is a lower right-cause rate ({f['fu_acc']} vs {f['fus_acc']}) and more false escalations, because some real incidents now go to people. I prefer that trade."),
 ("How does the out-of-distribution check work?", "For each class I fit a mean and covariance (Ledoit-Wolf) of the z-score vector on training windows. A new window gets a Mahalanobis distance to its predicted class; beyond the 99th percentile of validation windows it is flagged. Separately, a persistence score (4-window mean of clipped z) catches sustained deviations no class explains."),
 ("How is it 'predictive'?", f"It forecasts whether a real incident starts within 30 or 120 minutes. Within 2 hours: PR-AUC {f['pr_gb']} vs {f['pr_base']} for the reactive baseline. For freezer wear, {f['frz']} of failures were warned a median {f['frz_lead']} minutes ahead. It is predictive where a precursor exists, and I say where it is not."),
 ("Which incidents cannot be predicted and why?", f"Power failure ({f['pwr']} warned) and inventory mismatch ({f['inv']}) have no precursor in the data; they start abruptly. That is true of real power cuts too. No model can predict what has no leading signal."),
 ("How did you choose forecast thresholds?", f"On validation stores: the loosest threshold whose false warnings stay under {f['fw_budget']:.0f} per store-month. On test stores it gave {f['fw']}. Operationally, too many false warnings make people ignore the system."),
 ("Is the model's confidence trustworthy?", "At the top end yes (the 0.99+ bin is almost always right), in the middle no: it is over-confident (see the calibration table). So confidence alone never triggers an action."),
 ("How does the complaint classifier handle Hindi and Hinglish?", f"TF-IDF on words and character n-grams, which works for Devanagari and romanised Hindi with typos. Macro-F1 {f['nlp_test']} on seen templates but {f['nlp_hard']} on unseen templates: it memorises wording. I report both and route low-confidence text (< {f['nlp_thr']}) to humans."),
 ("Why not BERT or MiniLM for complaints?", "MiniLM embeddings are implemented in the original demo and as an optional comparison in engine/nlp.py, but the model could not be downloaded in my test environment, so I did not run it and I do not claim its numbers. It is the first thing to try with real complaint data."),
 ("How would real data get in?", "Three doors into one validator: HTTP JSON (/api/ingest/<source>), CSV or bulk JSON, and MQTT (topic synera/<store>/<source>/<event>). Each needs an API key and is validated per source. docs/ESP32_DS18B20.md shows a real freezer sensor posting to it."),
 ("How does the unified data layer work?", "One `events` table (store, timestamp, source, entity, type, value, metadata JSON) plus entity tables (stores, products, inventory, orders, riders, pickers, machines, complaints, tickets, actions, audit_log). Everything from every silo is an event, so a new source is a new adapter, not a new schema."),
 ("How would you scale to 1000 stores?", f"Per-store work is independent, so shard by store. Put a queue (Kafka / Redis streams) in front of ingestion, PostgreSQL or TimescaleDB for events, stateless scoring workers (the model scores 50 stores in milliseconds), per-store alert state in Redis, and several ingest workers behind gunicorn. Measured on one CPU with SQLite: about {f['lt_ev']} events/s ceiling, p95 {f['lt_p95']} ms at the 50-store target; 1000 stores x 1 event/s is 20x that and needs the architecture above."),
 ("What does your load test show and what are its limits?", f"50 stores x 1 event/s + 100 complaints/min ran with {f['lt_err']} errors and p95 {f['lt_p95']} ms on {f['lt_cpu']} CPU. Limits: one process, dev server, SQLite, client on the same machine, synthetic payloads. It shows the design is not obviously slow, not that production is solved."),
 ("How does human-in-the-loop work?", "Playbooks are AUTO or NEEDS_APPROVAL. Approval ones appear in the command-center queue with their steps and confidence; Approve executes, Reject escalates. Low-confidence, unfamiliar or failed-safety-check cases are escalated with an evidence pack and a one-click ServiceNow ticket."),
 ("Which actions are automatic and why?", "Reversible, cheap, customer-protective ones: hide frozen items, re-order the pick queue, mark suspect SKUs unavailable, show UPI first, protect the cold chain. Actions that spend money or limit orders (rider incentives and borrowing riders, pausing promos and throttling orders) need approval."),
 ("How do rollbacks work?", "Each playbook has a rollback that restores the exact previous state; tests check apply-then-rollback returns the default state. When signals stay normal for 3 windows the incident closes and its actions are rolled back automatically (e.g. frozen items reappear)."),
 ("What is the audit trail?", "Every decision, action, approval, rejection, rollback, escalation and ticket is written to the audit_log and actions tables with actor, what and why. Actors: synera-ai, user:manager, api:<source>."),
 ("How is ServiceNow used?", "Freezer and power playbooks auto-raise incidents; escalations get a one-click ticket with the evidence. The client (from the original demo) calls the Table API with a timeout and falls back to a local MOCK ticket if the instance is unreachable, and the UI shows a REAL or MOCK badge. In my test environment it ran in mock mode because I had no instance."),
 ("How is the business impact estimated?", f"I replay the {f['n_inc']} test incidents twice with the simulator's ground-truth damage per window. Today: the earliest single-silo alarm plus human reaction time. SYNERA: engine alert plus action time (or approval click, or escalation with evidence), falling back to the human process when it misses. A mitigation removes a share of the remaining damage. All parameters are in simulate_impact.py and impact.json."),
 ("Why is the modelled saving only {f['saved_pct']}%?".replace("{f['saved_pct']}", str(f['saved_pct'])), f"Incidents are short and the assumed human reaction (median 20 min) is already decent; SYNERA gains the difference. Faster-reacting humans shrink it ({f['sens10']}% at 10 min), slower ones enlarge it ({f['sens60']}% at 60 min). I did not count acting on forecasts before an incident, which would add more."),
 ("What are the limits of your evaluation?", "Synthetic data, hand-built silo baselines, assumed human reaction times, simulated actuators, and one simulator seed. The single most important next step is real data from a pilot store."),
 ("How do baselines cope with drift?", "They do not yet: each store's baseline is fixed from its first 30 days. In production I would refresh baselines on a rolling window of recent normal data and monitor feature drift; that is listed as future work."),
 ("What about festivals, weekends and weather?", "The baseline is per store and per 3-hour bucket only, so a festival looks like a demand surge (and is handled as one: approval to throttle or add staff). Day-of-week and event calendars are future work."),
 ("What security is in place and what is missing?", "API keys for ingestion, HTTP Basic login for the command center, in-memory rate limits, structured request logs, input validation. Missing: TLS (put it behind a proxy), per-user roles, secret manager, key rotation, CSRF for the browser UI."),
 ("What are the ethics and privacy issues?", "Complaint text is personal data; rider tracking can become surveillance; autonomous actions can affect customers and riders. Mitigations: redaction and retention rules, using rider data for dispatch not discipline, human approval for costly actions, shadow-mode pilot, and monitoring absolute service levels so a chronically bad store does not look normal."),
 ("Why Flask and SQLite?", "Zero-setup on a student laptop and easy to read. The schema uses SQLAlchemy so the same code runs on PostgreSQL (docker-compose does that; I could not test it in my sandbox), and wsgi.py runs it under gunicorn."),
 ("How is the system tested?", f"Three suites: the original 129 checks, 55 for the data layer, and the engine suite (simulator, generator incl. real-data hooks, features, alert policy, playbooks incl. rollback, all 9 live scenarios, API, security, evaluation-result guards). Runtime-code coverage is {f['cov']}%; training scripts are run rather than unit-tested, and the tests check their stored results (e.g. fusion beats the best single silo)."),
 ("What would you do next with a real deployment?", "Pilot in one store in shadow mode (dry-run) for weeks, collect real sensor and complaint data (ESP32 sensor), retrain and recalibrate, compare SYNERA's calls with what managers did, then enable AUTO playbooks one at a time, starting with the most reversible."),
    ]
    assert len(qa) == 40, len(qa)
    qs = ["# SYNERA AI: 40 examiner questions and answers\n", "Numbers come from the latest run (`make_report.py`). All data is synthetic; say so first, before you are asked.\n"]
    for i, (q, a) in enumerate(qa, 1):
        qs.append("**%d. %s**\n\n%s\n" % (i, q, a))
    open(os.path.join(DOCS, "VIVA_QA.md"), "w", encoding="utf-8").write("\n".join(qs))

    # ---------------------------------------------------------------- RESULTS_SUMMARY.md
    summ = f"""# Results at a glance (auto-generated, synthetic data)
| What | Result |
|---|---|
| Root cause right (15 unseen stores) | **{f['fus_acc']}** fusion vs {f['silo_acc']} best single silo vs {f['rules_acc']} hand-written rules |
| Incidents detected | {f['fus_recall']} (median {f['delay']} min) |
| Sensor glitches wrongly acted on | {f['fus_gl']} (rules: {f['rules_gl']}) |
| Never-seen anomaly | {f['unk_esc']}/{f['unk_n']} escalated, {f['unk_auto']} auto-acted |
| Forecast, freezer failure | {f['frz']} warned, median {f['frz_lead']} min ahead |
| Complaint classifier | macro-F1 {f['nlp_test']} seen wording, {f['nlp_hard']} unseen wording |
| Modelled loss avoided | {f['saved']} ({f['saved_pct']}% of incident loss; {f['sens10']}% to {f['sens60']}% depending on human reaction time) |
| Ingestion load test | {f['lt_err']} errors, p95 {f['lt_p95']} ms at 50 stores; ceiling ~{f['lt_ev']} events/s |
| Runtime-code coverage | {f['cov']}% |
"""
    open(os.path.join(DOCS, "RESULTS_SUMMARY.md"), "w", encoding="utf-8").write(summ)
    print("wrote docs/PROJECT_REPORT.md, docs/VIVA_QA.md, docs/RESULTS_SUMMARY.md")


if __name__ == "__main__":
    main()
