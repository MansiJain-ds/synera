# SYNERA AI: project report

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
| Item | Value |
|---|---|
| Stores / cities | 50 / 10 |
| Days simulated | 180 (17280 windows of 15 min per store) |
| SKUs / riders | 540 / 320 |
| Incidents (labelled ground truth) | 2275 |
| Orders represented (window counts) | 5,740,238 |
| Complaints with text | 125,238 |
| 5-minute sensor readings | 2,592,000 |
| Overlapping-incident windows | 931 |
| Real data used in reported results | none (all synthetic) |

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
* **Forecast:** gradient boosting on level and 3-window / 8-window trends, labels "a real incident starts within 30 / 120 minutes". Threshold chosen on validation stores so false warnings stay under 3 per store-month.
* **Complaints:** TF-IDF (word + character n-grams) classifiers, English / Hindi (Devanagari) / Hinglish, with a confidence floor of 0.6 below which a human reviews the text.
* **Evaluation protocol:** 50 stores split **by store**: 30 train, 5 validation, 15 test. Nothing from the 15 test stores is used for fitting, thresholds or model choice.

## 7. Results

### 7.1 Root cause on 487 real incidents in 15 unseen stores
| Method | Incidents detected | Detected AND right cause | Median delay (min) | False alerts / store-month | Glitches wrongly acted on |
|---|---|---|---|---|---|
| rules | 76.6% | 70.8% | 15.0 | 8.39 | 68.4% |
| causal | 87.5% | 52.8% | 15.0 | 18.63 | 64.5% |
| silo_sensors | 26.1% | 22.8% | 15.0 | 2.32 | 65.8% |
| silo_complaints | 8.4% | 0.2% | 60.0 | 0.0 | 0.0% |
| silo_rider_app | 36.3% | 18.9% | 15.0 | 3.24 | 1.3% |
| silo_warehouse | 42.5% | 26.3% | 15.0 | 0.72 | 0.0% |
| silo_payments | 10.5% | 9.9% | -15.0 | 0.4 | 0.0% |
| random_forest_fusion | 90.1% | 89.5% | 15.0 | 0.13 | 0.0% |
| hgb_fusion | 90.1% | 89.5% | 15.0 | 0.09 | 0.0% |
| hgb_fusion_plus_unknown_escalation | 89.5% | 84.2% | 15.0 | 0.47 | 0.0% |
| sensors_only | 25.7% | 23.2% | 15.0 | 0.01 | 0.0% |
| complaints_only | 46.2% | 35.3% | 75.0 | 7.21 | 0.0% |
| rider_app_only | 55.9% | 47.4% | 15.0 | 0.97 | 0.0% |
| warehouse_only | 51.1% | 36.3% | 15.0 | 0.01 | 0.0% |
| payments_only | 12.9% | 12.3% | 15.0 | 0.09 | 0.0% |

* Fusion (`hgb_fusion`) detects **90.1%** of incidents and names the right cause in **89.5%**; the best single silo (`rider_app_only`, even with its own trained model) manages **47.4%** right cause. Hand-written rules: **70.8%**.
* Rules wrongly act on **68.4%** of sensor glitches; fusion on **0.0%**.
* Median detection delay is 15.0 minutes, which is the minimum possible: the policy needs 2 abnormal windows of 15 minutes.
* Adding the unknown-pattern path (`hgb_fusion_plus_unknown_escalation`, the deployed configuration) changes right-cause to **84.2%** and false alerts to 0.47 per store-month. That is a deliberate trade: some real incidents are now escalated to a human instead of auto-handled.
* Window-level macro-F1 over the 8 incident classes is high because the simulated signatures are clean. Do not quote it as real-world accuracy.

Per incident type (fusion model):

| Incident type | Incidents | Detected | Right cause | Median delay (min) |
|---|---|---|---|---|
| demand_surge | 75 | 92.0% | 89.3% | 15.0 |
| freezer_failure | 82 | 92.7% | 92.7% | 15.0 |
| inventory_mismatch | 81 | 85.2% | 85.2% | 15.0 |
| payment_gateway | 51 | 94.1% | 94.1% | 15.0 |
| power_failure | 42 | 88.1% | 88.1% | 15.0 |
| rider_shortage | 90 | 90.0% | 90.0% | 15.0 |
| slow_picking | 66 | 89.4% | 87.9% | 15.0 |

![ablation](../evaluation/rc_ablation.png)
![confusion](../evaluation/rc_confusion_matrix.png)

### 7.2 Safe handling of the unfamiliar
Incidents of a type never seen in training (a customer-app outage): **30 of 30 escalated to a human, 0 acted on automatically.**
Of 436 detected real incidents, 408 went to autonomous playbooks (right cause in **99.5%** of those) and 28 were escalated.

Calibration (model confidence vs actual accuracy on predicted incidents):

| Confidence bin | Predictions | Mean confidence | Actual accuracy |
|---|---|---|---|
| 0.50-0.55 | 14 | 0.521 | 0.429 |
| 0.55-0.60 | 20 | 0.575 | 0.4 |
| 0.60-0.65 | 19 | 0.62 | 0.316 |
| 0.65-0.70 | 27 | 0.678 | 0.481 |
| 0.70-0.75 | 21 | 0.722 | 0.524 |
| 0.75-0.80 | 33 | 0.778 | 0.424 |
| 0.80-0.85 | 33 | 0.827 | 0.394 |
| 0.85-0.90 | 33 | 0.879 | 0.758 |
| 0.90-0.95 | 59 | 0.927 | 0.661 |
| 0.95-1.00 | 5437 | 0.999 | 0.986 |

Mid-range confidence is **over-confident** (a 0.8 prediction is right far less than 80% of the time), which is why autonomous action requires confidence >= 0.70 *and* a playbook-specific evidence check *and* the OOD check, not confidence alone.

### 7.3 Forecasting
| Forecast model (within 2 h) | ROC-AUC | PR-AUC | Recall at 5% false positives |
|---|---|---|---|
| reactive_baseline(worst domain score) | 0.6139 | 0.0263 | 0.1249 |
| logistic_regression | 0.6621 | 0.1732 | 0.2869 |
| gradient_boosting | 0.6748 | 0.2784 | 0.3543 |

| Incident type | Incidents | Warned before it started | Median lead (min) |
|---|---|---|---|
| demand_surge | 75 | 19% | 30.0 |
| freezer_failure | 82 | 94% | 90.0 |
| inventory_mismatch | 81 | 7% | 112.5 |
| payment_gateway | 51 | 96% | 45.0 |
| power_failure | 42 | 5% | 97.5 |
| rider_shortage | 90 | 30% | 30.0 |
| slow_picking | 65 | 92% | 45.0 |

* Within 2 hours the forecast reaches PR-AUC 0.2784 against 0.0263 for the reactive baseline (ROC-AUC 0.6748 vs 0.6139).
* It works where the simulator has a precursor: freezer wear (94% warned, median 90.0 minutes ahead), payment latency creep (96%), slow picking (92%).
* It does **not** work where there is no precursor: power failure (5%), inventory mismatch (7%). This is a property of those events, and the same would hold in reality.
* False warnings: 3.48 per store-month (budget 3).
* The engine's alert came at or before the first customer-complaint signal in 83% of incidents (median 30.0 minutes earlier).

### 7.4 Complaint classifier (tfidf_word_char+logreg)
| Model | Test macro-F1 (seen templates) | Unseen-template macro-F1 |
|---|---|---|
| tfidf_word+logreg | 0.9574 | 0.3376 |
| tfidf_char+logreg | 0.9158 | 0.4092 |
| tfidf_word_char+logreg | 0.9609 | 0.3957 |
| tfidf_word_char+linear_svm | 0.9673 | 0.4341 |
| tfidf_char+complement_nb | 0.9009 | 0.3711 |
| multilingual_minilm+logreg(optional) | not run: No module named 'sentence_transformers' |  |

| Language | Test accuracy | Unseen-template accuracy |
|---|---|---|
| en | 0.9564 | 0.4063 |
| hi | 0.9502 | 0.4769 |
| hinglish | 0.9687 | 0.3842 |

* On sentences whose templates were seen in training the macro-F1 is 0.9609; on templates it never saw it falls to **0.3957**. TF-IDF models memorise wording. The text is synthetic with 3% deliberate label noise, so ~97% is the ceiling on seen templates.
* The multilingual MiniLM comparison could not run in the sandbox (model not available offline). It is implemented and will run if `sentence-transformers` is installed (`pip install -r requirements-optional.txt`, then `python -m engine.nlp`).
* Low-confidence text (below 0.6) goes to a human. On unseen templates confidence is only weakly informative, so **real labelled complaints are the real fix**.

### 7.5 Business impact (a model, not a measurement)
Replay of the 487 test incidents over 75.0 store-months, today's silo world vs SYNERA.

| | Today (silos) | SYNERA |
|---|---|---|
| Loss during incidents | Rs 1,796,182 | Rs 1,642,592 |
| Median minutes to detect | 35.0 (incl. human reaction) | 15.0 |
| Right root cause | 74.7% (first silo to alarm) | 84.2% |

Modelled loss avoided: **Rs 153,591** (90% range Rs 123,691 to Rs 189,698), i.e. **8.6%** of incident losses.
Outcomes: 53.8% autonomous, 29.6% human-approved, 5.7% escalated with evidence, 10.5% missed (human process takes over), 0.4% wrong autonomous action.

| Type | Incidents | Loss today | Loss with SYNERA | Saved | Auto | Approval | Escalated | Missed |
|---|---|---|---|---|---|---|---|---|
| freezer_failure | 82 | Rs 511,172 | Rs 419,819 | Rs 91,354 | 66% | 0% | 27% | 7% |
| rider_shortage | 90 | Rs 222,710 | Rs 210,627 | Rs 12,083 | 0% | 89% | 0% | 11% |
| slow_picking | 66 | Rs 63,751 | Rs 61,141 | Rs 2,611 | 86% | 0% | 2% | 11% |
| inventory_mismatch | 81 | Rs 136,004 | Rs 132,494 | Rs 3,510 | 85% | 0% | 0% | 15% |
| payment_gateway | 51 | Rs 175,987 | Rs 193,051 | Rs -17,064 | 90% | 0% | 2% | 8% |
| power_failure | 42 | Rs 250,254 | Rs 240,454 | Rs 9,799 | 86% | 0% | 2% | 12% |
| demand_surge | 75 | Rs 436,304 | Rs 385,006 | Rs 51,298 | 0% | 85% | 4% | 9% |

**This number is dominated by one assumption**, how fast people react today:

| Human reaction time (median, min) | Loss avoided | % of today's loss |
|---|---|---|
| 10 | Rs 46,717 | 2.8% |
| 20 | Rs 158,169 | 8.8% |
| 40 | Rs 489,370 | 22.9% |
| 60 | Rs 838,365 | 33.7% |

If humans already react within 10 minutes the saving is 2.8%; if it takes an hour it is 33.7%. Not counted: acting on the forecast *before* an incident starts (conservative), and the manual world is generous to humans (every silo is assumed to have a working alarm).

### 7.6 Engineering
* **Load test** (1 CPU, SQLite, development server): 50 stores x 1 event/s + 100 complaints/min -> **0 errors, p95 latency 6.4 ms**; ceiling about **16102 events/s** with batched ingestion.
* **Tests:** original suite (129 checks), data layer (55), engine / API / security / generator / playbooks (see `test_engine.py`). Runtime-code coverage **95.4%** (training scripts, MQTT bridge not counted; see `run_tests.py`).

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
