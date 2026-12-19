# SYNERA AI: 40 examiner questions and answers

Numbers come from the latest run (`make_report.py`). All data is synthetic; say so first, before you are asked.

**1. What problem does SYNERA solve?**

In a dark store the signals about one problem are spread over separate systems, so people see symptoms but miss the cause. SYNERA puts rider, picking, inventory, machine, customer, payment and demand data in one place, finds the main root cause across them, fixes it automatically when that is safe, and otherwise gives a human an evidence pack.

**2. Why not just build dashboards?**

A dashboard shows data; a human still has to correlate seven views under time pressure. In my tests the best single silo gave the right cause in 47.4% of incidents, fusion in 89.5%. And a dashboard cannot act: SYNERA runs reversible playbooks and keeps an audit trail.

**3. What is actually AI here, and what is just rules?**

Rules: the playbooks (what to do) and the safety checks. ML: per-store baselines, a gradient-boosting root-cause classifier, a forecasting model, a complaint text classifier, and an out-of-distribution detector. I also built a hand-written rule engine as a baseline, so the ML has to earn its place: it does (70.8% vs 89.5%).

**4. Why is the data simulated? Is that valid?**

I had no access to a real dark store's data, and real incident labels are rare and private. A simulator gives ground-truth labels, so I can measure root-cause accuracy at all. It is valid as proof that the pipeline works and for comparing methods under the same conditions; it is NOT valid as an estimate of real accuracy, and the report says so. Real-data hooks and an ESP32 sensor guide are included for the next step.

**5. What does the simulator model, and what is missing?**

Hourly and weekly demand, rider supply and queueing delay, packing time, freezer thermodynamics with compressor current and door openings, payment failures, inventory errors, delayed complaints, and 8 incident types, some overlapping and some look-alike. Missing: festivals, weather, strikes, product-mix effects, software bugs, adversarial behaviour.

**6. How do you prevent train/test leakage?**

I split by STORE, not by time or random rows: 30 train, 5 validation, 15 test stores. Baselines come from each store's own first 30 days without labels. Thresholds and model choice use only validation stores. Test stores are used once for reporting.

**7. Why split by store?**

Windows from the same store are highly correlated; a random split would let the model memorise a store's quirks. Unseen stores test generalisation to a new site, which is what rollout needs.

**8. What are your headline results?**

On 487 real incidents in unseen stores: 90.1% detected, 89.5% with the correct root cause, median delay 15.0 minutes (the minimum the 2-window policy allows), 0.09 false alerts per store-month, 0.0% of sensor glitches wrongly acted on. All synthetic.

**9. Why does fusion beat single silos?**

Many causes look alike inside one silo (late deliveries come from riders, packing or demand). Across silos they differ: rider shortage lowers active riders, slow picking raises pack time and idle riders, surge raises orders. My ablation shows each silo alone tops out at 47.4% right cause, versus 89.5% for fusion.

**10. Why gradient boosting and not deep learning?**

Tabular, 106 features, thousands of labelled windows: boosting trains in seconds on a laptop, is robust, and I compared it with a random forest (similar). A deep model would add cost and opacity without evidence it helps here.

**11. How does the rule baseline work and how does it compare?**

Thresholds on z-scores in a fixed priority order (power, payment, freezer vs glitch, inventory, surge, slow picking, rider shortage). It reaches 70.8% right cause, 8.39 false alerts per store-month and wrongly acts on 68.4% of glitches, because fixed thresholds cannot weigh overlapping evidence.

**12. How do you handle sensor glitches and false alarms?**

A glitch is a 1-3 reading temperature spike with normal compressor current and no complaints. The model learns that combination, and the freezer playbook also demands evidence (compressor abnormal or temperature far above normal) before acting. Result: 0.0% of glitches wrongly acted on.

**13. What if the AI is wrong?**

Defence in depth: confidence >= 0.70, playbook-specific evidence check, out-of-distribution check, rate limit of 3 actions per store-hour, no identical action twice, dry-run mode, every action reversible and logged. Costly actions (rider incentives, order throttling) need a human click. Measured: when SYNERA acted autonomously it was right 99.5% of the time; 0.4% of incidents saw a wrong autonomous action.

**14. What does it do in a situation it has never seen?**

It escalates. Customer-app-outage incidents were never in training: 30 of 30 were escalated to a human and 0 auto-handled. The cost is a lower right-cause rate (84.2% vs 89.5%) and more false escalations, because some real incidents now go to people. I prefer that trade.

**15. How does the out-of-distribution check work?**

For each class I fit a mean and covariance (Ledoit-Wolf) of the z-score vector on training windows. A new window gets a Mahalanobis distance to its predicted class; beyond the 99th percentile of validation windows it is flagged. Separately, a persistence score (4-window mean of clipped z) catches sustained deviations no class explains.

**16. How is it 'predictive'?**

It forecasts whether a real incident starts within 30 or 120 minutes. Within 2 hours: PR-AUC 0.2784 vs 0.0263 for the reactive baseline. For freezer wear, 94% of failures were warned a median 90.0 minutes ahead. It is predictive where a precursor exists, and I say where it is not.

**17. Which incidents cannot be predicted and why?**

Power failure (5% warned) and inventory mismatch (7%) have no precursor in the data; they start abruptly. That is true of real power cuts too. No model can predict what has no leading signal.

**18. How did you choose forecast thresholds?**

On validation stores: the loosest threshold whose false warnings stay under 3 per store-month. On test stores it gave 3.48. Operationally, too many false warnings make people ignore the system.

**19. Is the model's confidence trustworthy?**

At the top end yes (the 0.99+ bin is almost always right), in the middle no: it is over-confident (see the calibration table). So confidence alone never triggers an action.

**20. How does the complaint classifier handle Hindi and Hinglish?**

TF-IDF on words and character n-grams, which works for Devanagari and romanised Hindi with typos. Macro-F1 0.9609 on seen templates but 0.3957 on unseen templates: it memorises wording. I report both and route low-confidence text (< 0.6) to humans.

**21. Why not BERT or MiniLM for complaints?**

MiniLM embeddings are implemented in the original demo and as an optional comparison in engine/nlp.py, but the model could not be downloaded in my test environment, so I did not run it and I do not claim its numbers. It is the first thing to try with real complaint data.

**22. How would real data get in?**

Three doors into one validator: HTTP JSON (/api/ingest/<source>), CSV or bulk JSON, and MQTT (topic synera/<store>/<source>/<event>). Each needs an API key and is validated per source. docs/ESP32_DS18B20.md shows a real freezer sensor posting to it.

**23. How does the unified data layer work?**

One `events` table (store, timestamp, source, entity, type, value, metadata JSON) plus entity tables (stores, products, inventory, orders, riders, pickers, machines, complaints, tickets, actions, audit_log). Everything from every silo is an event, so a new source is a new adapter, not a new schema.

**24. How would you scale to 1000 stores?**

Per-store work is independent, so shard by store. Put a queue (Kafka / Redis streams) in front of ingestion, PostgreSQL or TimescaleDB for events, stateless scoring workers (the model scores 50 stores in milliseconds), per-store alert state in Redis, and several ingest workers behind gunicorn. Measured on one CPU with SQLite: about 16102 events/s ceiling, p95 6.4 ms at the 50-store target; 1000 stores x 1 event/s is 20x that and needs the architecture above.

**25. What does your load test show and what are its limits?**

50 stores x 1 event/s + 100 complaints/min ran with 0 errors and p95 6.4 ms on 1 CPU. Limits: one process, dev server, SQLite, client on the same machine, synthetic payloads. It shows the design is not obviously slow, not that production is solved.

**26. How does human-in-the-loop work?**

Playbooks are AUTO or NEEDS_APPROVAL. Approval ones appear in the command-center queue with their steps and confidence; Approve executes, Reject escalates. Low-confidence, unfamiliar or failed-safety-check cases are escalated with an evidence pack and a one-click ServiceNow ticket.

**27. Which actions are automatic and why?**

Reversible, cheap, customer-protective ones: hide frozen items, re-order the pick queue, mark suspect SKUs unavailable, show UPI first, protect the cold chain. Actions that spend money or limit orders (rider incentives and borrowing riders, pausing promos and throttling orders) need approval.

**28. How do rollbacks work?**

Each playbook has a rollback that restores the exact previous state; tests check apply-then-rollback returns the default state. When signals stay normal for 3 windows the incident closes and its actions are rolled back automatically (e.g. frozen items reappear).

**29. What is the audit trail?**

Every decision, action, approval, rejection, rollback, escalation and ticket is written to the audit_log and actions tables with actor, what and why. Actors: synera-ai, user:manager, api:<source>.

**30. How is ServiceNow used?**

Freezer and power playbooks auto-raise incidents; escalations get a one-click ticket with the evidence. The client (from the original demo) calls the Table API with a timeout and falls back to a local MOCK ticket if the instance is unreachable, and the UI shows a REAL or MOCK badge. In my test environment it ran in mock mode because I had no instance.

**31. How is the business impact estimated?**

I replay the 487 test incidents twice with the simulator's ground-truth damage per window. Today: the earliest single-silo alarm plus human reaction time. SYNERA: engine alert plus action time (or approval click, or escalation with evidence), falling back to the human process when it misses. A mitigation removes a share of the remaining damage. All parameters are in simulate_impact.py and impact.json.

**32. Why is the modelled saving only 8.6%?**

Incidents are short and the assumed human reaction (median 20 min) is already decent; SYNERA gains the difference. Faster-reacting humans shrink it (2.8% at 10 min), slower ones enlarge it (33.7% at 60 min). I did not count acting on forecasts before an incident, which would add more.

**33. What are the limits of your evaluation?**

Synthetic data, hand-built silo baselines, assumed human reaction times, simulated actuators, and one simulator seed. The single most important next step is real data from a pilot store.

**34. How do baselines cope with drift?**

They do not yet: each store's baseline is fixed from its first 30 days. In production I would refresh baselines on a rolling window of recent normal data and monitor feature drift; that is listed as future work.

**35. What about festivals, weekends and weather?**

The baseline is per store and per 3-hour bucket only, so a festival looks like a demand surge (and is handled as one: approval to throttle or add staff). Day-of-week and event calendars are future work.

**36. What security is in place and what is missing?**

API keys for ingestion, HTTP Basic login for the command center, in-memory rate limits, structured request logs, input validation. Missing: TLS (put it behind a proxy), per-user roles, secret manager, key rotation, CSRF for the browser UI.

**37. What are the ethics and privacy issues?**

Complaint text is personal data; rider tracking can become surveillance; autonomous actions can affect customers and riders. Mitigations: redaction and retention rules, using rider data for dispatch not discipline, human approval for costly actions, shadow-mode pilot, and monitoring absolute service levels so a chronically bad store does not look normal.

**38. Why Flask and SQLite?**

Zero-setup on a student laptop and easy to read. The schema uses SQLAlchemy so the same code runs on PostgreSQL (docker-compose does that; I could not test it in my sandbox), and wsgi.py runs it under gunicorn.

**39. How is the system tested?**

Three suites: the original 129 checks, 55 for the data layer, and the engine suite (simulator, generator incl. real-data hooks, features, alert policy, playbooks incl. rollback, all 9 live scenarios, API, security, evaluation-result guards). Runtime-code coverage is 95.4%; training scripts are run rather than unit-tested, and the tests check their stored results (e.g. fusion beats the best single silo).

**40. What would you do next with a real deployment?**

Pilot in one store in shadow mode (dry-run) for weeks, collect real sensor and complaint data (ESP32 sensor), retrain and recalibrate, compare SYNERA's calls with what managers did, then enable AUTO playbooks one at a time, starting with the most reversible.
