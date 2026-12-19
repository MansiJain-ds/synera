# SYNERA AI: An AI-Driven Predictive Operational Intelligence System

A complaint is an early warning. SYNERA joins freezer sensor data and customer complaints for each dark store,
finds the root cause **instantly**, and acts on its own: a ServiceNow incident is created, the affected products
disappear from the customer app, and everything comes back when the technician fixes the problem.

The web app shows this loop live: customer app and command center side by side, with a 4-step AI decision pipeline.

## Folder structure
```
synera/
├── backend.py             Flask server: serves the web app + JSON API + instant rule engine + 30 s scheduler
├── templates/index.html   The whole web app (Tailwind CSS + Chart.js + plain JavaScript, no framework)
├── static/                tailwind.css and chart.umd.js (local copies: fast, works without internet)
├── database.py            SQLite: 6 dark stores, inventory, tickets, activity log (thread-safe)
├── ai_engine.py           Complaint classifier: multilingual MiniLM + character TF-IDF, FAISS search
├── servicenow_client.py   ServiceNow REST API (create / resolve incidents, timeouts, mock fallback)
├── test_and_evaluate.py   129 automatic checks (AI quality, rules, ServiceNow, concurrency, web layer)
├── ui_smoke_test.js       OPTIONAL: clicks through the page in a simulated browser (needs Node.js)
├── requirements.txt
└── .env.example           ServiceNow PDI credentials (copy to .env)
```
`synera.db` is created automatically. An older synera.db (3 stores) is upgraded to the 6-store version automatically.

## 1. Install (Windows PowerShell)
```
cd synera
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
```
Edit `.env` with your ServiceNow PDI values (or leave the defaults: the app then uses local mock tickets).

## 2. Verify everything (once, before the demo)
```
python test_and_evaluate.py
```
First run downloads the multilingual model (about 470 MB). No internet? `python test_and_evaluate.py --offline`.
Expected last lines: `RESULT: 129 of 129 checks passed` and `ALL TESTS PASSED`. It uses a throw-away database and a fake
ServiceNow server, so your real `synera.db` and your PDI are never touched.

## 3. Run the demo
```
python backend.py
```
Open **http://localhost:5000** (or http://127.0.0.1:5000 if "localhost" is slow). One terminal, one command.

## What the examiner sees
Top bar: **Split screen** (customer app left, command center right), **Customer app** only, or **Command center** only. The store selector switches both sides.

1. Click **Simulate freezer failure**. Within a second the **Live AI decision pipeline** lights up:
   1. *Data ingested*: 5 spoilage complaints + sensor logs
   2. *AI root-cause matched*: "5 spoilage complaints + freezer at -3.6 °C → Freezer hardware failure"
   3. *Autonomous action taken*: ServiceNow incident number + "4 frozen items hidden on the customer app"
   4. *Self-healing ready*: waiting for the technician
2. In the customer app the 4 frozen items fade out and the banner appears: *"Some frozen items are temporarily unavailable at this store due to quality maintenance."*
3. Click **Technician fixed & recover**: the items pop back, the ticket is resolved (also in ServiceNow), the pipeline turns green ("Self-healed").
4. Manual version: **Sensor spike only**, then type 3 spoilage complaints in the customer app (quick-fill chips are provided). The third one triggers everything instantly.
5. **Simulate rider delay spike**: a Medium "Delivery Delay Spike" ticket appears; nothing is hidden. **Clear rider delay** resolves it.
6. **Reset demo** between practice runs (also resolves open incidents in your PDI).

## The two rules (checked instantly on every complaint, plus every 30 s as a safety net)
| Rule | Condition (last 30 min) | ServiceNow incident | Extra action |
|---|---|---|---|
| Freezer failure | 3+ `spoilage` complaints AND freezer warmer than -10 °C | High (urgency 1, impact 2) | frozen items hidden |
| Delivery bottleneck | 4+ `late_delivery` complaints | Medium (urgency 2, impact 2) | none |

Only one open ticket per store and issue type (the database itself refuses a second one). Complaints from before a resolved ticket never count again.

## How it stays fast and safe
- **One request per refresh:** the page asks `/api/state` every 1.5 s (about 8 ms on a laptop) and again right after every click. Only changed parts of the screen are updated; the chart updates without animation.
- **Instant, non-blocking rules:** a complaint is saved and classified, the page gets its answer at once, and the rule check runs in a small thread. Products are hidden *before* ServiceNow is called, so a slow ServiceNow never delays the customer app.
- **ServiceNow:** 15 s timeout, one retry for refused connections, mock-ticket fallback, delayed update when ServiceNow was unreachable during recovery.
- **SQLite:** one short connection per call, write lock, WAL mode, 30 s busy timeout.
- **Offline-safe:** Tailwind CSS and Chart.js are served from `/static`. If a file is missing the page loads the CDN version instead.

## Honest limits (good to mention in the viva)
- Freezer temperatures and complaints are simulated; real company data is not available.
- Accuracy numbers come from 48 sentences written by the project author. False-alarm and detection rates come from replaying 600 simulated windows. They are sanity checks, not field results.
- Fixed thresholds (3 complaints, 4 complaints, 30 minutes, -10 °C). A real system would learn each store's normal level.
- If ServiceNow times out after it already created the incident, an orphan incident can exist in the PDI.
- The web page was tested by running its JavaScript in a simulated browser against the live server (41 checks). Pixel-level looks depend on your browser; emoji icons look slightly different on each operating system.
- No user login. Prototype only.

---
## Phase A: Unified data layer (new)
SYNERA now has one event-based data layer for every dark-store source, next to the original demo (which is unchanged).

```
core/models.py      SQLAlchemy schema: stores, products, inventory, orders, order_items, customers, riders, pickers,
                    machines, complaints, tickets, actions, audit_log + ONE `events` table (the unified stream)
core/ingest.py      6 ingestion adapters (rider, picking, order, inventory, machine, payment) with validation + API key
core/mqtt_bridge.py optional MQTT door for real IoT devices (topic synera/<store_id>/<source>/<event_type>)
core/store360.py    per-store health score across all 6 domains  ->  http://localhost:5000/store360
core/seed.py        puts the 6 demo stores into the unified layer
test_unified_layer.py   55 checks for this layer
```

**Send an event** (PowerShell: use `curl.exe`):
```
curl.exe -X POST http://localhost:5000/api/ingest/machine -H "X-API-Key: synera-dev-key" -H "Content-Type: application/json" ^
  -d "{\"store_id\":101,\"event_type\":\"temperature\",\"entity_id\":1,\"value\":-18.4}"
```
Other doors: `POST /api/ingest/bulk` (list, each with "source"), `POST /api/ingest/csv?source=machine` (CSV with header
`store_id,ts,entity_id,event_type,value,...`), and MQTT. Good rows are saved even if others in the batch are rejected;
the response lists every rejection with its row number. `GET /api/store360` and `/api/store360/<id>` return the health
scores (add `?window=60` minutes, `?as_of=latest` to replay history). Scoring rules are written at the top of `core/store360.py`.

Run both suites: `python test_and_evaluate.py --offline` (129 checks) and `python test_unified_layer.py` (55 checks).
