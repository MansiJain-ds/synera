# SYNERA AI: one place for everything that goes wrong in a dark store

Quick-commerce dark stores run on separate systems: rider app, picking, inventory, machines, customer complaints, payments. When something
breaks, symptoms show up everywhere but nobody sees the cause. **SYNERA pulls every silo into one event layer, finds the main root cause across
them, fixes it itself when that is safe, and otherwise hands a human an evidence pack.** Freezer failure is just one of eight scenarios.

> **Be upfront in your viva: all data is synthetic.** The reported accuracies prove the system works end to end; they do not predict real-world
> accuracy. See `docs/PROJECT_REPORT.md` (limitations) and `data/README_DATA.md` (how to add real data).

## Quick start (Windows)
1. Install Python 3.10 or newer from python.org (tick "Add to PATH").
2. Double-click **`START_HERE.bat`**. It installs the packages and starts the app. **The first start may spend ~3 minutes rebuilding the AI models for your scikit-learn version**; it says so on screen.
3. Open **http://localhost:5000/synera** (it opens by itself). Other pages: `/store360` (per-store health), `/` (the original freezer demo).

Linux / macOS: `bash run.sh`. Docker: `docker compose up --build` (PostgreSQL + gunicorn + login, see `docker-compose.yml`).

## What is inside
| Part | Where | What it does |
|---|---|---|
| Unified data layer | `core/` | One `events` table + entity tables; ingestion by HTTP / CSV / bulk / MQTT with validation and API keys; Store 360 health view |
| Simulator + data | `sim/`, `generate_data.py` | 50 stores, 10 cities, 540 SKUs, 320 riders, 180 days, 2,275 labelled incidents (8 types, overlapping), 125k complaints (EN / HI / Hinglish), 2.6M sensor readings |
| Root-cause engine | `engine/features.py`, `engine/rootcause.py` | Per-store baselines -> z-scores -> gradient boosting across 7 domains; unknown-pattern and out-of-distribution checks |
| Forecast | `engine/predict.py` | "Incident within 30 / 120 minutes", where a precursor exists |
| Complaints NLP | `engine/nlp.py` | English / Hindi / Hinglish classifier with a human-review floor |
| Playbooks | `engine/playbooks.py` | 7 playbooks: AUTO or NEEDS_APPROVAL, safety checks, apply, rollback, dry-run |
| Live engine + API + UI | `engine/live.py`, `engine/api.py`, `templates/command.html` | Command center with map, scenario buttons, approval queue, "why" panel, customer and rider apps, impact and model-quality tabs |
| Impact model | `simulate_impact.py` | Today's silo world vs SYNERA, with assumptions and sensitivity |
| Ops | `Dockerfile`, `docker-compose.yml`, `wsgi.py`, `.github/workflows/ci.yml`, `load_test.py`, `run_tests.py` | Deploy, CI, load test, coverage |
| Original demo | `backend.py` `/`, `docs/ORIGINAL_DEMO_README.md` | The first freezer demo, untouched (129 checks still pass) |

## Architecture
```mermaid
flowchart LR
  subgraph Sources
    RA[Rider app] ; PK[Picking / WMS] ; OR[Orders and complaints] ; IV[Inventory] ; MC[Machines and IoT sensors] ; PY[Payments]
  end
  RA & PK & OR & IV & MC & PY -->|HTTP / CSV / MQTT + API key| ING[Ingestion adapters<br/>validate per source]
  ING --> EV[(events table + entity tables)]
  EV --> FE[Store baselines<br/>z-scores, domain scores, onset order]
  FE --> RC[Root-cause model]
  FE --> FC[Forecast 30 / 120 min]
  FE --> UK[Unknown-pattern + OOD check]
  RC & FC & UK --> AP[Alert policy]
  AP --> DE{Decision}
  DE -->|safe + confident| AUTO[AUTO playbook]
  DE -->|costs money| APR[Approval queue]
  DE -->|unfamiliar / unsure / failed check| ESC[Escalate + evidence pack]
  DE -->|sensor glitch| IGN[Ignore + log]
  AUTO & APR & ESC --> OUT[Store state, audit log, ServiceNow ticket]
  OUT --> UI[Command center, customer and rider apps]
  AUTO -.rollback when signals normalise.-> OUT
```
```mermaid
sequenceDiagram
  participant S as Store signals
  participant E as SYNERA engine
  participant H as Human
  participant T as ServiceNow
  S->>E: 15-minute window (all domains)
  E->>E: z-scores -> cause + confidence -> safety checks
  alt AUTO playbook
    E->>S: act (hide items, re-order picks ...) + audit log
    E->>T: ticket (freezer / power)
  else needs approval
    E->>H: proposal in queue
    H->>E: Approve / Reject
  else unfamiliar or unsure
    E->>H: evidence pack
    H->>T: one-click ticket
  end
  S->>E: signals normal for 3 windows
  E->>S: rollback
```

## Sending your own data
```
curl.exe -X POST http://localhost:5000/api/ingest/machine -H "X-API-Key: synera-dev-key" -H "Content-Type: application/json" ^
  -d "{\"store_id\":1,\"event_type\":\"temperature\",\"entity_id\":1,\"value\":-18.4}"
```
Sources: `rider`, `picking`, `order`, `inventory`, `machine`, `payment`. Also `/api/ingest/bulk`, `/api/ingest/csv?source=machine`, MQTT (`core/mqtt_bridge.py`).
Real freezer sensor: `docs/ESP32_DS18B20.md`. Load generated history into the events table: `python load_to_db.py --stores 1,2,3 --days 2`.

## Re-train, test, regenerate the report
```
python train_all.py        # data -> models -> evaluation -> load test -> tests -> docs  (about 4 minutes)
python run_tests.py        # all three suites + coverage (writes evaluation/coverage.json)
python make_report.py      # docs/PROJECT_REPORT.md, VIVA_QA.md, RESULTS_SUMMARY.md from the result files
```

## Settings (`.env`, see `.env.example`)
`SYNERA_API_KEYS` (ingestion keys), `SYNERA_USER` / `SYNERA_PASS` (command-center login), `SYNERA_DB_URL` (PostgreSQL), `SN_INSTANCE` / `SN_USER` / `SN_PASS` (real ServiceNow;
without them tickets are local MOCK tickets and the UI says MOCK), `RATE_LIMIT_PER_MIN`, `INGEST_RATE_PER_MIN`, `LOG_LEVEL`.

## Docs
`docs/PROJECT_REPORT.md` (full report) · `docs/VIVA_QA.md` (40 questions) · `docs/DEMO_SCRIPT.md` (5-minute demo) · `docs/RESULTS_SUMMARY.md` · `docs/ESP32_DS18B20.md` · `data/README_DATA.md`

## Honest status
Not tested in my sandbox: PostgreSQL, a real ServiceNow instance, a real MQTT broker, real ESP32 hardware, MiniLM embeddings, Windows (code is
platform-neutral; `START_HERE.bat` is untested on Windows). Everything else was run. Known weaknesses are listed in the report, section 8.
