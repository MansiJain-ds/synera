# Data used by SYNERA: what is real, what is synthetic

**All data behind the reported results is SYNTHETIC.** It comes from `sim/world.py` via `python generate_data.py` (seeded: same seed, same data).

| File | Content | Real or synthetic |
|---|---|---|
| `windows.npz` | 26 signals x 50 stores x 17,280 windows (15 min) + ground-truth labels + damage columns | synthetic |
| `stores.csv` | 50 stores in 10 Indian cities (names are real localities, coordinates are jittered city centres) | synthetic |
| `skus.csv.gz` | 540 products (brand x item x size), prices in INR | synthetic |
| `riders.csv` | 320 riders | synthetic |
| `incidents.csv` | labelled incidents (type, start, duration, precursor, severity) | synthetic |
| `complaints.csv.gz` | complaint texts in English / Hindi / Hinglish, with typos, emojis, label noise | synthetic |
| `orders_sample.csv.gz` | 60,000 order rows sampled from the window-level simulation (the full simulation represents millions of orders as counts) | synthetic |
| `sensor_5min_sample.csv.gz` | 5 stores x 21 days of 5-minute freezer readings with dropouts (full series is in `windows.npz`) | synthetic |
| `data_summary.json` | counts and settings of the last generation | n/a |

## Why no real dataset was used for the reported numbers
The sandbox where the results were produced could not reach Kaggle, UCI or HuggingFace (only package registries and GitHub were reachable), so I
could not download or verify any dataset. I will not name or cite datasets I did not check.

## How to add real data (hooks are built and tested)
Download datasets yourself, **check the licence and the column meanings**, then convert them with `prepare_real_data.py`:

| Hook | Command | Effect |
|---|---|---|
| Delivery times | `python prepare_real_data.py delivery --csv file.csv --column "<minutes column>"` | `generate_data.py` copies the real SPREAD (coefficient of variation) of delivery times into the simulator. Only the spread: real food-delivery times are around 3x a 10-minute promise, so the level is not comparable. |
| Complaint text | `python prepare_real_data.py complaints --csv file.csv --text-col ... --label-col ... --map "late:late_delivery,..."` | `python -m engine.nlp` additionally reports accuracy on this REAL text under `real_text_check`. |
| Product catalogue | `python prepare_real_data.py products --csv file.csv --name-col ... --category-col ... --price-col ...` | `generate_data.py` uses real product names and prices for the SKU table. |
| Real sensors | `docs/ESP32_DS18B20.md` | real freezer temperatures into the `events` table through the ingestion API. |
| Anything else | `POST /api/ingest/<source>`, `/api/ingest/bulk`, `/api/ingest/csv?source=...`, MQTT | goes into the unified `events` table. |

Places to look (I have **not** verified any of these; check licence, size, columns, and whether they fit quick-commerce):
* Kaggle and HuggingFace: search "food delivery time", "e-commerce customer reviews", "Hinglish text classification", "grocery product catalogue".
* UCI Machine Learning Repository: the *AI4I 2020 Predictive Maintenance Dataset* is a real-style machine-failure dataset (not freezers); it could calibrate failure-type classification, not the thermal model.
* data.gov.in for Indian open data.

When you add real data, record in the report: source, licence, rows, preprocessing, and which results used it.
