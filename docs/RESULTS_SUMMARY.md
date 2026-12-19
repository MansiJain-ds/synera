# Results at a glance (auto-generated, synthetic data)
| What | Result |
|---|---|
| Root cause right (15 unseen stores) | **89.5%** fusion vs 47.4% best single silo vs 70.8% hand-written rules |
| Incidents detected | 90.1% (median 15.0 min) |
| Sensor glitches wrongly acted on | 0.0% (rules: 68.4%) |
| Never-seen anomaly | 30/30 escalated, 0 auto-acted |
| Forecast, freezer failure | 94% warned, median 90.0 min ahead |
| Complaint classifier | macro-F1 0.9609 seen wording, 0.3957 unseen wording |
| Modelled loss avoided | Rs 153,591 (8.6% of incident loss; 2.8% to 33.7% depending on human reaction time) |
| Ingestion load test | 0 errors, p95 6.4 ms at 50 stores; ceiling ~16102 events/s |
| Runtime-code coverage | 95.4% |
