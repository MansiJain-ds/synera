# 5-minute demo: exact clicks

**Before you start:** run `START_HERE.bat` (or `python backend.py`). Open `http://localhost:5000/synera`. Leave "Calm demo" ticked (it hides random
background false alerts on stores you are not demonstrating; they are still counted). Say once, up front: **"The data is simulated; the system is real."**

| Time | Do this | What to say / what appears |
|---|---|---|
| 0:00 | Show the screen: map of 50 dark stores, customer + rider apps on the left, scenario buttons, feed on the right. | "Every dark store's rider, picking, inventory, machine, customer, payment and demand data flows into one place. SYNERA watches all of it together." |
| 0:30 | Pick **store #1** in the top dropdown. Click **Freezer failure**. | Feed: *EARLY WARNING* (risk chart climbs, before any complaint) -> the store turns red -> *ACTION: Freezer failure*. |
| 1:00 | Point at the customer app (left): frozen items greyed out. Point at **Why did SYNERA do this?**: signals, top causes, safety checks, ticket number. | "It was never told the cause. It matched compressor current and temperature across domains, checked safety rules, hid frozen items and raised a ticket." Badge: *predicted before first complaint*. |
| 1:45 | Click **Root cause fixed in real world**. | After a few ticks: *ROLLBACK* - frozen items are back, incident closes. "Everything it did is reversible and logged." |
| 2:15 | Pick **store #2**. Click **Rider shortage**. | Incident appears, but **nothing happens**: it needs a human. See the **Approval queue**. |
| 2:45 | Click **Approve**. Switch the left panel to **Rider** tab. | Incentive +Rs 30, radius 3.5 km, borrowed riders. "Anything that costs money needs a click." |
| 3:15 | Pick **store #3**. Click **False alarm (sensor glitch)**. | Feed: *False alarm filtered... No action taken.* "A sensor spike alone must not trigger a freezer ticket." |
| 3:45 | Pick **store #4**. Click **Unexpected anomaly (never trained)**. | Red + *ESCALATED to a human. No automatic action.* "It has never seen this pattern, so it refuses to guess." Click **Create ServiceNow ticket** (badge shows MOCK unless you configured `.env`). |
| 4:15 | In the left panel type `ice cream pura melt hoke aaya` -> Send. Then `random xqz`. | First: classified *spoilage* with confidence. Second: *low confidence, sent to a human*. |
| 4:30 | Click the **Impact** tab, then **Model quality**. | Say: "This is a model, not a measurement, and the numbers are on synthetic data." Show the assumptions box and the sensitivity table. |
| 5:00 | Optional: open `/store360?as_of=latest`. | One health score per store across six domains from the unified events table. |

**If something looks slow:** set *Speed* to "fast". **If a background alert pops up on another store:** untick *Calm demo* only if asked about false alerts, and quote the measured rate from the report.
**Reset** (top right) starts a clean run. **Dry-run** shows what SYNERA *would* do without doing it.
