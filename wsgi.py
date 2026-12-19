"""wsgi.py: entry point for production servers (gunicorn / waitress): `gunicorn -w 1 --threads 8 wsgi:app`
Use ONE worker process: the live engine and the monitoring scheduler keep state in memory. Scale with threads, or put the
ingestion API behind several workers and run the live engine in only one of them."""
import os

import backend
from apscheduler.schedulers.background import BackgroundScheduler

try:
    from engine import bootstrap, live
    bootstrap.ensure()
    if os.getenv("SYNERA_LIVE", "1") == "1":
        live.get_engine().start()
except Exception as exc:                                  # the original demo must still come up
    print("[SYNERA] command center not started: %s" % exc)
backend.startup()
_sched = BackgroundScheduler()
_sched.add_job(backend.monitoring_job, "interval", seconds=30, max_instances=1, coalesce=True)
_sched.start()
app = backend.app
