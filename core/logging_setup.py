"""core/logging_setup.py: one JSON log line per HTTP request (easy to grep or ship to a log service). LOG_LEVEL env sets the level."""
import json
import logging
import os
import sys
import time
import uuid

from flask import g, request


def setup(app):
    log = logging.getLogger("synera")
    if not log.handlers:
        h = logging.StreamHandler(sys.stdout)
        h.setFormatter(logging.Formatter("%(message)s"))
        log.addHandler(h)
    log.setLevel(os.getenv("LOG_LEVEL", "INFO").upper())
    log.propagate = False

    @app.before_request
    def _start():
        g.t0, g.rid = time.perf_counter(), uuid.uuid4().hex[:8]

    @app.after_request
    def _end(resp):
        if request.path.startswith("/static") or request.path == "/api/live/state":      # skip the 1-per-second poll
            return resp
        log.info(json.dumps(dict(ts=round(time.time(), 3), rid=getattr(g, "rid", ""), method=request.method, path=request.path,
                                 status=resp.status_code, ms=round((time.perf_counter() - getattr(g, "t0", time.perf_counter())) * 1000, 1))))
        resp.headers["X-Request-ID"] = getattr(g, "rid", "")
        return resp
