"""
load_test.py  -  can the ingestion API keep up?   python load_test.py [--seconds 20]
Phase 1 (realistic): 50 stores each send 1 event per second (one HTTP request each) + 100 complaints per minute.
Phase 2 (ceiling):   a few clients send batches of 500 events as fast as they can.
Runs a real HTTP server in this process with a throw-away SQLite database. Results go to evaluation/load_test.json.
Numbers depend on your machine; the file records the CPU count so they can be compared fairly.
"""
import argparse
import json
import os
import statistics
import tempfile
import threading
import time

tmp = tempfile.mkdtemp()
os.environ["SYNERA_DB_URL"] = "sqlite:///" + os.path.join(tmp, "load.db")
os.environ["SYNERA_DB"] = os.path.join(tmp, "legacy.db")
os.environ["SYNERA_API_KEYS"] = "load-key"
os.environ["INGEST_RATE_PER_MIN"] = "100000000"

import requests                      # noqa: E402
from werkzeug.serving import make_server   # noqa: E402

from flask import Flask              # noqa: E402

from core import ingest              # noqa: E402
from core.models import Store, Session, ensure_db   # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
H = {"X-API-Key": "load-key"}


def pct(v, p):
    v = sorted(v)
    return v[min(len(v) - 1, int(len(v) * p))] if v else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=20)
    ap.add_argument("--stores", type=int, default=50)
    a = ap.parse_args()
    ensure_db()
    with Session() as s:
        for i in range(1, a.stores + 1):
            s.add(Store(id=i, name="Load store %d" % i, city="Test"))
        s.commit()
    app = Flask(__name__)
    app.register_blueprint(ingest.bp)
    srv = make_server("127.0.0.1", 0, app, threaded=True)
    port = srv.server_port
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = "http://127.0.0.1:%d" % port
    lat, errors, sent = [], [0], [0]
    lock = threading.Lock()
    stop = time.time() + a.seconds

    def store_client(sid):
        ses = requests.Session()
        nxt = time.time() + (sid % 10) / 10.0
        while time.time() < stop:
            t = time.perf_counter()
            try:
                r = ses.post(base + "/api/ingest/machine", json=dict(store_id=sid, event_type="temperature", entity_id=1, value=-18.4), headers=H, timeout=10)
                ok = r.status_code == 200
            except requests.RequestException:
                ok = False
            ms = (time.perf_counter() - t) * 1000
            with lock:
                lat.append(ms)
                sent[0] += 1
                if not ok:
                    errors[0] += 1
            nxt += 1.0
            time.sleep(max(0, nxt - time.time()))

    def complaint_client():
        ses = requests.Session()
        nxt = time.time()
        while time.time() < stop:
            t = time.perf_counter()
            try:
                ok = ses.post(base + "/api/ingest/order", json=dict(store_id=1 + int(nxt) % a.stores, event_type="complaint"), headers=H, timeout=10).status_code == 200
            except requests.RequestException:
                ok = False
            with lock:
                lat.append((time.perf_counter() - t) * 1000)
                sent[0] += 1
                if not ok:
                    errors[0] += 1
            nxt += 0.6
            time.sleep(max(0, nxt - time.time()))
    ths = [threading.Thread(target=store_client, args=(i,)) for i in range(1, a.stores + 1)] + [threading.Thread(target=complaint_client)]
    t0 = time.time()
    [t.start() for t in ths]
    [t.join() for t in ths]
    dur = time.time() - t0
    phase1 = dict(clients=a.stores + 1, seconds=round(dur, 1), requests=sent[0], errors=errors[0], achieved_req_per_s=round(sent[0] / dur, 1),
                  latency_ms=dict(p50=round(statistics.median(lat), 1), p95=round(pct(lat, .95), 1), p99=round(pct(lat, .99), 1), max=round(max(lat), 1)))
    # phase 2: ceiling with batches
    done, errs2, bl = [0], [0], []
    stop2 = time.time() + min(8, a.seconds)

    def batch_client(k):
        ses = requests.Session()
        body = [dict(store_id=1 + (k + i) % a.stores, event_type="temperature", entity_id=1, value=-18.0 - (i % 5) / 10) for i in range(500)]
        while time.time() < stop2:
            t = time.perf_counter()
            try:
                r = ses.post(base + "/api/ingest/machine", json=body, headers=H, timeout=30)
                n = r.json().get("accepted", 0) if r.status_code == 200 else 0
            except requests.RequestException:
                n = 0
            with lock:
                bl.append((time.perf_counter() - t) * 1000)
                done[0] += n
                if not n:
                    errs2[0] += 1
    ths = [threading.Thread(target=batch_client, args=(k,)) for k in range(4)]
    t1 = time.time()
    [t.start() for t in ths]
    [t.join() for t in ths]
    d2 = time.time() - t1
    phase2 = dict(clients=4, batch_size=500, seconds=round(d2, 1), events=done[0], errors=errs2[0], events_per_s=round(done[0] / d2),
                  batch_latency_ms=dict(p50=round(statistics.median(bl), 1), p95=round(pct(bl, .95), 1)))
    required = 50 + 100 / 60
    out = dict(machine=dict(cpus=os.cpu_count()), database="SQLite (WAL) on local disk, the shipped default", server="Werkzeug threaded server (development server)",
               target=dict(stores=50, events_per_s_each=1, complaints_per_min=100, required_events_per_s=round(required, 1)),
               phase1_realistic=phase1, phase2_ceiling=phase2,
               verdict="target met" if phase1["errors"] == 0 and phase1["latency_ms"]["p95"] < 250 and phase2["events_per_s"] > required else "target NOT met",
               caveat="Single process, development server, SQLite. For production use gunicorn/waitress, PostgreSQL, and several workers.")
    json.dump(out, open(os.path.join(HERE, "evaluation", "load_test.json"), "w"), indent=2)
    print(json.dumps(out, indent=2))
    srv.shutdown()


if __name__ == "__main__":
    main()
