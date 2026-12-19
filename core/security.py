"""
core/security.py: optional HTTP Basic auth for the command center, and a small in-memory rate limiter (no extra packages).
  SYNERA_USER / SYNERA_PASS set  -> command center + live API need a login (docker-compose sets them).
  RATE_LIMIT_PER_MIN (default 120) -> max POST requests per minute per client; INGEST_RATE_PER_MIN (default 6000) per API key.
In-memory means "per process": fine for one laptop or one container, use a shared store (Redis) behind several workers.
"""
import hmac
import os
import threading
import time
from collections import defaultdict, deque

from flask import Response, request


def auth_enabled():
    return bool(os.getenv("SYNERA_USER") and os.getenv("SYNERA_PASS"))


def check_basic_auth():
    """Returns a 401 Response if auth is on and the login is wrong, else None."""
    if not auth_enabled():
        return None
    a = request.authorization
    ok = a is not None and hmac.compare_digest(a.username or "", os.getenv("SYNERA_USER", "")) and hmac.compare_digest(a.password or "", os.getenv("SYNERA_PASS", ""))
    if ok:
        return None
    return Response("Login required", 401, {"WWW-Authenticate": 'Basic realm="SYNERA command center"'})


class RateLimiter:
    def __init__(self):
        self.hits = defaultdict(deque)
        self.lock = threading.Lock()

    def allow(self, key, limit, per_seconds=60.0, now=None):
        now = time.monotonic() if now is None else now
        with self.lock:
            q = self.hits[key]
            while q and now - q[0] > per_seconds:
                q.popleft()
            if len(q) >= limit:
                return False
            q.append(now)
            return True


limiter = RateLimiter()


def limit_post(scope="live"):
    """Call from before_request: returns a 429 response when the client posts too often."""
    if request.method != "POST":
        return None
    env, default = ("INGEST_RATE_PER_MIN", 6000) if scope == "ingest" else ("RATE_LIMIT_PER_MIN", 120)
    key = (scope, request.headers.get("X-API-Key") if scope == "ingest" else request.remote_addr)
    if not limiter.allow(key, int(os.getenv(env, default))):
        return Response('{"error": "rate limit exceeded, slow down"}', 429, {"Content-Type": "application/json", "Retry-After": "10"})
    return None
