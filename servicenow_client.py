"""
servicenow_client.py
Talks to a ServiceNow instance using its REST "Table API".

    create:  POST   /api/now/table/incident
    resolve: PATCH  /api/now/table/incident/<sys_id>

Only standard incident fields are used:
    create : short_description, description, urgency, impact
    resolve: state, close_code, close_notes

Credentials come from environment variables (see .env.example): SN_INSTANCE, SN_USER, SN_PASS

A free ServiceNow PDI goes to sleep when it is not used, so calls can be slow or fail.
The demo must never freeze or crash because of that:
  * every call has a 15 second timeout (SN_TIMEOUT can change it)
  * a refused connection is retried once; a timeout is NOT retried (so the UI never waits twice as long)
  * if creating an incident still fails, we create a local MOCK ticket instead
  * if resolving fails, the local ticket is closed anyway and the update is retried by the scheduler later
"""
import os
import time

import requests
from dotenv import load_dotenv

load_dotenv()       # reads the .env file if there is one


def _timeout():
    return float(os.getenv("SN_TIMEOUT", "15"))


def _settings():
    """Return (base_url, (user, password)) or (None, None) if not configured."""
    instance = os.getenv("SN_INSTANCE", "").strip()
    user = os.getenv("SN_USER", "").strip()
    password = os.getenv("SN_PASS", "").strip()
    if not instance or not user or not password or instance == "dev12345":
        return None, None
    # SN_INSTANCE can be "dev12345" or a full URL
    base = instance.rstrip("/") if instance.startswith("http") else "https://%s.service-now.com" % instance
    return base, (user, password)


def mode():
    """Used by the dashboard to show whether real ServiceNow is configured."""
    return "ServiceNow PDI" if _settings()[0] else "Mock tickets (ServiceNow not configured)"


def mock_ticket(reason):
    number = "MOCK-INC%09d" % (int(time.time() * 1000) % 1000000000)   # milliseconds, so two tickets never match
    print("[ServiceNow] Using mock ticket %s because: %s" % (number, reason))
    return {"number": number, "sys_id": None, "source": "mock", "note": reason}


def _send(method, url, auth, payload):
    """One HTTP call with the safety rules described at the top of this file."""
    for attempt in (1, 2):
        try:
            return requests.request(method, url, auth=auth, json=payload, headers={"Accept": "application/json"},
                                    timeout=_timeout())
        except requests.Timeout:
            raise                                    # PDI is asleep: do not wait a second time
        except requests.ConnectionError:
            if attempt == 2:
                raise
            time.sleep(1)                            # one quick retry for a refused / dropped connection


def create_incident(short_description, description, urgency="1", impact="2"):
    """Create an incident. Returns {'number', 'sys_id', 'source', 'note'}.
    ServiceNow priority = f(urgency, impact):  urgency 1 + impact 2 = P2 High,  urgency 2 + impact 2 = P3 Moderate (medium)."""
    base, auth = _settings()
    if base is None:
        return mock_ticket("SN_INSTANCE / SN_USER / SN_PASS not set")
    payload = {"short_description": short_description, "description": description,
               "urgency": str(urgency), "impact": str(impact)}
    try:
        response = _send("POST", base + "/api/now/table/incident", auth, payload)
    except requests.RequestException as error:
        return mock_ticket("ServiceNow not reachable: %s" % type(error).__name__)
    if response.status_code != 201:
        return mock_ticket("ServiceNow answered HTTP %s (wrong SN_USER / SN_PASS, or the instance is hibernating)" % response.status_code)
    try:
        result = response.json()["result"]
        print("[ServiceNow] Created real incident", result["number"])
        return {"number": result["number"], "sys_id": result["sys_id"], "source": "servicenow", "note": ""}
    except (ValueError, KeyError, TypeError):
        return mock_ticket("ServiceNow sent an unexpected reply (the instance may be waking up)")


def resolve_incident(sys_id, notes):
    """Set an incident to Resolved (state 6).
    Returns 'mock'     : it was a local ticket, nothing to update
            'resolved' : ServiceNow accepted the update
            'pending'  : ServiceNow was unreachable, the scheduler will try again
            'failed'   : ServiceNow refused it (a 4xx error), retrying will not help"""
    base, auth = _settings()
    if not sys_id:
        return "mock"
    if base is None:
        return "pending"
    payload = {"state": "6", "close_code": "Solved (Permanently)", "close_notes": notes}
    try:
        response = _send("PATCH", base + "/api/now/table/incident/" + sys_id, auth, payload)
    except requests.RequestException as error:
        print("[ServiceNow] Could not resolve (%s). Will retry later." % type(error).__name__)
        return "pending"
    if response.status_code == 200:
        try:
            response.json()["result"]                # a sleeping PDI can answer 200 with an HTML page: not a real success
            print("[ServiceNow] Incident resolved")
            return "resolved"
        except (ValueError, KeyError, TypeError):
            print("[ServiceNow] Unexpected reply while resolving. Will retry later.")
            return "pending"
    print("[ServiceNow] Resolve answered HTTP %s" % response.status_code)
    return "failed" if response.status_code in (400, 404, 405, 422) else "pending"
