"""engine/api.py: HTTP endpoints for the command center (/synera) and the live engine (/api/live/*)."""
import json
import os

from flask import Blueprint, abort, jsonify, render_template, request, send_from_directory

from core import security
from engine import live

bp = Blueprint("live_api", __name__)
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EVAL = os.path.join(HERE, "evaluation")


@bp.before_request
def _guard():
    return security.check_basic_auth() or security.limit_post("live")


def _engine():
    try:
        return live.get_engine(), None
    except live.ModelsMissing as exc:
        return None, (jsonify(error="models not ready: %s. Run  python -m engine.bootstrap" % exc), 503)


def _json():
    body = request.get_json(silent=True)
    return body if isinstance(body, dict) else {}


def _store(body, eng):
    try:
        s = int(body.get("store_id")) - 1
    except (TypeError, ValueError):
        raise ValueError("store_id must be an integer")
    if not 0 <= s < eng.S:
        raise ValueError("store_id must be between 1 and %d" % eng.S)
    return s


@bp.get("/healthz")
def healthz():
    ok, why = live.models_ready()
    return jsonify(status="ok" if ok else "degraded", models_ready=ok, detail=why), (200 if ok else 503)


@bp.get("/synera")
def page():
    return render_template("command.html")


@bp.get("/api/live/state")
def state():
    eng, err = _engine()
    if err:
        return err
    try:
        return jsonify(eng.snapshot(int(request.args.get("store", 1)) - 1))
    except ValueError:
        return jsonify(error="store must be an integer"), 400


def _wrap(fn):
    eng, err = _engine()
    if err:
        return err
    try:
        return jsonify(fn(eng, _json()))
    except (ValueError, KeyError) as exc:
        return jsonify(error=str(exc)), 400


@bp.post("/api/live/scenario")
def scenario():
    def f(eng, b):
        eng.inject(_store(b, eng), str(b.get("scenario")))
        return dict(ok=True)
    return _wrap(f)


@bp.post("/api/live/fix")
def fix():
    return _wrap(lambda eng, b: dict(ok=True, ended=eng.fix(_store(b, eng))))


@bp.post("/api/live/approve")
def approve():
    def f(eng, b):
        try:
            aid = int(b.get("action_id"))
        except (TypeError, ValueError):
            raise ValueError("action_id must be an integer")
        return dict(ok=True, state=eng.decide(aid, bool(b.get("approve"))))
    return _wrap(f)


@bp.post("/api/live/settings")
def settings():
    def f(eng, b):
        with eng.lock:
            for k in ("dry_run", "paused", "calm"):
                if k in b:
                    eng.settings[k] = bool(b[k])
            if "tick_seconds" in b:
                eng.settings["tick_seconds"] = float(min(10.0, max(0.3, float(b["tick_seconds"]))))
        return dict(ok=True, settings=eng.settings)
    return _wrap(f)


@bp.post("/api/live/tick")
def manual_tick():
    def f(eng, b):
        for _ in range(int(min(60, max(1, int(b.get("n", 1)))))):
            eng.tick()
        return dict(ok=True, tick=eng.tick_n)
    return _wrap(f)


@bp.post("/api/live/reset")
def reset():
    return _wrap(lambda eng, b: (eng.reset(), dict(ok=True))[1])


@bp.post("/api/live/complaint")
def complaint():
    def f(eng, b):
        text = str(b.get("text", "")).strip()
        if not text or len(text) > 500:
            raise ValueError("text must be 1 to 500 characters")
        return eng.classify_complaint(_store(b, eng), text)
    return _wrap(f)


@bp.post("/api/live/ticket")
def ticket():
    def f(eng, b):
        try:
            return eng.request_ticket(int(b.get("incident_id")))
        except TypeError:
            raise ValueError("incident_id must be an integer")
    return _wrap(f)


def _file(name):
    p = os.path.join(EVAL, name)
    if not os.path.exists(p):
        return jsonify(error="%s not found, run python -m engine.bootstrap" % name), 404
    return jsonify(json.load(open(p)))


@bp.get("/api/impact")
def impact():
    return _file("impact.json")


@bp.get("/api/eval/summary")
def eval_summary():
    out = {}
    for key, f in (("root_cause", "rc_results.json"), ("predict", "predict_results.json"), ("nlp", "nlp_results.json")):
        p = os.path.join(EVAL, f)
        if os.path.exists(p):
            out[key] = json.load(open(p))
    for key, f in (("load_test", "load_test.json"), ("coverage", "coverage.json")):
        p = os.path.join(EVAL, f)
        if os.path.exists(p):
            out[key] = json.load(open(p))
    return jsonify(out)


@bp.get("/evaluation/<path:name>")
def evaluation_file(name):
    """Serves the plots (png) made by the training scripts, so the dashboard can show them."""
    if not name.lower().endswith(".png"):
        abort(404)
    return send_from_directory(EVAL, name)
