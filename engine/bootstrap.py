"""
engine/bootstrap.py: makes sure data and models exist and match the installed scikit-learn. If not, rebuilds them (about 3 minutes).
Run by backend.py at start-up; you can also run it yourself:  python -m engine.bootstrap [--force]
"""
import os
import subprocess
import sys

from engine import live

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _run(args):
    print("[bootstrap] python %s" % " ".join(args), flush=True)
    r = subprocess.run([sys.executable] + args, cwd=HERE)
    if r.returncode != 0:
        raise RuntimeError("step failed: %s" % " ".join(args))


def ensure(force=False):
    ok, why = live.models_ready()
    if ok and not force:
        return True
    print("[bootstrap] %s. Rebuilding models, this takes a few minutes ..." % (why if not ok else "forced rebuild"), flush=True)
    if force or not os.path.exists(os.path.join(HERE, "data", "windows.npz")):
        _run(["generate_data.py"])
    _run(["-m", "engine.train_rc"])
    _run(["-m", "engine.predict"])
    _run(["-m", "engine.nlp"])
    if not os.path.exists(os.path.join(HERE, "evaluation", "impact.json")):
        _run(["simulate_impact.py"])
    ok, why = live.models_ready()
    if not ok:
        raise RuntimeError("models still not usable: " + why)
    return True


if __name__ == "__main__":
    ensure(force="--force" in sys.argv)
