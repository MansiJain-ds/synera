"""
train_all.py  -  rebuilds EVERYTHING from scratch in the right order (about 4 minutes on a laptop):
    python train_all.py                 # data -> root-cause -> forecast -> complaint NLP -> impact -> load test -> tests + coverage -> docs
    python train_all.py --skip-data     # keep the existing data/windows.npz
    python train_all.py --quick         # skip load test and test suites
The documents in docs/ are generated from the result files, so every number in them comes from a real run.
"""
import subprocess
import sys

HERE = __import__("os").path.dirname(__import__("os").path.abspath(__file__))


def run(*a):
    print("\n>>> python " + " ".join(a), flush=True)
    if subprocess.run([sys.executable] + list(a), cwd=HERE).returncode != 0:
        sys.exit("step failed: " + " ".join(a))


if __name__ == "__main__":
    if "--skip-data" not in sys.argv:
        run("generate_data.py")
    run("-m", "engine.train_rc")
    run("-m", "engine.predict")
    run("-m", "engine.nlp")
    run("simulate_impact.py")
    if "--quick" not in sys.argv:
        run("load_test.py")
        run("run_tests.py")
    run("make_report.py")
    print("\nAll done. Start the app with:  python backend.py   then open http://localhost:5000/synera")
