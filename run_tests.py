"""
run_tests.py  -  runs all test suites and measures coverage of the RUNTIME code (core/, engine/ except training scripts, sim/).
    python run_tests.py                       # everything
    python run_tests.py --min-coverage 85     # exit with an error if coverage is lower (used by CI)
Writes evaluation/coverage.json. The training / evaluation scripts (engine/train_rc.py, predict.py, nlp.py, bootstrap.py) and the MQTT
bridge are NOT in the coverage figure: they are exercised by actually running them (python -m engine.bootstrap) and their results are
checked by the "evaluation results on disk" tests.
"""
import argparse
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
INCLUDE = "*/core/*,*/engine/*,*/sim/*,*/generate_data.py,*/simulate_impact.py,*/load_to_db.py"
OMIT = "*/train_rc.py,*/predict.py,*/nlp.py,*/bootstrap.py,*/mqtt_bridge.py"
SUITES = ["test_and_evaluate.py --offline", "test_unified_layer.py", "test_engine.py"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-coverage", type=float, default=0)
    a = ap.parse_args()
    try:
        import coverage  # noqa: F401
        have_cov = True
    except ImportError:
        have_cov = False
    env = dict(os.environ)
    ok = True
    if have_cov and os.path.exists(os.path.join(HERE, ".coverage")):
        os.remove(os.path.join(HERE, ".coverage"))
    for s in SUITES:
        cmd = [sys.executable] + (["-m", "coverage", "run", "-a", "--include", INCLUDE, "--omit", OMIT] if have_cov and "test_and_evaluate" not in s else []) + s.split()
        print("\n=== " + " ".join(s.split()), flush=True)
        ok &= subprocess.run(cmd, cwd=HERE, env=env).returncode == 0
    if have_cov:
        subprocess.run([sys.executable, "-m", "coverage", "json", "--include", INCLUDE, "--omit", OMIT, "-o", os.path.join(HERE, "evaluation", "_cov.json")], cwd=HERE, stdout=subprocess.DEVNULL)
        j = json.load(open(os.path.join(HERE, "evaluation", "_cov.json")))
        os.remove(os.path.join(HERE, "evaluation", "_cov.json"))
        pct = round(j["totals"]["percent_covered"], 1)
        json.dump(dict(percent_covered=pct, statements=j["totals"]["num_statements"], missing=j["totals"]["missing_lines"], scope=INCLUDE.split(","),
                       not_counted=OMIT.split(",") + ["engine/*.py training scripts are run, not unit-tested"],
                       per_file={os.path.relpath(k, HERE): round(v["summary"]["percent_covered"], 1) for k, v in j["files"].items()}),
                  open(os.path.join(HERE, "evaluation", "coverage.json"), "w"), indent=2)
        print("\nRuntime-code coverage: %.1f%%" % pct)
        if pct < a.min_coverage:
            print("coverage below the %.0f%% gate" % a.min_coverage)
            ok = False
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
