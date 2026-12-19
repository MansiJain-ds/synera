#!/usr/bin/env bash
# SYNERA AI on Linux / macOS:  bash run.sh
set -e
cd "$(dirname "$0")"
[ -d .venv ] || python3 -m venv .venv
. .venv/bin/activate
pip install --quiet -r requirements.txt
echo "Open http://localhost:5000/synera when you see 'SYNERA is running'."
python backend.py
