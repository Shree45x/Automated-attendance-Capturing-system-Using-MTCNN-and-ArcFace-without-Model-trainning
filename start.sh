#!/usr/bin/env bash
# One-command launcher for the live demo (macOS / Linux).
# First run creates the "facenv" virtual environment and installs requirements.
set -euo pipefail
cd "$(dirname "$0")"

VENV=facenv
PY="$VENV/bin/python"

if [ ! -x "$PY" ]; then
  BASE=$(command -v python3.10 || command -v python3 || true)
  if [ -z "$BASE" ]; then
    echo "Python 3 not found. Install Python 3.10 (TensorFlow 2.11 needs 3.8-3.10)." >&2
    exit 1
  fi
  echo "Creating virtual environment $VENV with $BASE ..."
  "$BASE" -m venv "$VENV"
  "$PY" -m pip install --upgrade pip
  "$PY" -m pip install -r requirements.txt
fi

echo "Starting the demo at http://localhost:${PORT:-5000}  (Ctrl+C to stop)"
exec "$PY" demo/app.py --open
