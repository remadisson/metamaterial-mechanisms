#!/usr/bin/env bash
# Native simulation backend — drop-in replacement for start.sh (Rhino/Grasshopper).
# Runs the WebSocket FEM server on ws://127.0.0.1:1234/simulation.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

if [ ! -x ".venv/bin/python" ]; then
  echo "First run: creating virtual environment and installing dependencies..."
  python3 -m venv .venv
  .venv/bin/pip install -q --upgrade pip
  .venv/bin/pip install -q -r requirements.txt
fi

exec .venv/bin/python server.py "$@"
