#!/usr/bin/env bash
# Stop any old bot instance and start with current code.
set -euo pipefail
cd "$(dirname "$0")"

echo "Stopping old bot processes..."
pkill -f "python.*main.py" 2>/dev/null || true
sleep 1

mkdir -p logs data
PYTHON="${PYTHON:-.venv/bin/python}"
if [[ ! -x "$PYTHON" ]]; then
  PYTHON=python3
fi

echo "Starting bot (Pyth Hermes gold feed)..."
exec "$PYTHON" main.py
