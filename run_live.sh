#!/usr/bin/env bash
# Start trading bot + web dashboard on one machine.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs data

PYTHON="${PYTHON:-.venv/bin/python}"
if [[ ! -x "$PYTHON" ]]; then
  PYTHON=python3
fi

echo "Starting XAU bot + dashboard..."
nohup "$PYTHON" main.py >> logs/bot.log 2>&1 &
echo $! > logs/bot.pid
nohup "$PYTHON" web/dashboard.py >> logs/dashboard.log 2>&1 &
echo $! > logs/dashboard.pid

PORT="${DASHBOARD_PORT:-8080}"
echo "Bot PID: $(cat logs/bot.pid)"
echo "Dashboard PID: $(cat logs/dashboard.pid)"
echo "Dashboard: http://127.0.0.1:${PORT}"
echo "Logs: tail -f logs/bot.log logs/dashboard.log"
