#!/usr/bin/env bash
# Weekly auto-learn maintenance — lightweight, safe for 1 GB Always Free VM.
set -euo pipefail

APP_DIR="${APP_DIR:-$HOME/xauusd_dynamic_bot}"
LOG="$APP_DIR/logs/evolve.log"

cd "$APP_DIR"
mkdir -p logs data
source .venv/bin/activate

# Review only (~1s, tiny CPU/RAM). Full --evolve backtest sweep is heavy on
# 1 GB RAM — run manually when needed: python evolve.py --evolve
{
  echo ""
  echo "========== $(date -u '+%Y-%m-%d %H:%M UTC') — weekly review =========="
  nice -n 19 python evolve.py --review
} >> "$LOG" 2>&1
