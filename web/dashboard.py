"""Trading command center — reads data/state.json + learning_state.json."""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv
from flask import Flask, jsonify, render_template, request

load_dotenv()

app = Flask(__name__, template_folder="templates")
STATE_PATH = Path(os.getenv("STATE_PATH", "data/state.json"))
LEARNING_PATH = Path(os.getenv("LEARNING_STATE_PATH", "data/learning_state.json"))
DASHBOARD_PIN = os.getenv("DASHBOARD_PIN", "").strip()
CAPITAL = float(os.getenv("CAPITAL", "100"))
TARGET = float(os.getenv("TARGET_CAPITAL", "3000"))
STRATEGY_MODE = os.getenv("STRATEGY_MODE", "smc_scalp")
AUTO_LEARN = os.getenv("AUTO_LEARN_ENABLED", "true").strip().lower() in {"1", "true", "yes", "on"}


def _load_json(path: Path) -> dict:
    if not path.is_file():
        return {}
    try:
        with open(path, encoding="utf-8") as fp:
            data = json.load(fp)
        return data if isinstance(data, dict) else {}
    except (json.JSONDecodeError, OSError):
        return {}


def _pin_ok() -> bool:
    if not DASHBOARD_PIN:
        return True
    return (
        request.args.get("pin") == DASHBOARD_PIN
        or request.headers.get("X-Dashboard-Pin") == DASHBOARD_PIN
    )


def _signal_fields(pos: dict) -> dict:
    sig = pos.get("signal", pos)
    grade = pos.get("grade", {})
    grade_label = grade.get("label") if isinstance(grade, dict) else None
    return {
        "direction": sig.get("direction", "?"),
        "entry": float(sig.get("fill_entry", sig.get("entry", 0))),
        "sl": float(sig.get("sl", 0)),
        "tp": float(sig.get("tp", 0)),
        "qty": float(sig.get("qty", 0)),
        "grade": grade_label,
    }


def _closed_fields(trade: dict) -> dict:
    sig = trade.get("signal", trade)
    grade = trade.get("grade", {})
    grade_label = grade.get("label") if isinstance(grade, dict) else None
    return {
        "direction": sig.get("direction", trade.get("direction", "?")),
        "pnl": float(trade.get("pnl", 0)),
        "reason": trade.get("exit_reason", trade.get("reason", "—")),
        "grade": grade_label,
        "closed_at": trade.get("closed_at"),
    }


def _equity_curve(closed: list[dict], start_capital: float) -> list[dict]:
    equity = start_capital
    curve = [{"label": "Start", "equity": round(equity, 2)}]
    for i, t in enumerate(closed, start=1):
        equity += float(t.get("pnl", 0))
        ts = t.get("closed_at")
        if ts:
            label = datetime.fromtimestamp(float(ts), tz=timezone.utc).strftime("%m/%d %H:%M")
        else:
            label = f"T{i}"
        curve.append({"label": label, "equity": round(equity, 2)})
    return curve


def _build_payload() -> dict:
    s = _load_json(STATE_PATH)
    learning = _load_json(LEARNING_PATH)

    capital = float(s.get("capital", CAPITAL))
    peak = float(s.get("peak_equity", capital))
    drawdown_pct = max(0.0, (peak - capital) / peak * 100) if peak > 0 else 0.0
    goal_pct = min(100.0, capital / TARGET * 100 if TARGET > 0 else 0)

    closed_raw = list(s.get("closed_trades", []))
    closed = [_closed_fields(t) for t in reversed(closed_raw[-12:])]
    open_pos = [_signal_fields(p) for p in s.get("open_positions", [])]

    wins = sum(1 for t in closed_raw if float(t.get("pnl", 0)) > 0)
    losses = sum(1 for t in closed_raw if float(t.get("pnl", 0)) <= 0)
    net_pnl = sum(float(t.get("pnl", 0)) for t in closed_raw)

    learning_payload = None
    if learning:
        learning_payload = {
            "skill_wins": learning.get("skill_wins", 0),
            "luck_wins": learning.get("luck_wins", 0),
            "bad_skill": learning.get("bad_skill", 0),
            "bad_luck": learning.get("bad_luck", 0),
            "total_graded": learning.get("total_graded", 0),
            "updated_at": learning.get("updated_at"),
            "regime_weights": learning.get("regime_weights", {}),
        }

    return {
        "capital": capital,
        "start_capital": CAPITAL,
        "target": TARGET,
        "goal_pct": round(goal_pct, 2),
        "daily_pnl": float(s.get("daily_pnl", 0)),
        "daily_trades": int(s.get("daily_trades", 0)),
        "total_trades": int(s.get("total_trades", 0)),
        "total_wins": int(s.get("total_wins", 0)),
        "win_rate": float(s.get("win_rate", 0)),
        "avg_rr": float(s.get("avg_rr", 0)),
        "peak_equity": peak,
        "drawdown_pct": round(drawdown_pct, 2),
        "net_pnl": round(net_pnl, 2),
        "is_paused": bool(s.get("is_paused", False)),
        "goal_reached": bool(s.get("goal_reached", False)),
        "open_positions": open_pos,
        "closed_trades": closed,
        "equity_curve": _equity_curve(closed_raw, CAPITAL),
        "outcomes": {"wins": wins, "losses": losses},
        "learning": learning_payload,
        "strategy_mode": STRATEGY_MODE,
        "auto_learn": AUTO_LEARN,
        "updated": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
    }


@app.before_request
def _auth():
    if request.path.startswith("/api/") or request.path == "/":
        if not _pin_ok():
            return jsonify({"error": "invalid pin — add ?pin=YOUR_PIN or X-Dashboard-Pin header"}), 401


@app.route("/")
def index():
    return render_template("dashboard.html", pin_required=bool(DASHBOARD_PIN))


@app.route("/api/status")
def api_status():
    """Legacy lightweight status endpoint."""
    d = _build_payload()
    return jsonify({
        "capital": d["capital"],
        "target": d["target"],
        "daily_pnl": d["daily_pnl"],
        "daily_trades": d["daily_trades"],
        "open_positions": len(d["open_positions"]),
        "total_trades": d["total_trades"],
        "win_rate": d["win_rate"],
        "is_paused": d["is_paused"],
        "updated": datetime.now(timezone.utc).isoformat(),
    })


@app.route("/api/dashboard")
def api_dashboard():
    return jsonify(_build_payload())


def main() -> None:
    host = os.getenv("DASHBOARD_HOST", "0.0.0.0")
    port = int(os.getenv("DASHBOARD_PORT", "8080"))
    app.run(host=host, port=port, debug=False)


if __name__ == "__main__":
    main()
