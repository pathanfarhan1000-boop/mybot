"""SQLite trade journal with feature logging and analytics."""

from __future__ import annotations

import json
import os
import sqlite3
import time
from datetime import datetime, timezone
from typing import Any


class TradeJournal:
    """Persistent trade journal for learning and review."""

    def __init__(self, db_path: str = "data/trades.db") -> None:
        self.db_path = db_path
        os.makedirs(os.path.dirname(db_path) or ".", exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS trades (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    opened_at REAL,
                    closed_at REAL,
                    direction TEXT,
                    mode TEXT,
                    entry REAL,
                    exit_price REAL,
                    sl REAL,
                    t1 REAL,
                    t2 REAL,
                    qty REAL,
                    pnl REAL,
                    exit_reason TEXT,
                    score INTEGER,
                    regime TEXT,
                    grade REAL,
                    grade_label TEXT,
                    thesis_held INTEGER,
                    r_multiple REAL,
                    features_json TEXT,
                    smc_json TEXT,
                    created_at TEXT
                );
                CREATE TABLE IF NOT EXISTS signals (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts REAL,
                    signal_type TEXT,
                    direction TEXT,
                    score INTEGER,
                    regime TEXT,
                    reason TEXT,
                    features_json TEXT,
                    created_at TEXT
                );
                CREATE TABLE IF NOT EXISTS predictions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts REAL,
                    direction TEXT,
                    predicted_score INTEGER,
                    regime TEXT,
                    outcome_pnl REAL,
                    outcome_correct INTEGER,
                    created_at TEXT
                );
                CREATE INDEX IF NOT EXISTS idx_trades_closed ON trades(closed_at);
                CREATE INDEX IF NOT EXISTS idx_signals_ts ON signals(ts);
                """
            )

    def log_entry(self, position: dict[str, Any], features: dict[str, Any]) -> int:
        """Record trade open with full feature snapshot."""
        sig = position.get("signal") or position
        now = time.time()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO signals (ts, signal_type, direction, score, regime, reason, features_json, created_at)
                VALUES (?, 'entry', ?, ?, ?, ?, ?, ?)
                """,
                (
                    now,
                    sig.get("direction"),
                    int(sig.get("score", 0)),
                    features.get("regime", ""),
                    json.dumps(sig.get("smc", {}).get("reasons", [])),
                    json.dumps(features),
                    datetime.now(timezone.utc).isoformat(),
                ),
            )
            return int(cur.lastrowid or 0)

    def log_close(self, record: dict[str, Any], grade: dict[str, Any]) -> int:
        """Record closed trade with grade."""
        sig = record.get("signal") or record
        features = sig.get("features") or {}
        smc = sig.get("smc") or {}
        now = time.time()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO trades (
                    opened_at, closed_at, direction, mode, entry, exit_price,
                    sl, t1, t2, qty, pnl, exit_reason, score, regime,
                    grade, grade_label, thesis_held, r_multiple,
                    features_json, smc_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.get("opened_at", now),
                    record.get("closed_at", now),
                    sig.get("direction"),
                    sig.get("mode", ""),
                    float(sig.get("fill_entry") or sig.get("entry", 0)),
                    float(record.get("exit_price", 0)),
                    float(sig.get("sl", 0)),
                    float(sig.get("t1", 0)),
                    float(sig.get("t2", 0)),
                    float(sig.get("qty", 0)),
                    float(record.get("pnl", 0)),
                    record.get("exit_reason", ""),
                    int(sig.get("score", 0)),
                    grade.get("regime", features.get("regime", "")),
                    grade.get("grade", 0),
                    grade.get("label", ""),
                    1 if grade.get("thesis_held") else 0,
                    grade.get("r_multiple", 0),
                    json.dumps(features),
                    json.dumps(smc),
                    datetime.now(timezone.utc).isoformat(),
                ),
            )
            return int(cur.lastrowid or 0)

    def log_skipped(
        self,
        reason: str,
        regime: str = "",
        direction: str = "",
        score: int = 0,
        features: dict[str, Any] | None = None,
    ) -> None:
        """Log a signal that was evaluated but not traded."""
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO signals (ts, signal_type, direction, score, regime, reason, features_json, created_at)
                VALUES (?, 'skipped', ?, ?, ?, ?, ?, ?)
                """,
                (
                    time.time(),
                    direction,
                    score,
                    regime,
                    reason,
                    json.dumps(features or {}),
                    datetime.now(timezone.utc).isoformat(),
                ),
            )

    def recent_trades(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM trades ORDER BY closed_at DESC LIMIT ?", (limit,)
            ).fetchall()
        return [dict(r) for r in rows]

    def stats_by_regime(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT regime,
                       COUNT(*) AS trades,
                       SUM(CASE WHEN pnl > 0 THEN 1 ELSE 0 END) AS wins,
                       AVG(pnl) AS avg_pnl,
                       AVG(grade) AS avg_grade,
                       AVG(r_multiple) AS avg_r
                FROM trades
                WHERE regime != ''
                GROUP BY regime
                """
            ).fetchall()
        return [dict(r) for r in rows]

    def rolling_performance(self, last_n: int = 20) -> dict[str, Any]:
        trades = self.recent_trades(last_n)
        if not trades:
            return {"trades": 0, "win_rate": 0, "avg_grade": 0, "avg_r": 0}
        wins = sum(1 for t in trades if float(t.get("pnl", 0)) > 0)
        return {
            "trades": len(trades),
            "win_rate": wins / len(trades),
            "avg_grade": sum(float(t.get("grade", 0)) for t in trades) / len(trades),
            "avg_r": sum(float(t.get("r_multiple", 0)) for t in trades) / len(trades),
            "total_pnl": sum(float(t.get("pnl", 0)) for t in trades),
        }
