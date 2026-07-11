"""Persistent JSON state with atomic writes."""

from __future__ import annotations

import json
import os
import tempfile
from datetime import date
from typing import Any


class StateManager:
    """Load/save bot state to JSON using atomic rename."""

    def __init__(self, path: str = "data/state.json") -> None:
        self.path = path
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)

    def save(self, state: dict[str, Any]) -> None:
        """
        Persist state atomically (temp file + replace).

        Args:
            state: Serializable mapping to persist.
        """

        directory = os.path.dirname(self.path) or "."
        os.makedirs(directory, exist_ok=True)
        fd, tmp_path = tempfile.mkstemp(
            prefix="state_", suffix=".json", dir=directory
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fp:
                json.dump(state, fp, indent=2, sort_keys=True)
                fp.flush()
                os.fsync(fp.fileno())
            os.replace(tmp_path, self.path)
        except Exception:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
            raise

    def load(self) -> dict[str, Any]:
        """
        Load state from disk or return defaults if missing/corrupt.

        Returns:
            Bot state dictionary.
        """

        if not os.path.isfile(self.path):
            return self.get_default_state()
        try:
            with open(self.path, encoding="utf-8") as fp:
                data = json.load(fp)
            if not isinstance(data, dict):
                return self.get_default_state()
            return data
        except (json.JSONDecodeError, OSError):
            return self.get_default_state()

    def get_default_state(self) -> dict[str, Any]:
        """Fresh default state for a new session."""

        return {
            "date": str(date.today()),
            "daily_pnl": 0.0,
            "daily_trades": 0,
            "open_positions": [],
            "closed_trades": [],
            "is_paused": False,
            "last_signal_time": None,
            "total_trades": 0,
            "total_wins": 0,
            "capital": 50000.0,
            "win_rate": 0.45,
            "avg_rr": 1.8,
            "tick_size": 1.0,
            "peak_equity": 50000.0,
        }
