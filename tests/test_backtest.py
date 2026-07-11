"""Smoke tests for backtest engine."""

from __future__ import annotations

from pathlib import Path

import pytest

from config import Config
from core.backtester import BacktestEngine


@pytest.mark.skipif(
    not Path("data/gc_1h.json").is_file(),
    reason="Run backtest once to cache data/gc_1h.json",
)
def test_backtest_runs_on_cached_data() -> None:
    cfg = Config.from_env()
    result = BacktestEngine(cfg).load_cached("data/gc_1h.json", "data/gc_1d.json")
    assert result.total_trades >= 0
    assert result.final_capital > 0
