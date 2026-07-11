"""Tests for auto-learn modules."""

from __future__ import annotations

import pandas as pd

from config import Config
from core.regime_classifier import RegimeClassifier
from core.skill_grader import SkillGrader
from core.walk_forward import WalkForwardValidator


def _sample_ohlcv(n: int = 80) -> pd.DataFrame:
    import numpy as np

    dates = pd.date_range("2024-01-01", periods=n, freq="h")
    close = 2000 + np.cumsum(np.random.randn(n) * 2)
    return pd.DataFrame({
        "date": dates,
        "open": close - 1,
        "high": close + 3,
        "low": close - 3,
        "close": close,
        "volume": 1000,
    })


def test_regime_classifier_returns_dict():
    clf = RegimeClassifier()
    result = clf.classify(_sample_ohlcv())
    assert "regime" in result
    assert result["regime"] in {"trending", "ranging", "volatile", "transitional"}


def test_skill_grader_skill_win():
    grader = SkillGrader()
    record = {
        "pnl": 50.0,
        "signal": {
            "direction": "LONG",
            "entry": 2000.0,
            "fill_entry": 2000.15,
            "sl": 1995.0,
            "qty": 0.01,
            "smc": {"bias": "UP", "sweep": "SSL"},
            "features": {"regime": "trending", "htf_bias": "UP"},
        },
    }
    grade = grader.grade_trade(record)
    assert grade["label"] == "skill_win"
    assert grade["grade"] == 1.0


def test_walk_forward_split():
    df = _sample_ohlcv(100)
    wfo = WalkForwardValidator(train_pct=0.70)
    train, test, _, _ = wfo.split_frames(df, None)
    assert len(train) == 70
    assert len(test) == 30


def test_config_auto_learn_defaults():
    cfg = Config.from_env()
    assert hasattr(cfg, "AUTO_LEARN_ENABLED")
    assert hasattr(cfg, "DRAWDOWN_HALT_PCT")
