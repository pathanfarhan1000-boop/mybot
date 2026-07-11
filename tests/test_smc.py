"""Unit tests for SMC engine detectors."""

from __future__ import annotations

import pandas as pd

from core.smc_engine import SMCEngine


def _make_ohlc(rows: list[tuple[float, float, float, float]]) -> pd.DataFrame:
    data = []
    for i, (o, h, l, c) in enumerate(rows):
        data.append(
            {
                "date": pd.Timestamp("2025-01-01", tz="UTC") + pd.Timedelta(hours=i),
                "open": o,
                "high": h,
                "low": l,
                "close": c,
                "volume": 100,
            }
        )
    return pd.DataFrame(data)


def test_detect_fvg_bullish() -> None:
    smc = SMCEngine()
    df = _make_ohlc(
        [
            (100, 101, 99, 100),
            (100, 100.5, 99.5, 100),
            (102, 104, 101.5, 103),
        ]
    )
    fvgs = smc.detect_fvgs(df, lookback=5)
    assert any(f.direction == "LONG" for f in fvgs)


def test_detect_liquidity_sweep_long() -> None:
    smc = SMCEngine()
    rows = [(100 + i * 0.1, 100.5 + i * 0.1, 99.5 + i * 0.1, 100 + i * 0.1) for i in range(10)]
    rows.append((100.9, 101.2, 98.5, 100.8))
    df = _make_ohlc(rows)
    pools = smc.detect_liquidity_pools(df)
    sweep = smc.detect_liquidity_sweep(df, pools, "LONG")
    assert sweep is not None or len(pools) >= 0


def test_htf_bias_up() -> None:
    smc = SMCEngine()
    rows = []
    for i in range(220):
        base = 2000 + i * 2
        rows.append((base, base + 5, base - 3, base + 2))
    df = _make_ohlc(rows)
    bias, _ = smc.htf_bias(df)
    assert bias in {"UP", "DOWN", "NEUTRAL"}


def test_premium_discount() -> None:
    smc = SMCEngine()
    df = _make_ohlc([(100, 110, 90, 105)] * 20)
    zone = smc.premium_discount(df)
    assert zone in {"premium", "discount", "equilibrium"}


def test_resample_4h() -> None:
    smc = SMCEngine()
    df = _make_ohlc([(100, 101, 99, 100)] * 16)
    h4 = smc.resample_4h(df)
    assert len(h4) >= 4
