"""Swing detection and Fibonacci levels with optional confluence search."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from core.indicators import IndicatorEngine


class FibonacciEngine:
    """ATR-filtered swing detection and retracement/extension mapping."""

    _RETRACE = (0.0, 0.236, 0.382, 0.5, 0.618, 0.786, 1.0)
    _EXT = (1.272, 1.414, 1.618, 2.0, 2.618)

    def __init__(self) -> None:
        self._indicators = IndicatorEngine()

    def detect_swings(self, df: pd.DataFrame, lookback: int = 20) -> dict[str, Any]:
        """
        ZigZag-style pivots filtered by ATR magnitude.

        Args:
            df: OHLCV frame sorted ascending by time.
            lookback: Bars used for pivot confirmation.

        Returns:
            Swing high/low with dates and inferred trend.
        """

        if df is None or len(df) < lookback + 5:
            return {
                "swing_high": float("nan"),
                "swing_low": float("nan"),
                "high_date": "",
                "low_date": "",
                "trend": "NEUTRAL",
            }

        work = df.copy().reset_index(drop=True)
        if len(work) > 500:
            work = work.iloc[-500:].reset_index(drop=True)
        atr = self._indicators.atr(work, 14)

        highs = work["high"].astype(float).values
        lows = work["low"].astype(float).values
        dates = work["date"].astype(str).values

        pivot_highs: list[tuple[int, float]] = []
        pivot_lows: list[tuple[int, float]] = []

        for i in range(lookback, len(work) - lookback):
            window_h = highs[i - lookback : i + lookback + 1]
            window_l = lows[i - lookback : i + lookback + 1]
            if highs[i] == window_h.max():
                pivot_highs.append((i, highs[i]))
            if lows[i] == window_l.min():
                pivot_lows.append((i, lows[i]))

        def filter_pivots(pivots: list[tuple[int, float]], is_high: bool) -> list[tuple[int, float]]:
            if not pivots:
                return []
            pivots = sorted(pivots, key=lambda x: x[0])
            confirmed: list[tuple[int, float]] = []
            last_val = pivots[0][1]
            last_idx = pivots[0][0]
            for idx, val in pivots[1:]:
                a = atr.iloc[last_idx] if last_idx < len(atr) else atr.iloc[-1]
                mult = 1.5 * float(a) if pd.notna(a) else abs(last_val) * 0.002
                diff = (val - last_val) if is_high else (last_val - val)
                if diff >= mult:
                    confirmed.append((last_idx, last_val))
                    last_idx, last_val = idx, val
            confirmed.append((last_idx, last_val))
            return confirmed

        ph = filter_pivots(pivot_highs, True)
        pl = filter_pivots(pivot_lows, False)

        swing_high = float(ph[-1][1]) if ph else float(highs[-1])
        swing_low = float(pl[-1][1]) if pl else float(lows[-1])
        high_date = str(dates[ph[-1][0]]) if ph else str(dates[-1])
        low_date = str(dates[pl[-1][0]]) if pl else str(dates[-1])

        trend = "UP" if swing_high >= swing_low and work["close"].iloc[-1] >= swing_low else "DOWN"

        return {
            "swing_high": swing_high,
            "swing_low": swing_low,
            "high_date": high_date,
            "low_date": low_date,
            "trend": trend,
        }

    def calc_fib_levels(self, swing_high: float, swing_low: float) -> dict[float, float]:
        """
        Build retracement + extension price map.

        Args:
            swing_high: Upper swing.
            swing_low: Lower swing.

        Returns:
            Mapping ratio → price (retracements & extensions).
        """

        lo = min(swing_high, swing_low)
        hi = max(swing_high, swing_low)
        diff = hi - lo
        levels: dict[float, float] = {}
        for r in self._RETRACE:
            levels[r] = hi - diff * r
        for e in self._EXT:
            levels[e] = hi + diff * (e - 1.0)
        return levels

    def find_confluence_zone(
        self,
        price: float,
        fib_levels: dict[float, float],
        tolerance: float = 0.012,
    ) -> dict[str, Any] | None:
        """
        Locate nearest Fib level within relative tolerance.

        Args:
            price: Reference price.
            fib_levels: Ratio → price map.
            tolerance: Relative band (e.g. 0.012 = 1.2%).

        Returns:
            Confluence metadata or ``None``.
        """

        best: tuple[float, float, float] | None = None
        for ratio, lvl in fib_levels.items():
            dist = abs(price - lvl) / max(price, 1e-9)
            if dist <= tolerance:
                if best is None or dist < best[0]:
                    best = (dist, ratio, lvl)
        if best is None:
            return None
        dist_pct, ratio, lvl = best
        label = f"{ratio * 100:g}%" if ratio <= 1 else f"ext {ratio}"
        return {
            "ratio": ratio,
            "label": label,
            "price": lvl,
            "distance_pct": dist_pct * 100.0,
            "multi_tf_confluence": False,
        }
