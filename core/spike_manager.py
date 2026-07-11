"""Gold volatility spike detection and trade management."""

from __future__ import annotations

from typing import Any

import pandas as pd

from core.indicators import IndicatorEngine


class SpikeManager:
    """Detect fast gold moves and tighten risk during spikes."""

    def __init__(self, atr_spike_mult: float = 2.5) -> None:
        self.atr_spike_mult = atr_spike_mult
        self.indicators = IndicatorEngine()

    def detect(self, df_1h: pd.DataFrame, price: float | None = None) -> dict[str, Any]:
        """
        Check if current conditions indicate a volatility spike.

        Returns:
            ``is_spike``, ``atr_ratio``, ``bar_range_ratio``, ``action``.
        """
        if df_1h is None or len(df_1h) < 20:
            return {"is_spike": False, "atr_ratio": 1.0, "bar_range_ratio": 1.0, "action": "normal"}

        enriched = self.indicators.enrich(df_1h.copy())
        atr = enriched["atr14"].astype(float)
        atr_now = float(atr.iloc[-1] or 0.0)
        atr_mean = float(atr.rolling(20, min_periods=10).mean().iloc[-1] or atr_now)
        atr_ratio = atr_now / max(atr_mean, 1e-9)

        last = enriched.iloc[-1]
        bar_range = float(last["high"]) - float(last["low"])
        avg_range = float(
            (enriched["high"] - enriched["low"]).rolling(10, min_periods=5).mean().iloc[-1]
            or bar_range
        )
        bar_range_ratio = bar_range / max(avg_range, 1e-9)

        is_spike = atr_ratio >= self.atr_spike_mult or bar_range_ratio >= 2.0
        action = "halt_entries" if is_spike and atr_ratio >= 3.0 else (
            "tighten_stops" if is_spike else "normal"
        )

        return {
            "is_spike": is_spike,
            "atr_ratio": round(atr_ratio, 3),
            "bar_range_ratio": round(bar_range_ratio, 3),
            "action": action,
            "price": price,
        }

    def adjust_stop(
        self,
        sl: float,
        entry: float,
        direction: str,
        spike: dict[str, Any],
    ) -> float:
        """Tighten stop during spike conditions."""
        if not spike.get("is_spike") or spike.get("action") != "tighten_stops":
            return sl
        risk = abs(entry - sl)
        tighten = risk * 0.25
        if direction == "LONG":
            return sl + tighten
        return sl - tighten
