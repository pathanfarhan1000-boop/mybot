"""Market regime detection for strategy routing and adaptive weights."""

from __future__ import annotations

from typing import Any

import pandas as pd

from core.indicators import IndicatorEngine


class RegimeClassifier:
    """Classify market into trending / ranging / volatile / transitional."""

    TRENDING = "trending"
    RANGING = "ranging"
    VOLATILE = "volatile"
    TRANSITIONAL = "transitional"

    def __init__(self) -> None:
        self.indicators = IndicatorEngine()

    def classify(self, df_1h: pd.DataFrame) -> dict[str, Any]:
        """
        Detect regime from 1H OHLCV.

        Returns:
            Dict with ``regime``, ``adx``, ``atr_ratio``, ``confidence``.
        """
        if df_1h is None or len(df_1h) < 50:
            return {
                "regime": self.TRANSITIONAL,
                "adx": 0.0,
                "atr_ratio": 1.0,
                "confidence": 0.0,
            }

        enriched = self.indicators.enrich(df_1h.copy())
        last = enriched.iloc[-1]
        adx = float(last.get("adx14", 0.0) or 0.0)
        atr = enriched["atr14"].astype(float)
        atr_mean = float(atr.rolling(50, min_periods=20).mean().iloc[-1] or atr.iloc[-1])
        atr_now = float(atr.iloc[-1] or 0.0)
        atr_ratio = atr_now / max(atr_mean, 1e-9)

        if atr_ratio >= 2.0:
            regime = self.VOLATILE
            confidence = min(1.0, (atr_ratio - 1.5) / 1.5)
        elif adx >= 30 and atr_ratio < 1.5:
            regime = self.TRENDING
            confidence = min(1.0, (adx - 25) / 15)
        elif adx < 20:
            regime = self.RANGING
            confidence = min(1.0, (20 - adx) / 15)
        else:
            regime = self.TRANSITIONAL
            confidence = 0.5

        return {
            "regime": regime,
            "adx": round(adx, 2),
            "atr_ratio": round(atr_ratio, 3),
            "confidence": round(confidence, 3),
        }
