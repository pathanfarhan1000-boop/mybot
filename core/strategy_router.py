"""Regime-based strategy routing (Abdrakib-style multi-strategy)."""

from __future__ import annotations

from typing import Any

import pandas as pd

from config import Config
from core.regime_classifier import RegimeClassifier


class StrategyRouter:
    """Select strategy mode and risk adjustments by market regime."""

    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self.regime = RegimeClassifier()

    def route(
        self,
        df_1h: pd.DataFrame,
        regime_weights: dict[str, float] | None = None,
    ) -> dict[str, Any]:
        """
        Decide which strategy path to use.

        Returns:
            ``strategy``, ``regime``, ``min_score_adj``, ``risk_mult``, ``allow_trade``.
        """
        data = self.regime.classify(df_1h)
        regime = data["regime"]
        weights = regime_weights or {}
        regime_mult = weights.get(regime, 1.0)

        base_mode = self.cfg.strategy_mode_label()
        min_score_adj = 0
        risk_mult = regime_mult
        allow_trade = True
        strategy = base_mode

        if regime == RegimeClassifier.VOLATILE:
            min_score_adj = 2
            risk_mult *= 0.5
            if data["atr_ratio"] >= 2.5:
                allow_trade = False
                strategy = "skip"
        elif regime == RegimeClassifier.RANGING:
            if base_mode in {"smc_scalp", "scalp", "smc"}:
                strategy = "swing"
            min_score_adj = 1
        elif regime == RegimeClassifier.TRENDING:
            strategy = "smc_scalp" if base_mode in {"smc_scalp", "scalp", "smc"} else "swing"
            risk_mult *= min(1.2, regime_mult)
        else:
            min_score_adj = 1
            risk_mult *= 0.85

        return {
            "strategy": strategy,
            "regime": regime,
            "regime_data": data,
            "min_score_adj": min_score_adj,
            "risk_mult": round(risk_mult, 3),
            "allow_trade": allow_trade,
        }
