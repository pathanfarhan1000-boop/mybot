"""HydraQuant-style evidence sub-scoring for SMC setups."""

from __future__ import annotations

from typing import Any

import pandas as pd

from config import Config
from core.regime_classifier import RegimeClassifier
from core.smc_engine import SMCEngine


# Regime-adaptive weights (sum to 1.0 per regime)
_REGIME_WEIGHTS: dict[str, dict[str, float]] = {
    "trending": {
        "bias": 0.25,
        "sweep": 0.20,
        "structure": 0.20,
        "displacement": 0.15,
        "session": 0.10,
        "macro": 0.10,
    },
    "ranging": {
        "bias": 0.10,
        "sweep": 0.30,
        "structure": 0.15,
        "displacement": 0.10,
        "session": 0.20,
        "macro": 0.15,
    },
    "volatile": {
        "bias": 0.15,
        "sweep": 0.15,
        "structure": 0.10,
        "displacement": 0.10,
        "session": 0.25,
        "macro": 0.25,
    },
    "transitional": {
        "bias": 0.20,
        "sweep": 0.20,
        "structure": 0.15,
        "displacement": 0.15,
        "session": 0.15,
        "macro": 0.15,
    },
}


class EvidenceEngine:
    """Decompose SMC signal into weighted sub-scores."""

    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self.smc = SMCEngine()
        self.regime = RegimeClassifier()

    def score_setup(
        self,
        df_1d: pd.DataFrame,
        df_4h: pd.DataFrame,
        df_1h: pd.DataFrame,
        direction: str,
        smc_info: dict[str, Any] | None = None,
        sentiment: dict[str, Any] | None = None,
        session_ok: bool = True,
    ) -> dict[str, Any]:
        """
        Score six evidence dimensions and synthesize weighted confidence.

        Returns:
            Sub-scores, weighted total, regime, and pass/fail vs min threshold.
        """
        regime_data = self.regime.classify(df_1h)
        regime = regime_data["regime"]
        weights = _REGIME_WEIGHTS.get(regime, _REGIME_WEIGHTS["transitional"])

        bias, _ = self.smc.htf_bias(
            df_1d,
            df_4h if self.cfg.SMC_USE_H4_BIAS else None,
        )
        expected_bias = "UP" if direction == "LONG" else "DOWN"
        bias_score = 1.0 if bias == expected_bias else (0.3 if bias == "NEUTRAL" else 0.0)

        smc = smc_info or {}
        sweep_score = 1.0 if smc.get("sweep") else 0.0
        structure_score = 1.0 if smc.get("structure") else 0.0
        displacement_score = 1.0 if any(
            r.lower().find("displacement") >= 0 for r in smc.get("reasons", [])
        ) else 0.0
        session_score = 1.0 if session_ok else 0.0

        sent = sentiment or {}
        sent_score = float(sent.get("score", 0.0))
        if direction == "LONG":
            macro_score = max(0.0, min(1.0, 0.5 + sent_score * 0.5))
        else:
            macro_score = max(0.0, min(1.0, 0.5 - sent_score * 0.5))

        sub_scores = {
            "bias": round(bias_score, 3),
            "sweep": round(sweep_score, 3),
            "structure": round(structure_score, 3),
            "displacement": round(displacement_score, 3),
            "session": round(session_score, 3),
            "macro": round(macro_score, 3),
        }

        weighted = sum(sub_scores[k] * weights[k] for k in sub_scores)
        min_evidence = 0.45
        return {
            "sub_scores": sub_scores,
            "weights": weights,
            "weighted_confidence": round(weighted, 3),
            "regime": regime,
            "regime_data": regime_data,
            "passes": weighted >= min_evidence,
            "min_evidence": min_evidence,
        }
