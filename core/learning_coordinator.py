"""Coordinates auto-learn layer: regime routing, evidence, spikes, journaling."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import pandas as pd

from config import Config
from core.evidence_engine import EvidenceEngine
from core.regime_classifier import RegimeClassifier
from core.signal_scorecard import SignalScorecard
from core.skipped_signals import SkippedSignalsLog
from core.spike_manager import SpikeManager
from core.strategy_router import StrategyRouter
from core.trade_journal import TradeJournal


class LearningCoordinator:
    """Execution-plane learning hooks (fast, no LLM)."""

    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self.enabled = cfg.AUTO_LEARN_ENABLED
        self.router = StrategyRouter(cfg)
        self.evidence = EvidenceEngine(cfg)
        self.spike = SpikeManager(cfg.SPIKE_ATR_MULT)
        self.regime = RegimeClassifier()
        self.skipped = SkippedSignalsLog()
        self.journal = TradeJournal()
        self.scorecard = SignalScorecard()

    def regime_weights(self) -> dict[str, float]:
        if not self.enabled:
            return SignalScorecard.DEFAULT_WEIGHTS
        return self.scorecard.regime_weights()

    def pre_evaluate(
        self,
        df_1h: pd.DataFrame,
        price: float | None,
    ) -> dict[str, Any]:
        """Run regime routing and spike checks before signal evaluation."""
        if not self.enabled:
            return {
                "allow_trade": True,
                "regime": "transitional",
                "strategy": self.cfg.strategy_mode_label(),
                "min_score_adj": 0,
                "risk_mult": 1.0,
                "spike": {"is_spike": False, "action": "normal"},
            }

        route = self.router.route(df_1h, self.regime_weights())
        spike = self.spike.detect(df_1h, price)
        allow = route["allow_trade"] and spike["action"] != "halt_entries"
        return {**route, "spike": spike, "allow_trade": allow}

    def build_features(
        self,
        df_1h: pd.DataFrame,
        df_1d: pd.DataFrame,
        df_4h: pd.DataFrame,
        pre: dict[str, Any],
        sentiment: dict[str, Any] | None,
        session_ok: bool,
        sig: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Snapshot features at signal time for journal and grading."""
        regime_data = pre.get("regime_data") or self.regime.classify(df_1h)
        features: dict[str, Any] = {
            "regime": pre.get("regime", regime_data.get("regime")),
            "adx": regime_data.get("adx"),
            "atr_ratio": regime_data.get("atr_ratio"),
            "strategy_routed": pre.get("strategy"),
            "risk_mult": pre.get("risk_mult", 1.0),
            "min_score_adj": pre.get("min_score_adj", 0),
            "spike": pre.get("spike", {}),
            "session_ok": session_ok,
            "sentiment_score": (sentiment or {}).get("score", 0),
            "smc_require_sweep": self.cfg.SMC_REQUIRE_SWEEP,
            "smc_min_score": self.cfg.SMC_MIN_SCORE,
            "ts": datetime.now(timezone.utc).isoformat(),
        }
        if sig:
            smc = sig.get("smc") or {}
            features["htf_bias"] = smc.get("bias")
            features["direction"] = sig.get("direction")
            features["score"] = sig.get("score")
            if self.cfg.EVIDENCE_GATE_ENABLED:
                ev = self.evidence.score_setup(
                    df_1d, df_4h, df_1h,
                    sig["direction"],
                    smc_info=smc,
                    sentiment=sentiment,
                    session_ok=session_ok,
                )
                features["evidence"] = ev
        return features

    def post_signal(
        self,
        sig: dict[str, Any],
        features: dict[str, Any],
        position: dict[str, Any],
    ) -> None:
        """Log entry to journal after execution."""
        if not self.enabled:
            return
        sig["features"] = features
        position["signal"] = sig
        self.journal.log_entry(position, features)

    def log_skip(
        self,
        reason: str,
        pre: dict[str, Any],
        price: float | None = None,
        extra: dict[str, Any] | None = None,
    ) -> None:
        if not self.enabled:
            return
        features = {"regime": pre.get("regime"), **(extra or {})}
        self.skipped.log(reason, regime=pre.get("regime", ""), price=price, features=features)
        self.journal.log_skipped(reason, regime=pre.get("regime", ""), features=features)

    def apply_evidence_gate(self, features: dict[str, Any]) -> tuple[bool, str]:
        """Optional evidence confidence gate."""
        if not self.enabled or not self.cfg.EVIDENCE_GATE_ENABLED:
            return True, ""
        ev = features.get("evidence") or {}
        if ev.get("passes", True):
            return True, ""
        return False, f"evidence confidence {ev.get('weighted_confidence', 0):.2f} < {ev.get('min_evidence', 0.45)}"

    def effective_min_score(self, pre: dict[str, Any]) -> int:
        """Regime-adjusted minimum SMC score."""
        return self.cfg.SMC_MIN_SCORE + int(pre.get("min_score_adj", 0))
