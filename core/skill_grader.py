"""Plimsoll-style skill-vs-luck trade grading."""

from __future__ import annotations

from typing import Any


class SkillGrader:
    """Grade closed trades: skill vs luck, not just PnL."""

    GRADE_SKILL_WIN = 1.0
    GRADE_LUCK_WIN = 0.3
    GRADE_BAD_LUCK = -0.3
    GRADE_BAD_SKILL = -1.0

    def grade_trade(self, record: dict[str, Any]) -> dict[str, Any]:
        """
        Grade a closed trade by whether the thesis held.

        Args:
            record: Closed position with signal metadata and exit info.

        Returns:
            Grade dict with ``grade``, ``thesis_held``, ``label``.
        """
        sig = record.get("signal") or record
        pnl = float(record.get("pnl", 0.0))
        smc = sig.get("smc") or {}
        features = sig.get("features") or {}

        direction = sig.get("direction", "")
        bias = smc.get("bias") or features.get("htf_bias", "")
        expected_bias = "UP" if direction == "LONG" else "DOWN"
        bias_correct = bias == expected_bias

        had_sweep = bool(smc.get("sweep"))
        sweep_required = features.get("smc_require_sweep", True)
        sweep_ok = had_sweep or not sweep_required

        regime_at_entry = features.get("regime", smc.get("regime", "transitional"))
        regime_at_exit = features.get("regime_at_exit", regime_at_entry)
        regime_held = regime_at_exit == regime_at_entry or regime_at_exit != "volatile"

        thesis_held = bias_correct and sweep_ok and regime_held
        won = pnl > 0

        if won and thesis_held:
            grade, label = self.GRADE_SKILL_WIN, "skill_win"
        elif won and not thesis_held:
            grade, label = self.GRADE_LUCK_WIN, "luck_win"
        elif not won and thesis_held:
            grade, label = self.GRADE_BAD_LUCK, "bad_luck"
        else:
            grade, label = self.GRADE_BAD_SKILL, "bad_skill"

        r_mult = 0.0
        entry = float(sig.get("fill_entry") or sig.get("entry", 0))
        sl = float(sig.get("sl", entry))
        risk_u = abs(entry - sl)
        if risk_u > 0:
            r_mult = round(pnl / (risk_u * float(sig.get("qty", 1))), 3)

        return {
            "grade": grade,
            "label": label,
            "thesis_held": thesis_held,
            "bias_correct": bias_correct,
            "sweep_ok": sweep_ok,
            "regime_held": regime_held,
            "r_multiple": r_mult,
            "regime": regime_at_entry,
        }

    def update_regime_weights(
        self,
        weights: dict[str, float],
        regime: str,
        grade: float,
        step: float = 0.05,
    ) -> dict[str, float]:
        """Adjust per-regime confidence multiplier from grade."""
        updated = dict(weights)
        key = regime if regime in updated else "transitional"
        updated[key] = max(0.5, min(1.5, updated.get(key, 1.0) * (1.0 + step * grade)))
        return updated
