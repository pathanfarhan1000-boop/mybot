"""Signal scorecard and learning state persistence."""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from typing import Any

from core.skill_grader import SkillGrader
from core.trade_journal import TradeJournal


class SignalScorecard:
    """Track prediction accuracy and regime weights over time."""

    DEFAULT_WEIGHTS = {
        "trending": 1.0,
        "ranging": 1.0,
        "volatile": 1.0,
        "transitional": 1.0,
    }

    def __init__(self, state_path: str = "data/learning_state.json") -> None:
        self.state_path = state_path
        self.journal = TradeJournal()
        self.grader = SkillGrader()
        os.makedirs(os.path.dirname(state_path) or ".", exist_ok=True)

    def load_state(self) -> dict[str, Any]:
        if not os.path.isfile(self.state_path):
            return self._default_state()
        try:
            with open(self.state_path, encoding="utf-8") as fp:
                data = json.load(fp)
            if isinstance(data, dict):
                return {**self._default_state(), **data}
        except (json.JSONDecodeError, OSError):
            pass
        return self._default_state()

    def save_state(self, state: dict[str, Any]) -> None:
        state["updated_at"] = datetime.now(timezone.utc).isoformat()
        tmp = self.state_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fp:
            json.dump(state, fp, indent=2)
        os.replace(tmp, self.state_path)

    def _default_state(self) -> dict[str, Any]:
        return {
            "regime_weights": dict(self.DEFAULT_WEIGHTS),
            "total_graded": 0,
            "skill_wins": 0,
            "luck_wins": 0,
            "bad_luck": 0,
            "bad_skill": 0,
            "last_promoted_params": {},
            "performance_alerts": [],
        }

    def record_close(self, record: dict[str, Any]) -> dict[str, Any]:
        """Grade trade, update weights, persist learning state."""
        grade = self.grader.grade_trade(record)
        state = self.load_state()
        weights = state.get("regime_weights", dict(self.DEFAULT_WEIGHTS))
        regime = grade.get("regime", "transitional")
        state["regime_weights"] = self.grader.update_regime_weights(
            weights, regime, grade["grade"],
        )
        state["total_graded"] = int(state.get("total_graded", 0)) + 1
        label = grade.get("label", "")
        if label in state:
            state[label] = int(state.get(label, 0)) + 1

        self.journal.log_close(record, grade)
        perf = self.journal.rolling_performance(20)
        if perf["trades"] >= 10 and perf["win_rate"] < 0.35:
            alert = f"Performance decay: WR {perf['win_rate']*100:.0f}% over last {perf['trades']} trades"
            alerts = list(state.get("performance_alerts", []))
            if not alerts or alerts[-1] != alert:
                alerts.append(alert)
                state["performance_alerts"] = alerts[-5:]

        self.save_state(state)
        return {**grade, "regime_weights": state["regime_weights"]}

    def regime_weights(self) -> dict[str, float]:
        return self.load_state().get("regime_weights", dict(self.DEFAULT_WEIGHTS))

    def weekly_summary(self) -> str:
        """Generate markdown weekly review for Claude or human."""
        perf = self.journal.rolling_performance(50)
        by_regime = self.journal.stats_by_regime()
        state = self.load_state()
        lines = [
            f"# Weekly Review — {datetime.now(timezone.utc).strftime('%Y-%m-%d')}",
            "",
            "## Rolling Performance (last 50 trades)",
            f"- Trades: {perf['trades']}",
            f"- Win rate: {perf.get('win_rate', 0)*100:.1f}%",
            f"- Avg grade: {perf.get('avg_grade', 0):.2f}",
            f"- Avg R: {perf.get('avg_r', 0):.2f}",
            f"- Total PnL: {perf.get('total_pnl', 0):+.2f}",
            "",
            "## Regime Weights",
        ]
        for k, v in state.get("regime_weights", {}).items():
            lines.append(f"- {k}: {v:.3f}")
        lines.append("")
        lines.append("## By Regime")
        for row in by_regime:
            wr = (row["wins"] / row["trades"] * 100) if row["trades"] else 0
            lines.append(
                f"- {row['regime']}: {row['trades']} trades, WR {wr:.0f}%, "
                f"avg PnL {row['avg_pnl']:+.2f}, avg grade {row['avg_grade']:.2f}"
            )
        lines.append("")
        lines.append("## Grade Distribution")
        lines.append(f"- Skill wins: {state.get('skill_wins', 0)}")
        lines.append(f"- Luck wins: {state.get('luck_wins', 0)}")
        lines.append(f"- Bad luck: {state.get('bad_luck', 0)}")
        lines.append(f"- Bad skill: {state.get('bad_skill', 0)}")
        if state.get("performance_alerts"):
            lines.append("")
            lines.append("## Alerts")
            for a in state["performance_alerts"]:
                lines.append(f"- {a}")
        return "\n".join(lines) + "\n"

    def write_weekly_review(self, path: str = "data/weekly_review.md") -> str:
        text = self.weekly_summary()
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w", encoding="utf-8") as fp:
            fp.write(text)
        return text
