"""Paper position lifecycle: SL/TP, trailing stops, and PnL for XAU/USD."""

from __future__ import annotations

import time
from typing import Any, Callable

from config import Config
from core.risk_manager import RiskManager
from core.signal_scorecard import SignalScorecard
from utils.logger import get_logger

log = get_logger("position_manager")


class PositionManager:
    """Monitor open forex paper positions and realize PnL on exit."""

    def __init__(
        self,
        cfg: Config,
        risk: RiskManager,
        alert_callback: Callable[[str], None] | None = None,
        scorecard: SignalScorecard | None = None,
    ) -> None:
        self.cfg = cfg
        self.risk = risk
        self._alert = alert_callback or (lambda _msg: None)
        self.scorecard = scorecard if scorecard is not None else (
            SignalScorecard() if cfg.AUTO_LEARN_ENABLED else None
        )

    def _signal(self, pos: dict[str, Any]) -> dict[str, Any]:
        return pos.get("signal") or pos

    def _oz_multiplier(self, qty: float) -> float:
        cap = float(self.risk.bot_state.get("capital", self.cfg.CAPITAL))
        if self.risk._micro_mode(cap):
            return qty
        return qty * self.cfg.FOREX_OZ_PER_LOT

    def _pnl(self, direction: str, entry: float, exit_px: float, qty: float) -> float:
        units = self._oz_multiplier(qty)
        if direction == "LONG":
            return (exit_px - entry) * units
        return (entry - exit_px) * units

    def _apply_exit(
        self,
        pos: dict[str, Any],
        exit_px: float,
        reason: str,
        state: dict[str, Any],
    ) -> dict[str, Any]:
        sig = self._signal(pos)
        direction = sig["direction"]
        entry = float(sig.get("fill_entry") or sig["entry"])
        qty = float(sig["qty"])
        pnl = self._pnl(direction, entry, exit_px, qty)

        record = {
            **pos,
            "status": "closed",
            "exit_price": exit_px,
            "exit_reason": reason,
            "pnl": pnl,
            "closed_at": time.time(),
        }
        state["daily_pnl"] = float(state.get("daily_pnl", 0.0)) + pnl
        state["capital"] = float(state.get("capital", self.cfg.CAPITAL)) + pnl
        state["total_trades"] = int(state.get("total_trades", 0)) + 1
        if pnl > 0:
            state["total_wins"] = int(state.get("total_wins", 0)) + 1
        total = max(1, int(state.get("total_trades", 1)))
        state["win_rate"] = float(state.get("total_wins", 0)) / total
        state.setdefault("closed_trades", []).append(record)

        if self.scorecard is not None:
            grade = self.scorecard.record_close(record)
            record["grade"] = grade
            log.info(
                "Trade graded: %s (%.1f) thesis_held=%s regime=%s",
                grade.get("label"),
                grade.get("grade", 0),
                grade.get("thesis_held"),
                grade.get("regime"),
            )

        equity = float(state.get("capital", self.cfg.CAPITAL))
        if equity >= self.cfg.TARGET_CAPITAL and not state.get("goal_reached"):
            state["goal_reached"] = True
            state["is_paused"] = True
            prog = self.cfg.growth_progress(equity)
            self._alert(
                f"🎯 GOAL HIT! ${prog['current']:,.2f} reached "
                f"(target ${prog['target']:,.2f}). Bot paused."
            )

        log.info(
            "Closed %s %s @ %.2f | %s | PnL %.2f",
            direction,
            self.cfg.FOREX_YAHOO_SYMBOL,
            exit_px,
            reason,
            pnl,
        )
        self._alert(
            f"{'✅' if pnl >= 0 else '❌'} Closed {direction} | {reason}\n"
            f"Exit {exit_px:.2f} | PnL {pnl:+.2f} | Day {state['daily_pnl']:+.2f}"
        )
        return record

    def monitor(
        self,
        price: float | None,
        atr: float,
        state: dict[str, Any],
    ) -> list[dict[str, Any]]:
        """
        Update trailing stops and close positions that hit SL/TP.

        Returns:
            List of closed position records from this pass.
        """

        if price is None:
            return []

        tick = self.cfg.FOREX_TICK_SIZE
        open_list = list(state.get("open_positions", []))
        if not open_list:
            return []

        still_open: list[dict[str, Any]] = []
        closed: list[dict[str, Any]] = []

        for pos in open_list:
            sig = self._signal(pos)
            direction = sig["direction"]
            entry = float(sig.get("fill_entry") or sig["entry"])
            sl = float(sig.get("sl", entry))
            t1 = float(sig["t1"])
            t2 = float(sig["t2"])

            pos.setdefault("hit_t1", False)
            pos.setdefault("hit_t2", False)

            new_sl = self.risk.trailing_stop(
                price,
                entry,
                t1,
                t2,
                direction,
                pos,
                atr,
                tick_size=tick,
            )
            sig["sl"] = new_sl
            sl = new_sl

            exit_px: float | None = None
            reason = ""

            if direction == "LONG":
                if price <= sl:
                    exit_px, reason = sl, "SL"
                elif price >= (t1 if self.cfg.EXIT_AT_T1 else t2):
                    exit_px, reason = (t1 if self.cfg.EXIT_AT_T1 else t2), ("T1" if self.cfg.EXIT_AT_T1 else "T2")
            else:
                if price >= sl:
                    exit_px, reason = sl, "SL"
                elif price <= (t1 if self.cfg.EXIT_AT_T1 else t2):
                    exit_px, reason = (t1 if self.cfg.EXIT_AT_T1 else t2), ("T1" if self.cfg.EXIT_AT_T1 else "T2")

            if exit_px is not None:
                closed.append(self._apply_exit(pos, exit_px, reason, state))
            else:
                still_open.append(pos)

        state["open_positions"] = still_open
        return closed

    def open_count(self, state: dict[str, Any]) -> int:
        return len(state.get("open_positions", []))

    def can_open_new(self, state: dict[str, Any]) -> bool:
        return self.open_count(state) < self.cfg.MAX_OPEN_POSITIONS
