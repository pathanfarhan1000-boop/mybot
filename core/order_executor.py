"""XAU/USD paper order execution."""

from __future__ import annotations

import time
from typing import Any

from config import Config
from core.risk_manager import RiskManager
from utils.logger import get_logger

log = get_logger("order_executor")


class OrderExecutor:
    """Simulated forex fills with spread-adjusted entry."""

    def __init__(self, cfg: Config, risk: RiskManager) -> None:
        self.cfg = cfg
        self.risk = risk

    def execute(self, signal: dict[str, Any]) -> dict[str, Any] | None:
        """
        Record a paper trade from a structured signal.

        Args:
            signal: Must include direction, qty, price hints, SL/TP metadata.

        Returns:
            Paper position stub or ``None`` on failure.
        """

        spread = max(0.0, self.cfg.FOREX_SPREAD)
        entry = float(signal["entry"])
        direction = signal["direction"]
        half = spread / 2.0
        fill_entry = entry + half if direction == "LONG" else entry - half
        signal = {**signal, "fill_entry": fill_entry, "spread": spread}

        risk_mult = float(signal.get("_risk_mult", 1.0))
        if risk_mult != 1.0 and signal.get("qty"):
            cap = float(self.risk.bot_state.get("capital", self.cfg.CAPITAL))
            sl = float(signal["sl"])
            adj_risk = self.risk.effective_risk_with_adjustments(regime_mult=risk_mult)
            qty, _ = self.risk.position_size(entry, sl, cap, risk_pct=adj_risk)
            if qty > 0:
                signal["qty"] = qty

        stub = {
            "paper": True,
            "instrument": "XAU/USD",
            "yahoo_symbol": self.cfg.FOREX_YAHOO_SYMBOL,
            "signal": signal,
            "status": "open",
            "hit_t1": False,
            "hit_t2": False,
            "opened_at": time.time(),
            "ts": time.time(),
        }
        log.info(
            "PAPER %s %.2f lots @ %.2f (mid %.2f) SL %.2f",
            direction,
            signal["qty"],
            fill_entry,
            entry,
            signal["sl"],
        )
        self.risk.bot_state["daily_trades"] = int(self.risk.bot_state.get("daily_trades", 0)) + 1
        self.risk.bot_state.setdefault("open_positions", []).append(stub)
        return stub
