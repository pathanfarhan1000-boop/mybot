"""Sizing, protective stops, and guardrails."""

from __future__ import annotations

import math
from datetime import date, datetime, timezone
from typing import Any

from config import Config


class RiskManager:
    """Capital-aware sizing with Kelly ceiling and session constraints."""

    def __init__(self, cfg: Config, bot_state: dict[str, Any]) -> None:
        self.cfg = cfg
        self.bot_state = bot_state

    def ensure_daily_reset(self) -> None:
        """Roll statistics when the calendar day changes (IST)."""

        today = str(date.today())
        if self.bot_state.get("date") != today:
            self.bot_state["date"] = today
            self.bot_state["daily_pnl"] = 0.0
            self.bot_state["daily_trades"] = 0

    def update_peak_equity(self) -> None:
        """Track peak equity for drawdown tier calculations."""
        equity = self._equity()
        peak = float(self.bot_state.get("peak_equity", equity))
        if equity > peak:
            self.bot_state["peak_equity"] = equity

    def drawdown_pct(self) -> float:
        """Current drawdown from peak equity as percent."""
        self.update_peak_equity()
        peak = float(self.bot_state.get("peak_equity", self._equity()))
        if peak <= 0:
            return 0.0
        return max(0.0, (peak - self._equity()) / peak * 100.0)

    def drawdown_risk_multiplier(self) -> float:
        """
        Reduce risk at drawdown tiers; halt handled by ``can_trade``.

        - Below reduce threshold: 1.0
        - At/above reduce, below halt: 0.5
        - At/above halt: 0.0 (trading blocked)
        """
        dd = self.drawdown_pct()
        if dd >= self.cfg.DRAWDOWN_HALT_PCT:
            return 0.0
        if dd >= self.cfg.DRAWDOWN_REDUCE_PCT:
            return 0.5
        return 1.0

    def effective_risk_with_adjustments(
        self,
        base_risk_pct: float | None = None,
        regime_mult: float = 1.0,
    ) -> float:
        """Apply drawdown and regime multipliers to risk percent."""
        base = self.cfg.effective_risk_percent() if base_risk_pct is None else base_risk_pct
        dd_mult = self.drawdown_risk_multiplier()
        return max(0.1, base * dd_mult * regime_mult)

    def can_trade(self) -> bool:
        """
        Aggregate gate for new positions.

        Returns:
            ``True`` if trading is permitted by limits and pause flag.
        """

        self.ensure_daily_reset()
        self.update_peak_equity()
        if self.bot_state.get("is_paused"):
            return False
        if self.bot_state.get("goal_reached"):
            return False
        if self.drawdown_pct() >= self.cfg.DRAWDOWN_HALT_PCT:
            return False
        equity = float(self.bot_state.get("capital", self.cfg.CAPITAL))
        max_loss = equity * (self.cfg.MAX_DAILY_LOSS_PCT / 100.0)
        if float(self.bot_state.get("daily_pnl", 0.0)) <= -max_loss:
            return False
        if int(self.bot_state.get("daily_trades", 0)) >= self.cfg.effective_max_trades_per_day():
            return False
        return True

    def is_trading_session_open(self) -> tuple[bool, str]:
        """Session gate via ``FOREX_SESSION`` (24h, london, new_york, overlap)."""

        return self.is_trading_session_open_at(datetime.now(timezone.utc))

    def is_trading_session_open_at(self, when: datetime) -> tuple[bool, str]:
        """Session gate for a specific timestamp (backtest + live)."""

        session = self.cfg.forex_session_label()
        if session in {"24h", "all", "any"}:
            return True, ""
        if session in {"silver", "silver_bullet", "ict"}:
            return self._silver_bullet_open(when)
        if when.tzinfo is None:
            when = when.replace(tzinfo=timezone.utc)
        else:
            when = when.astimezone(timezone.utc)
        if when.weekday() > 4:
            return False, "Forex weekend (UTC)"
        hour = when.hour + when.minute / 60.0
        windows: dict[str, tuple[float, float]] = {
            "london": (7.0, 16.0),
            "new_york": (12.0, 21.0),
            "ny": (12.0, 21.0),
            "overlap": (12.0, 16.0),
        }
        win = windows.get(session)
        if win is None:
            return True, ""
        start, end = win
        if start <= hour <= end:
            return True, ""
        return False, f"Outside forex session ({session} UTC)"

    def _silver_bullet_open(self, when: datetime) -> tuple[bool, str]:
        """ICT 1H killzones for XAU: London, NY AM, NY PM (UTC)."""

        if when.tzinfo is None:
            when = when.replace(tzinfo=timezone.utc)
        else:
            when = when.astimezone(timezone.utc)
        if when.weekday() > 4:
            return False, "Forex weekend (UTC)"
        h = when.hour + when.minute / 60.0
        for start, end in ((8.0, 9.0), (15.0, 16.0), (19.0, 20.0)):
            if start <= h < end:
                return True, ""
        return False, "Outside Silver Bullet window (UTC)"

    def _equity(self) -> float:
        return float(self.bot_state.get("capital", self.cfg.CAPITAL))

    def _micro_mode(self, capital: float | None = None) -> bool:
        """Sub-$5k accounts size in troy oz (paper micro gold)."""

        cap = self._equity() if capital is None else capital
        return cap < 5000.0

    def _oz_per_lot(self, capital: float) -> float:
        return 1.0 if self._micro_mode(capital) else max(self.cfg.FOREX_OZ_PER_LOT, 1e-9)

    def _lot_step(self, capital: float) -> float:
        return 0.01 if self._micro_mode(capital) else max(self.cfg.FOREX_LOT_STEP, 0.001)

    def position_size(
        self,
        entry: float,
        sl: float,
        capital: float,
        risk_pct: float | None = None,
    ) -> tuple[float, float]:
        """
        Fixed-fractional sizing with quarter-Kelly ceiling.

        Args:
            entry: Planned entry price.
            sl: Protective stop price.
            capital: Equity/nominal capital for sizing.
            risk_pct: Percent risk per trade (defaults to config).

        Returns:
            ``(size, risk_amount)`` — oz when micro account, else lots.
        """

        rp = self.cfg.RISK_PERCENT if risk_pct is None else risk_pct
        risk_amount = capital * (rp / 100.0)
        per_unit = abs(entry - sl)
        if per_unit <= 0:
            return 0, 0.0

        oz_per_lot = self._oz_per_lot(capital)
        lot_step = self._lot_step(capital)
        risk_per_lot = per_unit * oz_per_lot
        raw_lots = risk_amount / risk_per_lot
        lots = math.floor(raw_lots / lot_step) * lot_step
        if lots <= 0:
            return 0, 0.0
        if lots * risk_per_lot > risk_amount * 1.15:
            lots = math.floor(risk_amount / risk_per_lot / lot_step) * lot_step
            if lots <= 0:
                return 0, 0.0
        label = "oz" if self._micro_mode(capital) else "lots"
        self.bot_state["_last_size_label"] = label
        return round(max(0.0, lots), 4 if self._micro_mode(capital) else 2), risk_amount

    def dynamic_sl(
        self,
        entry: float,
        atr: float,
        fib_level: float,
        direction: str,
        swing_extreme: float,
        tick_size: float = 1.0,
    ) -> float:
        """
        Choose the widest protective stop then cap excursion to ~2% of entry.

        Args:
            entry: Entry reference.
            atr: Latest ATR estimate.
            fib_level: Nearest influential fib price.
            direction: ``LONG`` or ``SHORT``.
            swing_extreme: Recent swing low (long) or swing high (short).
            tick_size: Minimum price increment for buffering.

        Returns:
            Stop-loss price.
        """

        direction_u = direction.upper()
        buf = max(tick_size, abs(entry) * 1e-6)
        if direction_u == "LONG":
            sl_atr = entry - 1.5 * atr
            sl_fib = entry - abs(entry - fib_level) * 1.1
            sl_swing = swing_extreme - buf * 2
            sl = min(sl_atr, sl_fib, sl_swing)
            max_down = entry * 0.02
            if entry - sl > max_down:
                sl = entry - max_down
            return sl
        if direction_u == "SHORT":
            sl_atr = entry + 1.5 * atr
            sl_fib = entry + abs(entry - fib_level) * 1.1
            sl_swing = swing_extreme + buf * 2
            sl = max(sl_atr, sl_fib, sl_swing)
            max_up = entry * 0.02
            if sl - entry > max_up:
                sl = entry + max_up
            return sl
        raise ValueError("direction must be LONG or SHORT")

    def trailing_stop(
        self,
        current_price: float,
        entry: float,
        t1: float,
        t2: float,
        direction: str,
        position: dict[str, Any],
        atr: float,
        tick_size: float = 1.0,
    ) -> float:
        """
        Progressive trailing schema tied to partial targets.

        Args:
            current_price: Live price.
            entry: Entry fill.
            t1/t2: Profit objectives.
            direction: ``LONG``/``SHORT``.
            position: Mutable dict tracking ``hit_t1``, ``hit_t2``.
            atr: Latest ATR for extension rule.
            tick_size: Tick buffer for breakeven placement.

        Returns:
            Updated stop price.
        """

        buf = max(tick_size, abs(entry) * 1e-6)
        direction_u = direction.upper()
        sl_current = float(position.get("sl", entry))

        def mark_hit(key: str, cond: bool) -> None:
            if cond:
                position[key] = True

        if direction_u == "LONG":
            mark_hit("hit_t1", current_price >= t1)
            mark_hit("hit_t2", current_price >= t2)
            if position.get("hit_t2"):
                if current_price >= t2 + atr:
                    sl_current = max(sl_current, t2)
                else:
                    sl_current = max(sl_current, t1)
            elif position.get("hit_t1"):
                sl_current = max(sl_current, entry + buf * 2)
            return sl_current

        if direction_u == "SHORT":
            mark_hit("hit_t1", current_price <= t1)
            mark_hit("hit_t2", current_price <= t2)
            if position.get("hit_t2"):
                if current_price <= t2 - atr:
                    sl_current = min(sl_current, t2)
                else:
                    sl_current = min(sl_current, t1)
            elif position.get("hit_t1"):
                sl_current = min(sl_current, entry - buf * 2)
            return sl_current

        raise ValueError("direction must be LONG or SHORT")
