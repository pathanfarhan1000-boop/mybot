"""Application configuration loaded from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()


def _bool(env_val: str | None, default: bool = False) -> bool:
    if env_val is None:
        return default
    return env_val.strip().lower() in {"1", "true", "yes", "on"}


def _float(env_val: str | None, default: float) -> float:
    if env_val is None or env_val.strip() == "":
        return default
    return float(env_val)


def _int(env_val: str | None, default: int) -> int:
    if env_val is None or env_val.strip() == "":
        return default
    return int(env_val)


@dataclass(frozen=True)
class Config:
    """Telegram, news, forex, and trading parameters."""

    TELEGRAM_TOKEN: str
    TELEGRAM_CHAT_ID: str

    GNEWS_API_KEY: str
    NEWSAPI_KEY: str

    CAPITAL: float
    TARGET_CAPITAL: float
    RISK_PERCENT: float
    MAX_DAILY_LOSS_PCT: float
    MAX_TRADES_PER_DAY: int
    MIN_RR_RATIO: float
    MIN_CONFLUENCE_SCORE: int
    MIN_TECH_SCORE: int
    ADX_MIN: float
    REQUIRE_HTF_TREND: bool
    REQUIRE_GOLDEN_FIB: bool
    REQUIRE_CANDLE_CONFIRM: bool
    MIN_MOMENTUM_SCORE: int
    EXIT_AT_T1: bool
    ATR_SPIKE_MAX: float
    REQUIRE_LIQUIDITY_SWEEP: bool
    STRATEGY_MODE: str
    SMC_USE_H4_BIAS: bool
    SMC_REQUIRE_SWEEP: bool
    SMC_REQUIRE_CHOCH: bool
    SMC_REQUIRE_FVG: bool
    SMC_REQUIRE_OB: bool
    SMC_REQUIRE_DISPLACEMENT: bool
    SMC_MIN_SCORE: int
    SMC_DISPLACEMENT_ATR: float
    SCALP_ENTRY_TF: str
    SCALP_RISK_PERCENT: float
    SCALP_MAX_TRADES_PER_DAY: int
    SCALP_MIN_RR: float
    SCALP_MAX_SL_PCT: float
    SCALP_LOOP_SEC: float
    PAPER_TRADE: bool
    PSYCHO_ROUND_STEP: float

    FOREX_YAHOO_SYMBOL: str
    FOREX_YAHOO_FALLBACK: str
    FOREX_POLL_SECONDS: float
    FOREX_API_POLL_SECONDS: float
    FOREX_PRICE_SOURCE: str
    FOREX_BOOTSTRAP_HISTORY: bool
    FOREX_HISTORY_DAYS_1H: int
    FOREX_HISTORY_DAYS_1D: int
    FOREX_LOT_STEP: float
    FOREX_OZ_PER_LOT: float
    FOREX_TICK_SIZE: float
    FOREX_SPREAD: float
    FOREX_SESSION: str
    MAX_OPEN_POSITIONS: int
    STRATEGY_LOOP_SEC: float
    BACKTEST_DAYS: int

    AUTO_LEARN_ENABLED: bool
    DRAWDOWN_REDUCE_PCT: float
    DRAWDOWN_HALT_PCT: float
    WFO_TRAIN_PCT: float
    SPIKE_ATR_MULT: float
    EVIDENCE_GATE_ENABLED: bool

    HTTP_TIMEOUT_SEC: float = 15.0

    def telegram_polling_ready(self) -> bool:
        """Token required for getUpdates long-poll."""

        return bool(self.TELEGRAM_TOKEN)

    def forex_session_label(self) -> str:
        """Human-readable active session filter."""

        return self.FOREX_SESSION.strip().lower() or "24h"

    def strategy_mode_label(self) -> str:
        """Active strategy: swing, smc, or smc_scalp."""

        return self.STRATEGY_MODE.strip().lower() or "smc_scalp"

    def is_smc_mode(self) -> bool:
        return self.strategy_mode_label() in {"smc", "smc_scalp", "scalp"}

    def is_scalp_mode(self) -> bool:
        return self.strategy_mode_label() in {"smc_scalp", "scalp"}

    def effective_risk_percent(self) -> float:
        if self.is_scalp_mode():
            return self.SCALP_RISK_PERCENT
        return self.RISK_PERCENT

    def effective_max_trades_per_day(self) -> int:
        if self.is_scalp_mode():
            return self.SCALP_MAX_TRADES_PER_DAY
        return self.MAX_TRADES_PER_DAY

    def effective_loop_sec(self) -> float:
        if self.is_scalp_mode():
            return self.SCALP_LOOP_SEC
        return self.STRATEGY_LOOP_SEC

    def growth_progress(self, current_capital: float) -> dict[str, float]:
        """Progress toward ``TARGET_CAPITAL`` from starting ``CAPITAL``."""

        start = max(self.CAPITAL, 1e-9)
        target = max(self.TARGET_CAPITAL, start)
        gain = max(0.0, current_capital - start)
        need = target - start
        pct = min(100.0, gain / need * 100.0) if need > 0 else 100.0
        return {
            "start": start,
            "target": target,
            "current": current_capital,
            "gain": gain,
            "remaining": max(0.0, target - current_capital),
            "pct": pct,
        }

    @classmethod
    def from_env(cls) -> Config:
        """Build configuration from process environment."""

        return cls(
            TELEGRAM_TOKEN=os.getenv("TELEGRAM_TOKEN", "").strip(),
            TELEGRAM_CHAT_ID=os.getenv("TELEGRAM_CHAT_ID", "").strip(),
            GNEWS_API_KEY=os.getenv("GNEWS_API_KEY", "").strip(),
            NEWSAPI_KEY=os.getenv("NEWSAPI_KEY", "").strip(),
            CAPITAL=_float(os.getenv("CAPITAL"), 100.0),
            TARGET_CAPITAL=_float(os.getenv("TARGET_CAPITAL"), 3000.0),
            RISK_PERCENT=_float(os.getenv("RISK_PERCENT"), 2.0),
            MAX_DAILY_LOSS_PCT=_float(os.getenv("MAX_DAILY_LOSS_PCT"), 3.0),
            MAX_TRADES_PER_DAY=_int(os.getenv("MAX_TRADES_PER_DAY"), 2),
            MIN_RR_RATIO=_float(os.getenv("MIN_RR_RATIO"), 2.0),
            MIN_CONFLUENCE_SCORE=_int(os.getenv("MIN_CONFLUENCE_SCORE"), 5),
            MIN_TECH_SCORE=_int(os.getenv("MIN_TECH_SCORE"), 4),
            ADX_MIN=_float(os.getenv("ADX_MIN"), 20.0),
            REQUIRE_HTF_TREND=_bool(os.getenv("REQUIRE_HTF_TREND"), True),
            REQUIRE_GOLDEN_FIB=_bool(os.getenv("REQUIRE_GOLDEN_FIB"), True),
            REQUIRE_CANDLE_CONFIRM=_bool(os.getenv("REQUIRE_CANDLE_CONFIRM"), True),
            MIN_MOMENTUM_SCORE=_int(os.getenv("MIN_MOMENTUM_SCORE"), 2),
            EXIT_AT_T1=_bool(os.getenv("EXIT_AT_T1"), True),
            ATR_SPIKE_MAX=_float(os.getenv("ATR_SPIKE_MAX"), 1.6),
            REQUIRE_LIQUIDITY_SWEEP=_bool(os.getenv("REQUIRE_LIQUIDITY_SWEEP"), False),
            STRATEGY_MODE=os.getenv("STRATEGY_MODE", "smc_scalp").strip().lower(),
            SMC_USE_H4_BIAS=_bool(os.getenv("SMC_USE_H4_BIAS"), True),
            SMC_REQUIRE_SWEEP=_bool(os.getenv("SMC_REQUIRE_SWEEP"), True),
            SMC_REQUIRE_CHOCH=_bool(os.getenv("SMC_REQUIRE_CHOCH"), True),
            SMC_REQUIRE_FVG=_bool(os.getenv("SMC_REQUIRE_FVG"), False),
            SMC_REQUIRE_OB=_bool(os.getenv("SMC_REQUIRE_OB"), False),
            SMC_REQUIRE_DISPLACEMENT=_bool(os.getenv("SMC_REQUIRE_DISPLACEMENT"), True),
            SMC_MIN_SCORE=_int(os.getenv("SMC_MIN_SCORE"), 6),
            SMC_DISPLACEMENT_ATR=_float(os.getenv("SMC_DISPLACEMENT_ATR"), 1.3),
            SCALP_ENTRY_TF=os.getenv("SCALP_ENTRY_TF", "15m").strip().lower(),
            SCALP_RISK_PERCENT=_float(os.getenv("SCALP_RISK_PERCENT"), 1.0),
            SCALP_MAX_TRADES_PER_DAY=_int(os.getenv("SCALP_MAX_TRADES_PER_DAY"), 6),
            SCALP_MIN_RR=_float(os.getenv("SCALP_MIN_RR"), 1.5),
            SCALP_MAX_SL_PCT=_float(os.getenv("SCALP_MAX_SL_PCT"), 0.8),
            SCALP_LOOP_SEC=_float(os.getenv("SCALP_LOOP_SEC"), 15.0),
            PAPER_TRADE=_bool(os.getenv("PAPER_TRADE"), True),
            PSYCHO_ROUND_STEP=_float(os.getenv("PSYCHO_ROUND_STEP"), 50.0),
            FOREX_YAHOO_SYMBOL=os.getenv("FOREX_YAHOO_SYMBOL", "GC=F").strip(),
            FOREX_YAHOO_FALLBACK=os.getenv("FOREX_YAHOO_FALLBACK", "GC=F").strip(),
            FOREX_POLL_SECONDS=_float(os.getenv("FOREX_POLL_SECONDS"), 60.0),
            FOREX_API_POLL_SECONDS=_float(os.getenv("FOREX_API_POLL_SECONDS"), 60.0),
            FOREX_PRICE_SOURCE=os.getenv("FOREX_PRICE_SOURCE", "pyth").strip().lower(),
            FOREX_BOOTSTRAP_HISTORY=_bool(os.getenv("FOREX_BOOTSTRAP_HISTORY"), True),
            FOREX_HISTORY_DAYS_1H=_int(os.getenv("FOREX_HISTORY_DAYS_1H"), 60),
            FOREX_HISTORY_DAYS_1D=_int(os.getenv("FOREX_HISTORY_DAYS_1D"), 365),
            FOREX_LOT_STEP=_float(os.getenv("FOREX_LOT_STEP"), 0.001),
            FOREX_OZ_PER_LOT=_float(os.getenv("FOREX_OZ_PER_LOT"), 100.0),
            FOREX_TICK_SIZE=_float(os.getenv("FOREX_TICK_SIZE"), 0.01),
            FOREX_SPREAD=_float(os.getenv("FOREX_SPREAD"), 0.30),
            FOREX_SESSION=os.getenv("FOREX_SESSION", "24h").strip().lower(),
            MAX_OPEN_POSITIONS=_int(os.getenv("MAX_OPEN_POSITIONS"), 1),
            STRATEGY_LOOP_SEC=_float(os.getenv("STRATEGY_LOOP_SEC"), 60.0),
            BACKTEST_DAYS=_int(os.getenv("BACKTEST_DAYS"), 365),
            AUTO_LEARN_ENABLED=_bool(os.getenv("AUTO_LEARN_ENABLED"), True),
            DRAWDOWN_REDUCE_PCT=_float(os.getenv("DRAWDOWN_REDUCE_PCT"), 10.0),
            DRAWDOWN_HALT_PCT=_float(os.getenv("DRAWDOWN_HALT_PCT"), 15.0),
            WFO_TRAIN_PCT=_float(os.getenv("WFO_TRAIN_PCT"), 0.70),
            SPIKE_ATR_MULT=_float(os.getenv("SPIKE_ATR_MULT"), 2.5),
            EVIDENCE_GATE_ENABLED=_bool(os.getenv("EVIDENCE_GATE_ENABLED"), True),
            HTTP_TIMEOUT_SEC=_float(os.getenv("HTTP_TIMEOUT_SEC"), 15.0),
        )
