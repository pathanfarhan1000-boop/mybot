"""Entrypoint orchestrating concurrent market data, analytics, and execution."""

from __future__ import annotations

import asyncio
import signal
import threading
import time
from typing import Any

import pandas as pd

from config import Config
from core.astro_engine import AstroEngine
from core.candle_aggregator import CandleAggregator
from core.data_store import DataStore
from core.fibonacci import FibonacciEngine
from core.forex_history import ForexHistoryLoader
from core.forex_paper_feed import ForexPaperPriceFeed
from core.indicators import IndicatorEngine
from core.market_calendar import MarketCalendar
from core.news_sentiment import NewsSentimentEngine
from core.learning_coordinator import LearningCoordinator
from core.order_executor import OrderExecutor
from core.position_manager import PositionManager
from core.risk_manager import RiskManager
from core.signal_engine import SignalEngine
from core.smc_engine import SMCEngine
from core.state_manager import StateManager
from utils.health_monitor import HealthMonitor
from utils.logger import get_logger
from utils.notifier import TelegramBot

log = get_logger("main")


def _wire_shutdown(
    shutdown: threading.Event,
    telegram: TelegramBot,
    price_feed: ForexPaperPriceFeed,
    health: HealthMonitor,
    cfg: Config,
) -> None:
    """Register POSIX signals for graceful teardown."""

    def _handler(signum: int, frame: Any) -> None:
        log.info("Received signal %s — shutting down", signum)
        shutdown.set()
        try:
            price_feed.stop()
        except Exception:
            pass
        try:
            health.stop()
        except Exception:
            pass
        telegram.stop_polling()
        telegram.send_message(cfg.TELEGRAM_CHAT_ID, "🛑 Bot shutdown signal received")

    signal.signal(signal.SIGTERM, _handler)
    signal.signal(signal.SIGINT, _handler)


async def _strategy_loop(
    shutdown: threading.Event,
    candles: CandleAggregator,
    astro: AstroEngine,
    news: NewsSentimentEngine,
    calendar: MarketCalendar,
    signal_engine: SignalEngine,
    risk: RiskManager,
    executor: OrderExecutor,
    positions: PositionManager,
    state: StateManager,
    bot_state: dict[str, Any],
    telegram: TelegramBot,
    health: HealthMonitor,
    cfg: Config,
    learning: LearningCoordinator | None = None,
) -> None:
    """Periodic analytics + execution cycle."""

    loop_sec = max(5.0, float(cfg.effective_loop_sec()))

    while not shutdown.is_set():
        try:
            df_1h = candles.get_candles_df("1H")
            df_1d = candles.get_candles_df("1D")
            df_15m = candles.get_candles_df("15m")
            df_5m = candles.get_candles_df("5m")
            df_4h = SMCEngine().resample_4h(df_1h) if len(df_1h) >= 8 else df_1h
            price = candles.get_latest_price()

            if len(df_1h) >= 14:
                atr = float(IndicatorEngine().enrich(df_1h.copy()).iloc[-1]["atr14"])
            else:
                atr = 0.0

            closed = positions.monitor(price, atr, bot_state)
            if closed:
                state.save(bot_state)

            min_bars = 20 if cfg.is_scalp_mode() else 30
            ltf_ok = len(df_15m) >= 20 or len(df_5m) >= 20
            if len(df_1h) < min_bars or (cfg.is_scalp_mode() and not ltf_ok):
                await asyncio.sleep(loop_sec)
                continue

            astro_data = astro.get_moon_phase_today()
            sentiment = news.get_cached_or_refresh()
            avoid, _avoid_reason = news.should_avoid_trading()
            blackout, _ev = calendar.is_news_blackout()
            calendar_safe = not (avoid or blackout)

            pre = learning.pre_evaluate(df_1h, price) if learning else {
                "allow_trade": True, "regime": "transitional", "strategy": cfg.strategy_mode_label(),
                "min_score_adj": 0, "risk_mult": 1.0, "spike": {"action": "normal"},
            }

            if not pre.get("allow_trade", True):
                if learning:
                    learning.log_skip(
                        pre.get("spike", {}).get("action", "regime_block"),
                        pre, price,
                    )
                await asyncio.sleep(loop_sec)
                continue

            routed = pre.get("strategy", cfg.strategy_mode_label())
            session_open, _ = risk.is_trading_session_open()

            if routed == "swing" and cfg.is_smc_mode():
                sig = signal_engine.evaluate_at_bar(
                    df_1h, df_1d, astro_data, sentiment, calendar_safe,
                    check_risk=True, check_session=True,
                )
            else:
                sig = signal_engine.evaluate(
                    df_1h,
                    df_1d,
                    astro_data,
                    sentiment,
                    calendar_safe,
                    candles_4h=df_4h,
                    candles_15m=df_15m,
                    candles_5m=df_5m,
                )

            if sig and learning:
                min_score = learning.effective_min_score(pre)
                if int(sig.get("score", 0)) < min_score:
                    learning.log_skip(f"score {sig['score']} < min {min_score}", pre, price)
                    sig = None

            if sig and learning:
                features = learning.build_features(
                    df_1h, df_1d, df_4h, pre, sentiment, session_open, sig,
                )
                ok, reason = learning.apply_evidence_gate(features)
                if not ok:
                    learning.log_skip(reason, pre, price, features)
                    sig = None
                else:
                    sig["features"] = features
                    risk_mult = float(pre.get("risk_mult", 1.0))
                    if risk_mult != 1.0:
                        sig["_risk_mult"] = risk_mult

            if sig and risk.can_trade() and positions.can_open_new(bot_state):
                mode = sig.get("mode", cfg.strategy_mode_label())
                smc_info = sig.get("smc", {})
                log.info(
                    "✅ Signal [%s]: %s | Score %s | %s",
                    mode,
                    sig["direction"],
                    sig["score"],
                    smc_info.get("reasons", []),
                )
                order = executor.execute(sig)
                if order:
                    if learning:
                        learning.post_signal(sig, sig.get("features", {}), order)
                    bot_state["last_signal_time"] = time.time()
                    state.save(bot_state)
                    telegram.send_signal_alert(order.get("signal", sig))

            await asyncio.sleep(loop_sec)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            log.error("Main loop error: %s", exc, exc_info=True)
            try:
                telegram.send_error_alert(str(exc))
            except Exception:
                pass
            await asyncio.sleep(30)


async def main_async() -> None:
    """Boot subsystems and await the asyncio strategy loop."""

    cfg = Config.from_env()
    log.info(
        "XAU/USD from Yahoo (%s); mode=%s; paper fills; session=%s",
        cfg.FOREX_YAHOO_SYMBOL,
        cfg.strategy_mode_label(),
        cfg.forex_session_label(),
    )
    if not cfg.telegram_polling_ready():
        log.info("TELEGRAM_TOKEN empty — skipping Telegram getUpdates polling (alerts also off).")

    state = StateManager()
    bot_state = state.load()
    bot_state.setdefault("capital", cfg.CAPITAL)
    bot_state.setdefault("goal_reached", False)
    bot_state.setdefault("peak_equity", float(bot_state.get("capital", cfg.CAPITAL)))

    astro = AstroEngine()
    candles = CandleAggregator()
    fib = FibonacciEngine()
    calendar = MarketCalendar(cfg)
    risk = RiskManager(cfg, bot_state)
    executor = OrderExecutor(cfg, risk)
    signal_engine = SignalEngine(cfg, fib, risk)
    learning = LearningCoordinator(cfg) if cfg.AUTO_LEARN_ENABLED else None
    scorecard = learning.scorecard if learning else None
    positions = PositionManager(cfg, risk, scorecard=scorecard)

    news_holder: list[NewsSentimentEngine | None] = [None]

    def news_getter() -> dict[str, Any]:
        eng = news_holder[0]
        return eng.get_cached_or_refresh() if eng else {}

    telegram = TelegramBot(
        cfg,
        bot_state,
        price_getter=candles.get_latest_price,
        astro_getter=astro.get_moon_phase_today,
        news_getter=news_getter,
        moon_events_getter=lambda: astro.get_next_moon_events(),
    )

    health = HealthMonitor(telegram)

    news = NewsSentimentEngine(
        cfg,
        pulse_callback=lambda: health.heartbeat("news_refresh"),
    )
    news_holder[0] = news

    price_feed = ForexPaperPriceFeed(cfg, on_tick_callback=candles.add_tick)
    if cfg.FOREX_BOOTSTRAP_HISTORY:
        boot_tfs = ("1H", "1D", "15m", "5m") if cfg.is_smc_mode() else ("1H", "1D")
        store = DataStore(cfg)
        cached = store.load_bootstrap_frames(boot_tfs)
        cache_ok = all(not cached.get(tf, pd.DataFrame()).empty for tf in ("1H", "1D"))
        yahoo: dict[str, pd.DataFrame] = {}
        if not cache_ok:
            yahoo = ForexHistoryLoader(cfg).bootstrap_timeframes(boot_tfs)
        else:
            log.info("Using cached OHLCV for bootstrap (skip Yahoo download)")
        for tf in boot_tfs:
            df = cached.get(tf)
            source = "cache"
            if df is None or df.empty:
                df = yahoo.get(tf)
                source = "yahoo" if df is not None and not df.empty else "none"
            n = candles.seed_candles(tf, df if df is not None else pd.DataFrame())
            if n:
                log.info("Seeded %s candles into %s buffer (%s)", n, tf, source)
            else:
                log.warning("No bootstrap data for %s", tf)
    price_feed.set_heartbeat(lambda: health.heartbeat("price_feed"))

    def stop_news() -> None:
        news.stop_background()
        time.sleep(0.5)
        news.reset_stop()

    health.register("price_feed", price_feed.run_until_stopped, stop=price_feed.stop)
    health.register("news_refresh", news.background_refresh, stop=stop_news)

    shutdown = threading.Event()
    _wire_shutdown(shutdown, telegram, price_feed, health, cfg)

    telegram.start_polling()
    health.start()

    telegram_ok = telegram.verify_connection()

    log.info("🚀 XAU/USD Dynamic Bot started")
    if telegram_ok:
        cap = float(bot_state.get("capital", cfg.CAPITAL))
        prog = cfg.growth_progress(cap)
        telegram.send_message(
            telegram._default_chat(),
            f"🚀 Bot started | ${cap:,.2f} → ${prog['target']:,.2f} goal "
            f"({prog['pct']:.1f}%) | mode {cfg.strategy_mode_label()} | session {cfg.forex_session_label()}",
        )

    positions._alert = lambda msg: telegram.send_message(cfg.TELEGRAM_CHAT_ID, msg)

    await _strategy_loop(
        shutdown,
        candles,
        astro,
        news,
        calendar,
        signal_engine,
        risk,
        executor,
        positions,
        state,
        bot_state,
        telegram,
        health,
        cfg,
        learning,
    )


def main() -> None:
    """Blocking wrapper for ``asyncio.run``."""

    asyncio.run(main_async())


if __name__ == "__main__":
    main()
