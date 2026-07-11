"""Historical walk-forward backtester for XAU/USD strategy."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any

import pandas as pd

from config import Config
from core.data_store import DataStore
from core.fibonacci import FibonacciEngine
from core.forex_history import ForexHistoryLoader
from core.indicators import IndicatorEngine
from core.risk_manager import RiskManager
from core.scalp_engine import ScalpEngine
from core.signal_engine import SignalEngine
from core.smc_engine import SMCEngine


@dataclass
class _SmcCachedSetup:
    """Precomputed SMC setup for one bar (config-agnostic except CHOCH gate)."""

    bar_index: int
    silver_ok: bool
    score_no_choch: int
    score_with_choch: int
    direction: str
    entry: float
    sl: float
    t1: float
    t2: float


@dataclass
class BacktestTrade:
    direction: str
    entry: float
    fill_entry: float
    sl: float
    t1: float
    t2: float
    qty: float
    opened_at: pd.Timestamp
    closed_at: pd.Timestamp | None = None
    exit_price: float | None = None
    exit_reason: str = ""
    pnl: float = 0.0
    score: int = 0
    tech_score: int = 0


@dataclass
class BacktestResult:
    trades: list[BacktestTrade] = field(default_factory=list)
    equity_curve: list[tuple[pd.Timestamp, float]] = field(default_factory=list)
    initial_capital: float = 0.0
    final_capital: float = 0.0
    total_return_pct: float = 0.0
    win_rate: float = 0.0
    profit_factor: float = 0.0
    max_drawdown_pct: float = 0.0
    sharpe_ratio: float = 0.0
    total_trades: int = 0
    avg_rr: float = 0.0
    config_snapshot: dict[str, Any] = field(default_factory=dict)


class BacktestEngine:
    """Bar-by-bar simulation on 1H data with intra-bar SL/T2 checks."""

    WARMUP = 220
    _SMC_CACHE: dict[str, tuple[pd.DataFrame, pd.DataFrame, list[_SmcCachedSetup | None]]] = {}

    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg

    def _resample_1d(self, df1h: pd.DataFrame) -> pd.DataFrame:
        work = df1h.copy()
        work["date"] = pd.to_datetime(work["date"], utc=True)
        work = work.set_index("date")
        daily = work.resample("1D").agg(
            {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
        ).dropna(subset=["close"])
        daily = daily.reset_index()
        return daily

    def _apply_spread(self, direction: str, mid: float) -> float:
        half = self.cfg.FOREX_SPREAD / 2.0
        return mid + half if direction == "LONG" else mid - half

    def _pnl(self, direction: str, entry: float, exit_px: float, qty: float, equity: float) -> float:
        units = qty if equity < 5000 else qty * self.cfg.FOREX_OZ_PER_LOT
        if direction == "LONG":
            return (exit_px - entry) * units
        return (entry - exit_px) * units

    def _simulate_bar_exit(
        self,
        trade: BacktestTrade,
        pos: dict[str, Any],
        bar: pd.Series,
        atr: float,
        risk: RiskManager,
        equity: float,
    ) -> BacktestTrade | None:
        direction = trade.direction
        high = float(bar["high"])
        low = float(bar["low"])
        close = float(bar["close"])

        risk.trailing_stop(
            close, trade.fill_entry, trade.t1, trade.t2,
            direction, pos, atr, tick_size=self.cfg.FOREX_TICK_SIZE,
        )
        sl = float(pos.get("sl", trade.sl))
        trade.sl = sl

        exit_px: float | None = None
        reason = ""

        if direction == "LONG":
            if low <= sl:
                exit_px, reason = sl, "SL"
            else:
                tp = trade.t1 if self._exit_at_t1() else trade.t2
                lbl = "T1" if self._exit_at_t1() else "T2"
                if high >= tp:
                    exit_px, reason = tp, lbl
        else:
            if high >= sl:
                exit_px, reason = sl, "SL"
            else:
                tp = trade.t1 if self._exit_at_t1() else trade.t2
                lbl = "T1" if self._exit_at_t1() else "T2"
                if low <= tp:
                    exit_px, reason = tp, lbl

        if exit_px is None:
            return None

        trade.closed_at = pd.Timestamp(bar["date"])
        trade.exit_price = exit_px
        trade.exit_reason = reason
        trade.pnl = self._pnl(direction, trade.fill_entry, exit_px, trade.qty, equity)
        return trade

    def _exit_at_t1(self) -> bool:
        if self.cfg.is_scalp_mode():
            return True
        return self.cfg.EXIT_AT_T1

    def _signal_at_bar(
        self,
        engine: SignalEngine,
        smc: SMCEngine,
        df1h_i: pd.DataFrame,
        df1d_for_signal: pd.DataFrame,
        d1_dates: pd.Series,
        i: int,
    ) -> dict[str, Any] | None:
        bar = df1h_i.iloc[i]
        bar_date = pd.Timestamp(bar["date"])
        if bar_date.tzinfo is None:
            bar_date = bar_date.tz_localize("UTC")
        else:
            bar_date = bar_date.tz_convert("UTC")

        d_end = int(d1_dates.searchsorted(bar_date, side="right"))
        df1d_slice = df1d_for_signal.iloc[:d_end] if d_end >= 10 else pd.DataFrame()
        if len(df1d_slice) < 10:
            return None

        if self.cfg.is_smc_mode():
            window_h = df1h_i.iloc[max(0, i - 499) : i + 1].copy()
            df4h = smc.resample_4h(window_h)
            # 1H history used as LTF proxy when 15m/5m bars unavailable in backtest
            ltf = window_h.iloc[max(0, len(window_h) - 120) :]
            bar_time = bar_date.to_pydatetime() if hasattr(bar_date, "to_pydatetime") else None
            return engine.evaluate_smc(
                df1d_slice,
                df4h,
                window_h,
                ltf,
                ltf,
                calendar_safe=True,
                bar_time=bar_time,
                check_risk=False,
                check_session=True,
            )

        return engine.evaluate_at_index(
            df1h_i,
            df1d_slice,
            i,
            calendar_safe=True,
            check_risk=False,
            check_session=True,
        )

    def _config_snapshot(self) -> dict[str, Any]:
        snap: dict[str, Any] = {
            "STRATEGY_MODE": self.cfg.strategy_mode_label(),
            "FOREX_SESSION": self.cfg.FOREX_SESSION,
            "EXIT_AT_T1": self.cfg.EXIT_AT_T1,
        }
        if self.cfg.is_smc_mode():
            snap.update(
                {
                    "SMC_MIN_SCORE": self.cfg.SMC_MIN_SCORE,
                    "SMC_REQUIRE_SWEEP": self.cfg.SMC_REQUIRE_SWEEP,
                    "SMC_REQUIRE_CHOCH": self.cfg.SMC_REQUIRE_CHOCH,
                    "SMC_REQUIRE_DISPLACEMENT": self.cfg.SMC_REQUIRE_DISPLACEMENT,
                    "SCALP_ENTRY_TF": self.cfg.SCALP_ENTRY_TF,
                    "SCALP_RISK_PERCENT": self.cfg.SCALP_RISK_PERCENT,
                    "SCALP_MAX_TRADES_PER_DAY": self.cfg.SCALP_MAX_TRADES_PER_DAY,
                }
            )
        else:
            snap.update(
                {
                    "MIN_CONFLUENCE_SCORE": self.cfg.MIN_CONFLUENCE_SCORE,
                    "MIN_TECH_SCORE": self.cfg.MIN_TECH_SCORE,
                    "MIN_RR_RATIO": self.cfg.MIN_RR_RATIO,
                    "ADX_MIN": self.cfg.ADX_MIN,
                    "REQUIRE_HTF_TREND": self.cfg.REQUIRE_HTF_TREND,
                    "REQUIRE_GOLDEN_FIB": self.cfg.REQUIRE_GOLDEN_FIB,
                }
            )
        return snap

    @classmethod
    def clear_smc_cache(cls) -> None:
        cls._SMC_CACHE.clear()

    def _smc_cache_key(self, df1h: pd.DataFrame, df1d: pd.DataFrame, base_cfg: Config) -> str:
        h = pd.Timestamp(df1h["date"].iloc[-1]).value if len(df1h) else 0
        d = pd.Timestamp(df1d["date"].iloc[-1]).value if len(df1d) else 0
        return (
            f"{len(df1h)}_{len(df1d)}_{h}_{d}_"
            f"sw{int(base_cfg.SMC_REQUIRE_SWEEP)}_disp{int(base_cfg.SMC_REQUIRE_DISPLACEMENT)}"
        )

    def _setups_from_disk(self, rows: list[dict[str, Any]], length: int) -> list[_SmcCachedSetup | None]:
        setups: list[_SmcCachedSetup | None] = [None] * length
        for row in rows:
            i = int(row["bar_index"])
            if i < length:
                setups[i] = _SmcCachedSetup(
                    bar_index=i,
                    silver_ok=bool(row["silver_ok"]),
                    score_no_choch=int(row["score_no_choch"]),
                    score_with_choch=int(row["score_with_choch"]),
                    direction=str(row["direction"]),
                    entry=float(row["entry"]),
                    sl=float(row["sl"]),
                    t1=float(row["t1"]),
                    t2=float(row["t2"]),
                )
        return setups

    def _setups_to_disk(self, setups: list[_SmcCachedSetup | None]) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for i, s in enumerate(setups):
            if s is None:
                continue
            rows.append(
                {
                    "bar_index": i,
                    "silver_ok": s.silver_ok,
                    "score_no_choch": s.score_no_choch,
                    "score_with_choch": s.score_with_choch,
                    "direction": s.direction,
                    "entry": s.entry,
                    "sl": s.sl,
                    "t1": s.t1,
                    "t2": s.t2,
                }
            )
        return rows

    def _precompute_smc_setups(
        self,
        df1h_i: pd.DataFrame,
        df1d_for_signal: pd.DataFrame,
        d1_dates: pd.Series,
        base_cfg: Config,
    ) -> list[_SmcCachedSetup | None]:
        """Compute SMC features once per bar; sweep reuses this cache."""

        smc = SMCEngine()
        risk = RiskManager(base_cfg, {"capital": base_cfg.CAPITAL})
        scalp = ScalpEngine(base_cfg, smc, risk)
        setups: list[_SmcCachedSetup | None] = [None] * len(df1h_i)
        total = len(df1h_i) - self.WARMUP

        for n, i in enumerate(range(self.WARMUP, len(df1h_i)), 1):
            if n % 100 == 0 or n == total:
                print(f"  Precomputing SMC bars {n}/{total}...", flush=True)

            bar = df1h_i.iloc[i]
            bar_ts = pd.Timestamp(bar["date"])
            if bar_ts.tzinfo is None:
                bar_ts = bar_ts.tz_localize("UTC")
            else:
                bar_ts = bar_ts.tz_convert("UTC")

            silver_ok, _ = risk.is_trading_session_open_at(
                bar_ts.to_pydatetime() if hasattr(bar_ts, "to_pydatetime") else bar_ts
            )

            d_end = int(d1_dates.searchsorted(bar_ts, side="right"))
            df1d_slice = df1d_for_signal.iloc[:d_end] if d_end >= 10 else pd.DataFrame()
            if len(df1d_slice) < 10:
                continue

            window_h = df1h_i.iloc[max(0, i - 499) : i + 1].copy()
            df4h = smc.resample_4h(window_h)
            ltf = window_h.iloc[max(0, len(window_h) - 120) :]
            if len(ltf) < 20:
                continue

            bias, _ = smc.htf_bias(
                df1d_slice,
                df4h if base_cfg.SMC_USE_H4_BIAS else None,
            )
            direction = "LONG" if bias == "UP" else "SHORT" if bias == "DOWN" else None
            if direction is None:
                continue

            df_1h_p = smc._prep(window_h)
            df_entry_p = smc._prep(ltf)
            pools_h1 = smc.detect_liquidity_pools(df_1h_p, "1H")
            pools_ltf = smc.detect_liquidity_pools(df_entry_p, "1H")
            all_pools = pools_h1 + pools_ltf

            sweep = smc.detect_liquidity_sweep(df_entry_p, all_pools, direction)
            displacement = smc.detect_displacement(
                df_entry_p, direction, atr_mult=base_cfg.SMC_DISPLACEMENT_ATR,
            )
            structure = smc.detect_structure(df_entry_p, direction)
            fvgs = smc.detect_fvgs(df_entry_p)
            obs = smc.detect_order_blocks(df_entry_p)
            pd_zone = smc.premium_discount(df_1h_p)
            price = float(df_entry_p["close"].iloc[-1])

            snap_off = smc.score_setup(
                direction, bias, sweep, displacement, structure, fvgs, obs, price, pd_zone,
                require_sweep=base_cfg.SMC_REQUIRE_SWEEP,
                require_choch=False,
                require_fvg=base_cfg.SMC_REQUIRE_FVG,
                require_ob=base_cfg.SMC_REQUIRE_OB,
                require_displacement=base_cfg.SMC_REQUIRE_DISPLACEMENT,
            )
            snap_on = smc.score_setup(
                direction, bias, sweep, displacement, structure, fvgs, obs, price, pd_zone,
                require_sweep=base_cfg.SMC_REQUIRE_SWEEP,
                require_choch=True,
                require_fvg=base_cfg.SMC_REQUIRE_FVG,
                require_ob=base_cfg.SMC_REQUIRE_OB,
                require_displacement=base_cfg.SMC_REQUIRE_DISPLACEMENT,
            )
            if snap_off.score == 0 and snap_on.score == 0:
                continue

            enriched = IndicatorEngine().enrich(df_entry_p)
            atr = float(enriched.iloc[-1]["atr14"])
            if pd.isna(atr) or atr <= 0:
                atr = abs(price * 0.002)

            sweep_ext = sweep.sweep_extreme if sweep else (
                float(df_entry_p["low"].iloc[-8:].min()) if direction == "LONG"
                else float(df_entry_p["high"].iloc[-8:].max())
            )
            sl = scalp._sl_beyond_sweep(
                direction, price, sweep_ext, atr, base_cfg.FOREX_TICK_SIZE,
            )
            t1, t2 = scalp._target_liquidity(direction, price, sl, all_pools)

            setups[i] = _SmcCachedSetup(
                bar_index=i,
                silver_ok=silver_ok,
                score_no_choch=snap_off.score,
                score_with_choch=snap_on.score,
                direction=direction,
                entry=price,
                sl=sl,
                t1=t1,
                t2=t2,
            )

        return setups

    def _get_smc_setups(
        self,
        df1h: pd.DataFrame,
        df1d: pd.DataFrame,
        base_cfg: Config,
    ) -> tuple[pd.DataFrame, pd.DataFrame, list[_SmcCachedSetup | None]]:
        key = self._smc_cache_key(df1h, df1d, base_cfg)
        if key in self._SMC_CACHE:
            return self._SMC_CACHE[key]

        df1h = df1h.copy().sort_values("date").reset_index(drop=True)
        df1d = df1d.copy().sort_values("date").reset_index(drop=True)
        df1h_i = IndicatorEngine().enrich(df1h)
        d1_dates = pd.to_datetime(df1d["date"], utc=True)
        df1d_for_signal = df1d.copy()
        df1d_for_signal["date"] = d1_dates

        store = DataStore(base_cfg)
        disk_rows = store.load_smc_cache(key)
        if disk_rows is not None:
            setups = self._setups_from_disk(disk_rows, len(df1h_i))
            print(f"  Loaded SMC disk cache ({len(disk_rows)} setups).", flush=True)
            self._SMC_CACHE[key] = (df1h_i, df1d, setups)
            return df1h_i, df1d, setups

        print(f"  Building SMC cache ({len(df1h_i)} bars, one-time)...", flush=True)
        setups = self._precompute_smc_setups(df1h_i, df1d_for_signal, d1_dates, base_cfg)
        store.save_smc_cache(key, self._setups_to_disk(setups))
        print("  SMC cache ready (saved to disk).", flush=True)
        self._SMC_CACHE[key] = (df1h_i, df1d, setups)
        return df1h_i, df1d, setups

    def _pick_smc_setup(
        self,
        cached: _SmcCachedSetup,
        cfg: Config,
    ) -> tuple[int, bool] | None:
        """Return (score, session_ok) or None if bar fails config gates."""

        session = cfg.forex_session_label()
        session_ok = cached.silver_ok if session in {"silver", "silver_bullet", "ict"} else True
        if not session_ok:
            return None

        score = cached.score_with_choch if cfg.SMC_REQUIRE_CHOCH else cached.score_no_choch
        if score <= 0 or score < cfg.SMC_MIN_SCORE:
            return None
        return score, session_ok

    def run_smc_cached(
        self,
        df1h: pd.DataFrame,
        df1d: pd.DataFrame | None = None,
        base_cfg: Config | None = None,
    ) -> BacktestResult:
        """Fast SMC backtest using precomputed per-bar setups."""

        base = base_cfg or self.cfg
        if df1d is None or df1d.empty:
            df1d = self._resample_1d(df1h)

        df1h_i, _, setups = self._get_smc_setups(df1h, df1d, base)

        state: dict[str, Any] = {
            "capital": self.cfg.CAPITAL,
            "daily_pnl": 0.0,
            "daily_trades": 0,
            "date": "",
        }
        risk = RiskManager(self.cfg, state)

        open_trade: BacktestTrade | None = None
        open_pos: dict[str, Any] = {}
        trades: list[BacktestTrade] = []
        equity = self.cfg.CAPITAL
        equity_curve: list[tuple[pd.Timestamp, float]] = []
        peak = equity
        max_dd = 0.0

        for i in range(self.WARMUP, len(df1h_i)):
            bar = df1h_i.iloc[i]
            bar_ts = pd.Timestamp(bar["date"])
            if bar_ts.tzinfo is None:
                bar_ts = bar_ts.tz_localize("UTC")

            day_key = str(bar_ts.date())
            if state.get("date") != day_key:
                state["date"] = day_key
                state["daily_pnl"] = 0.0
                state["daily_trades"] = 0

            atr = float(bar["atr14"]) if pd.notna(bar["atr14"]) else 0.0

            if open_trade is not None:
                closed = self._simulate_bar_exit(open_trade, open_pos, bar, atr, risk, equity)
                if closed:
                    equity += closed.pnl
                    state["capital"] = equity
                    state["daily_pnl"] += closed.pnl
                    trades.append(closed)
                    open_trade = None
                    open_pos = {}

            peak = max(peak, equity)
            dd = (peak - equity) / peak * 100 if peak > 0 else 0.0
            max_dd = max(max_dd, dd)

            cached = setups[i]
            if (
                open_trade is None
                and cached is not None
                and state["daily_trades"] < self.cfg.effective_max_trades_per_day()
            ):
                max_loss = equity * (self.cfg.MAX_DAILY_LOSS_PCT / 100.0)
                picked = self._pick_smc_setup(cached, self.cfg)
                if picked and abs(state["daily_pnl"]) < max_loss:
                    score, _ = picked
                    qty, _ = risk.position_size(
                        cached.entry, cached.sl, equity,
                        risk_pct=self.cfg.effective_risk_percent(),
                    )
                    if qty > 0:
                        fill = self._apply_spread(cached.direction, cached.entry)
                        open_trade = BacktestTrade(
                            direction=cached.direction,
                            entry=cached.entry,
                            fill_entry=fill,
                            sl=cached.sl,
                            t1=cached.t1,
                            t2=cached.t2,
                            qty=qty,
                            opened_at=bar_ts,
                            score=score,
                            tech_score=score,
                        )
                        open_pos = {"sl": open_trade.sl, "hit_t1": False, "hit_t2": False}
                        state["daily_trades"] += 1

            equity_curve.append((bar_ts, equity))

        if open_trade is not None:
            last = df1h_i.iloc[-1]
            px = float(last["close"])
            open_trade.closed_at = pd.Timestamp(last["date"])
            open_trade.exit_price = px
            open_trade.exit_reason = "EOD"
            open_trade.pnl = self._pnl(
                open_trade.direction, open_trade.fill_entry, px, open_trade.qty, equity
            )
            equity += open_trade.pnl
            trades.append(open_trade)

        return self._build_result(trades, equity_curve, equity, max_dd)

    def _build_result(
        self,
        trades: list[BacktestTrade],
        equity_curve: list[tuple[pd.Timestamp, float]],
        equity: float,
        max_dd: float,
    ) -> BacktestResult:
        wins = [t for t in trades if t.pnl > 0]
        losses = [t for t in trades if t.pnl <= 0]
        gross_profit = sum(t.pnl for t in wins)
        gross_loss = abs(sum(t.pnl for t in losses))
        pf = gross_profit / gross_loss if gross_loss > 0 else float("inf")

        returns = pd.Series([t.pnl for t in trades])
        sharpe = 0.0
        if len(returns) > 1 and returns.std() > 0:
            sharpe = (returns.mean() / returns.std()) * (252**0.5)

        rr_vals = []
        for t in trades:
            risk_u = abs(t.fill_entry - t.sl)
            if risk_u > 0:
                mult = t.qty if self.cfg.CAPITAL < 5000 else t.qty * self.cfg.FOREX_OZ_PER_LOT
                rr_vals.append(abs(t.pnl) / (risk_u * mult))

        return BacktestResult(
            trades=trades,
            equity_curve=equity_curve,
            initial_capital=self.cfg.CAPITAL,
            final_capital=equity,
            total_return_pct=(equity - self.cfg.CAPITAL) / self.cfg.CAPITAL * 100,
            win_rate=len(wins) / len(trades) if trades else 0.0,
            profit_factor=pf,
            max_drawdown_pct=max_dd,
            sharpe_ratio=sharpe,
            total_trades=len(trades),
            avg_rr=sum(rr_vals) / len(rr_vals) if rr_vals else 0.0,
            config_snapshot=self._config_snapshot(),
        )

    def run(
        self,
        df1h: pd.DataFrame,
        df1d: pd.DataFrame | None = None,
    ) -> BacktestResult:
        """
        Walk-forward backtest on hourly OHLCV.

        Args:
            df1h: Hourly candles sorted ascending.
            df1d: Optional daily candles; resampled from 1H if omitted.
        """

        df1h = df1h.copy().sort_values("date").reset_index(drop=True)
        if df1d is None or df1d.empty:
            df1d = self._resample_1d(df1h)
        else:
            df1d = df1d.copy().sort_values("date").reset_index(drop=True)

        df1h_i = IndicatorEngine().enrich(df1h)
        d1_dates = pd.to_datetime(df1d["date"], utc=True)

        state: dict[str, Any] = {
            "capital": self.cfg.CAPITAL,
            "daily_pnl": 0.0,
            "daily_trades": 0,
            "date": "",
            "total_trades": 0,
            "total_wins": 0,
            "win_rate": 0.45,
            "avg_rr": 1.8,
            "is_paused": False,
        }
        risk = RiskManager(self.cfg, state)
        fib = FibonacciEngine()
        engine = SignalEngine(self.cfg, fib, risk)
        smc = SMCEngine()
        df1d_for_signal = df1d.copy()
        df1d_for_signal["date"] = d1_dates

        open_trade: BacktestTrade | None = None
        open_pos: dict[str, Any] = {}
        trades: list[BacktestTrade] = []
        equity = self.cfg.CAPITAL
        equity_curve: list[tuple[pd.Timestamp, float]] = []
        peak = equity
        max_dd = 0.0

        for i in range(self.WARMUP, len(df1h_i)):
            bar = df1h_i.iloc[i]
            bar_ts = pd.Timestamp(bar["date"])
            if bar_ts.tzinfo is None:
                bar_ts = bar_ts.tz_localize("UTC")

            day_key = str(bar_ts.date())
            if state.get("date") != day_key:
                state["date"] = day_key
                state["daily_pnl"] = 0.0
                state["daily_trades"] = 0

            atr = float(bar["atr14"]) if pd.notna(bar["atr14"]) else 0.0

            if open_trade is not None:
                closed = self._simulate_bar_exit(open_trade, open_pos, bar, atr, risk, equity)
                if closed:
                    equity += closed.pnl
                    state["capital"] = equity
                    state["daily_pnl"] += closed.pnl
                    trades.append(closed)
                    open_trade = None
                    open_pos = {}

            peak = max(peak, equity)
            dd = (peak - equity) / peak * 100 if peak > 0 else 0.0
            max_dd = max(max_dd, dd)

            if open_trade is None and state["daily_trades"] < self.cfg.effective_max_trades_per_day():
                max_loss = equity * (self.cfg.MAX_DAILY_LOSS_PCT / 100.0)
                if abs(state["daily_pnl"]) < max_loss:
                    sig = self._signal_at_bar(
                        engine, smc, df1h_i, df1d_for_signal, d1_dates, i,
                    )
                    if sig:
                        fill = self._apply_spread(sig["direction"], float(sig["entry"]))
                        open_trade = BacktestTrade(
                            direction=sig["direction"],
                            entry=float(sig["entry"]),
                            fill_entry=fill,
                            sl=float(sig["sl"]),
                            t1=float(sig["t1"]),
                            t2=float(sig["t2"]),
                            qty=float(sig["qty"]),
                            opened_at=bar_ts,
                            score=int(sig["score"]),
                            tech_score=int(sig.get("tech_score", 0)),
                        )
                        open_pos = {"sl": open_trade.sl, "hit_t1": False, "hit_t2": False}
                        state["daily_trades"] += 1

            equity_curve.append((bar_ts, equity))

        if open_trade is not None:
            last = df1h_i.iloc[-1]
            px = float(last["close"])
            open_trade.closed_at = pd.Timestamp(last["date"])
            open_trade.exit_price = px
            open_trade.exit_reason = "EOD"
            open_trade.pnl = self._pnl(
                open_trade.direction, open_trade.fill_entry, px, open_trade.qty, equity
            )
            equity += open_trade.pnl
            trades.append(open_trade)

        return self._build_result(trades, equity_curve, equity, max_dd)

    def load_cached(self, path_1h: str | None = None, path_1d: str | None = None) -> BacktestResult:
        """Run backtest from local parquet/json cache."""

        store = DataStore(self.cfg)
        days = self.cfg.BACKTEST_DAYS if self.cfg.BACKTEST_DAYS > 0 else None
        frames = store.load_backtest_frames(days=days)
        df1h, df1d = frames["1H"], frames["1D"]

        if df1h.empty and path_1h:
            import json
            from pathlib import Path

            loader = ForexHistoryLoader(self.cfg)
            with open(path_1h, encoding="utf-8") as fp:
                df1h = loader._parse_chart(json.load(fp))
            if path_1d and Path(path_1d).is_file():
                with open(path_1d, encoding="utf-8") as fp:
                    df1d = loader._parse_chart(json.load(fp))
            if days and days > 0:
                df1h = store.slice_days(df1h, days)

        if df1h.empty:
            raise RuntimeError("No 1H history — run: python download_data.py")

        if days and days > 0:
            print(f"  Backtest window: last {days} days ({len(df1h)} x 1H bars)", flush=True)

        if self.cfg.is_smc_mode():
            return self.run_smc_cached(df1h, df1d if not df1d.empty else None)
        return self.run(df1h, df1d if not df1d.empty else None)

    def load_and_run(self) -> BacktestResult:
        """Load local cache (or download) and run backtest."""

        store = DataStore(self.cfg)
        if store.load("1H").empty:
            print("No local data — downloading...", flush=True)
            store.download(("1D", "1H"))
        return self.load_cached()

    @staticmethod
    def format_report(result: BacktestResult) -> str:
        """Human-readable performance summary."""

        lines = [
            "=" * 52,
            f"  XAU/USD BACKTEST — {result.config_snapshot.get('STRATEGY_MODE', 'swing').upper()}",
            "=" * 52,
            f"  Period trades     : {result.total_trades}",
            f"  Win rate          : {result.win_rate * 100:.1f}%",
            f"  Profit factor     : {result.profit_factor:.2f}",
            f"  Total return      : {result.total_return_pct:+.2f}%",
            f"  Final capital     : ${result.final_capital:,.2f}",
            f"  Max drawdown      : {result.max_drawdown_pct:.2f}%",
            f"  Sharpe (approx)   : {result.sharpe_ratio:.2f}",
            f"  Avg R multiple    : {result.avg_rr:.2f}",
            "-" * 52,
            "  Config:",
        ]
        for k, v in result.config_snapshot.items():
            lines.append(f"    {k}: {v}")
        if result.trades:
            lines.extend(["-" * 52, "  Last 5 trades:"])
            for t in result.trades[-5:]:
                lines.append(
                    f"    {t.opened_at.date()} {t.direction} "
                    f"score={t.score} tech={t.tech_score} "
                    f"PnL={t.pnl:+.0f} ({t.exit_reason})"
                )
        lines.append("=" * 52)
        return "\n".join(lines)
