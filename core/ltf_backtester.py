"""15m / 5m SMC scalp backtest on true LTF bars."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from core.backtester import BacktestEngine, BacktestTrade
from core.data_store import DataStore
from core.risk_manager import RiskManager
from core.scalp_engine import ScalpEngine
from core.smc_engine import SMCEngine


class _BarIndex:
    """Fast timestamp → iloc slice without per-bar dataframe filtering."""

    def __init__(self, df: pd.DataFrame, tail: int | None = None) -> None:
        work = df.copy()
        work["date"] = pd.to_datetime(work["date"], utc=True)
        work = work.sort_values("date").reset_index(drop=True)
        self.df = work
        self.dates = work["date"].values.astype("datetime64[ns]")
        self.tail = tail

    def slice_to(self, ts: pd.Timestamp) -> pd.DataFrame:
        if self.df.empty:
            return self.df
        t = np.datetime64(pd.Timestamp(ts).tz_convert("UTC").to_datetime64())
        idx = int(np.searchsorted(self.dates, t, side="right"))
        if idx <= 0:
            return self.df.iloc[0:0]
        start = max(0, idx - self.tail) if self.tail else 0
        return self.df.iloc[start:idx]


class LtfBacktestEngine(BacktestEngine):
    """Walk-forward on 15m or 5m bars with D1/H4/H1 context."""

    LTF_WARMUP = 120

    def _walk_df(
        self,
        ltf: str,
        df_15m: pd.DataFrame,
        df_5m: pd.DataFrame,
    ) -> tuple[pd.DataFrame, str]:
        """Pick bar series to iterate; both mode walks 15m (evaluates 15m+5m each step)."""
        if ltf == "5m" and not df_5m.empty:
            return df_5m, "5m"
        if not df_15m.empty:
            return df_15m, "15m" if ltf != "5m" else "5m"
        if not df_5m.empty:
            return df_5m, "5m"
        raise RuntimeError("No LTF bars available")

    def run_ltf(
        self,
        df_ltf: pd.DataFrame,
        df_1h: pd.DataFrame,
        df_1d: pd.DataFrame,
        df_15m: pd.DataFrame,
        df_5m: pd.DataFrame,
        ltf_label: str = "15m",
    ):
        ltf_idx = _BarIndex(df_ltf)
        df_ltf = ltf_idx.df
        if len(df_ltf) < self.LTF_WARMUP + 50:
            raise RuntimeError(f"Need more {ltf_label} bars (have {len(df_ltf)})")

        d1_idx = _BarIndex(df_1d)
        h1_idx = _BarIndex(df_1h, tail=500)
        m15_idx = _BarIndex(df_15m, tail=300)
        m5_idx = _BarIndex(df_5m if not df_5m.empty else df_15m, tail=300)

        smc = SMCEngine()
        state: dict[str, Any] = {
            "capital": self.cfg.CAPITAL,
            "daily_pnl": 0.0,
            "daily_trades": 0,
            "date": "",
        }
        risk = RiskManager(self.cfg, state)
        scalp = ScalpEngine(self.cfg, smc, risk)

        open_trade: BacktestTrade | None = None
        open_pos: dict[str, Any] = {}
        trades: list[BacktestTrade] = []
        equity = self.cfg.CAPITAL
        equity_curve: list[tuple[pd.Timestamp, float]] = []
        peak = equity
        max_dd = 0.0
        silver = self.cfg.forex_session_label() in {"silver", "silver_bullet", "ict"}
        max_daily = self.cfg.effective_max_trades_per_day()
        max_loss_pct = self.cfg.MAX_DAILY_LOSS_PCT / 100.0
        n_bars = len(df_ltf)

        for i in range(self.LTF_WARMUP, n_bars):
            bar = df_ltf.iloc[i]
            bar_ts = pd.Timestamp(bar["date"])
            if bar_ts.tzinfo is None:
                bar_ts = bar_ts.tz_localize("UTC")

            day_key = str(bar_ts.date())
            if state.get("date") != day_key:
                state["date"] = day_key
                state["daily_pnl"] = 0.0
                state["daily_trades"] = 0

            atr = abs(float(bar["close"]) * 0.002)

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
            max_dd = max(max_dd, (peak - equity) / peak * 100 if peak > 0 else 0.0)

            if (
                open_trade is None
                and state["daily_trades"] < max_daily
                and abs(state["daily_pnl"]) < equity * max_loss_pct
            ):
                if not silver or risk.is_trading_session_open_at(
                    bar_ts.to_pydatetime() if hasattr(bar_ts, "to_pydatetime") else bar_ts
                )[0]:
                    h1_slice = h1_idx.slice_to(bar_ts)
                    h4_slice = smc.resample_4h(h1_slice) if len(h1_slice) >= 8 else h1_slice
                    bt = bar_ts.to_pydatetime() if hasattr(bar_ts, "to_pydatetime") else None
                    sig = scalp.evaluate(
                        d1_idx.slice_to(bar_ts),
                        h4_slice,
                        h1_slice,
                        m15_idx.slice_to(bar_ts),
                        m5_idx.slice_to(bar_ts),
                        bt,
                    )
                    if sig and float(sig.get("qty", 0)) > 0:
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

            if i > 0 and i % 1000 == 0:
                print(f"  … {i}/{n_bars} bars ({len(trades)} trades)", flush=True)

        if open_trade is not None:
            last = df_ltf.iloc[-1]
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

    @staticmethod
    def _expand_from_1h(df_1h: pd.DataFrame, minutes: int) -> pd.DataFrame:
        """Expand each 1H bar into 15m/5m slots for backtest when LTF parquet is missing."""
        slots = 60 // minutes
        rows: list[dict[str, Any]] = []
        work = df_1h.copy()
        work["date"] = pd.to_datetime(work["date"], utc=True)
        for _, bar in work.iterrows():
            t0 = pd.Timestamp(bar["date"])
            vol = float(bar.get("volume", 0) or 0) / slots
            for k in range(slots):
                rows.append({
                    "date": t0 + pd.Timedelta(minutes=k * minutes),
                    "open": float(bar["open"]),
                    "high": float(bar["high"]),
                    "low": float(bar["low"]),
                    "close": float(bar["close"]),
                    "volume": vol,
                })
        return pd.DataFrame(rows)

    @staticmethod
    def _resample_from_1h(df_1h: pd.DataFrame, rule: str) -> pd.DataFrame:
        minutes = 15 if "15" in rule else 5
        return LtfBacktestEngine._expand_from_1h(df_1h, minutes)

    def load_and_run_ltf(self, ltf: str = "15m"):
        store = DataStore(self.cfg)
        frames = store.load_ltf_frames()
        df_15m = frames["15m"]
        df_5m = frames["5m"]
        if df_15m.empty:
            df_15m = self._resample_from_1h(frames["1H"], "15min")
            print("  Note: using 1H→15m resample (run download_data.py --ltf for real 15m)", flush=True)
        if df_5m.empty:
            df_5m = self._resample_from_1h(frames["1H"], "5min")
            print("  Note: using 1H→5m resample (run download_data.py --ltf for real 5m)", flush=True)
        df_ltf, walk_label = self._walk_df(ltf, df_15m, df_5m)
        mode = self.cfg.SCALP_ENTRY_TF.lower()
        eval_note = f"eval={mode}" if mode in {"both", "dual"} else f"eval={ltf}"
        print(f"  LTF backtest walk={walk_label} {eval_note}: {len(df_ltf)} bars", flush=True)
        return self.run_ltf(
            df_ltf, frames["1H"], frames["1D"], df_15m, df_5m, ltf_label=walk_label,
        )
