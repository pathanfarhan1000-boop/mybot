"""Confluence-based signal generation with HTF trend and technical core scoring."""

from __future__ import annotations

from datetime import datetime
from typing import Any

import pandas as pd

from config import Config
from core.fibonacci import FibonacciEngine
from core.indicators import IndicatorEngine
from core.risk_manager import RiskManager
from core.scalp_engine import ScalpEngine
from core.smc_engine import SMCEngine


class SignalEngine:
    """Multi-factor engine: technical core (backtestable) + live overlays (news/astro)."""

    _NEUTRAL_ASTRO: dict[str, Any] = {"is_moon_window": False, "illumination": 0.5}
    _NEUTRAL_SENTIMENT: dict[str, Any] = {"score": 0.0, "confidence": 0.0}

    def __init__(self, cfg: Config, fib: FibonacciEngine, risk: RiskManager) -> None:
        self.cfg = cfg
        self.fib = fib
        self.risk = risk
        self.indicators = IndicatorEngine()
        self.smc = SMCEngine()
        self.scalp = ScalpEngine(cfg, self.smc, risk)

    def _candle_pattern_score(self, cur: pd.Series, prev: pd.Series, direction: str) -> int:
        o, h, l, c = float(cur["open"]), float(cur["high"]), float(cur["low"]), float(cur["close"])
        po, pc = float(prev["open"]), float(prev["close"])
        body = abs(c - o)
        rng = max(h - l, 1e-9)
        upper = h - max(o, c)
        lower = min(o, c) - l

        if direction == "LONG":
            hammer = lower >= 2 * body and upper <= body * 0.5 and c > o
            bull_engulf = pc < po and c > o and c >= po and o <= pc
            marubozu = body / rng > 0.85 and c > o
            return 1 if hammer or bull_engulf or marubozu else 0
        shooting = upper >= 2 * body and lower <= body * 0.5 and c < o
        bear_engulf = pc > po and c < o and c <= po and o >= pc
        marubozu_bear = body / rng > 0.85 and c < o
        return 1 if shooting or bear_engulf or marubozu_bear else 0

    def _round_number_score(self, price: float) -> int:
        step = max(float(self.cfg.PSYCHO_ROUND_STEP), 1e-9)
        nearest = round(price / step) * step
        return 1 if abs(price - nearest) / price <= 0.005 else 0

    def _fib_quality_points(self, ratio: float | None) -> int:
        if ratio is None:
            return 0
        if ratio in {0.5, 0.618}:
            return 2
        if ratio in {0.382, 0.786}:
            return 1
        return 0

    def _golden_fib(self, zone_h: dict[str, Any] | None) -> bool:
        """Fib 38.2–61.8 golden zone (pro gold pullback entries)."""

        if not zone_h:
            return False
        ratio = zone_h.get("ratio")
        return ratio in {0.382, 0.5, 0.618}

    def _momentum_score(self, tech: dict[str, int]) -> int:
        return sum(tech.get(k, 0) for k in ("ema_pts", "macd_pts", "rsi_pts", "vwap_pts"))

    def _atr_spike_ok(self, df: pd.DataFrame, bar_index: int) -> bool:
        """Skip entries when volatility is spiking (exhaustion/chop)."""

        if bar_index < 50:
            return True
        atr = df["atr14"].astype(float)
        cur = float(atr.iloc[bar_index])
        avg = float(atr.iloc[bar_index - 50 : bar_index].mean())
        if avg <= 0:
            return True
        return cur / avg <= self.cfg.ATR_SPIKE_MAX

    def _liquidity_sweep(self, window_h: pd.DataFrame, direction: str) -> bool:
        """
        Simplified ICT sweep: wick through prior range then close back inside.

        Raises win rate by avoiding blind fib entries without reclaim.
        """

        if len(window_h) < 8:
            return False
        last = window_h.iloc[-1]
        prior = window_h.iloc[-7:-1]
        if direction == "LONG":
            level = float(prior["low"].min())
            swept = float(last["low"]) < level
            reclaim = float(last["close"]) > level and float(last["close"]) > float(last["open"])
            return swept and reclaim
        level = float(prior["high"].max())
        swept = float(last["high"]) > level
        reclaim = float(last["close"]) < level and float(last["close"]) < float(last["open"])
        return swept and reclaim

    def _htf_trend(self, df1d: pd.DataFrame) -> str:
        """Daily trend: EMA50/200 stack + swing (avoids counter-trend ~22% WR)."""

        if len(df1d) < 50:
            return "NEUTRAL"
        d = df1d.copy().sort_values("date").reset_index(drop=True)
        close = d["close"].astype(float)
        ema50 = self.indicators.ema(close, 50).iloc[-1]
        ema200 = self.indicators.ema(close, 200).iloc[-1]
        rsi_d = float(self.indicators.rsi(close, 14).iloc[-1])
        swings = self.fib.detect_swings(d)
        price = float(close.iloc[-1])
        if price > ema50 > ema200 and swings["trend"] == "UP" and rsi_d < 70:
            return "UP"
        if price < ema50 < ema200 and swings["trend"] == "DOWN" and rsi_d > 30:
            return "DOWN"
        return "NEUTRAL"

    def _resolve_direction(self, swings_h: dict[str, Any], htf: str) -> str | None:
        """Trade only when LTF swing trend aligns with HTF (when required)."""

        ltf = swings_h["trend"]
        if self.cfg.REQUIRE_HTF_TREND:
            if htf == "UP" and ltf == "UP":
                return "LONG"
            if htf == "DOWN" and ltf == "DOWN":
                return "SHORT"
            return None
        return "LONG" if ltf == "UP" else "SHORT"

    def _technical_scores(
        self,
        last: pd.Series,
        prev: pd.Series,
        direction: str,
        rsi: float,
        adx: float,
        zone_h: dict[str, Any] | None,
        multi_tf: bool,
    ) -> dict[str, int]:
        fib_pts = self._fib_quality_points(zone_h["ratio"] if zone_h else None)
        candle_pts = self._candle_pattern_score(last, prev, direction)
        ema_pts = 0
        if direction == "LONG" and last["ema9"] > last["ema21"] > last["ema200"]:
            ema_pts = 1
        elif direction == "SHORT" and last["ema9"] < last["ema21"] < last["ema200"]:
            ema_pts = 1

        rsi_pts = 0
        if direction == "LONG" and 35 <= rsi <= 52:
            rsi_pts = 1
        elif direction == "SHORT" and 48 <= rsi <= 65:
            rsi_pts = 1

        macd_pts = 0
        hist = float(last["macd_hist"])
        prev_hist = float(prev["macd_hist"])
        if direction == "LONG" and hist > 0 and hist >= prev_hist:
            macd_pts = 1
        elif direction == "SHORT" and hist < 0 and hist <= prev_hist:
            macd_pts = 1

        vwap_pts = 0
        price = float(last["close"])
        vwap = float(last["vwap"])
        if direction == "LONG" and price >= vwap:
            vwap_pts = 1
        elif direction == "SHORT" and price <= vwap:
            vwap_pts = 1

        adx_pts = 1 if adx >= self.cfg.ADX_MIN else 0
        mtf_pts = 1 if multi_tf else 0

        return {
            "fib_pts": fib_pts,
            "patterns": candle_pts,
            "ema_pts": ema_pts,
            "rsi_pts": rsi_pts,
            "macd_pts": macd_pts,
            "vwap_pts": vwap_pts,
            "adx_pts": adx_pts,
            "mtf_pts": mtf_pts,
        }

    def _overlay_scores(
        self,
        direction: str,
        astro: dict[str, Any],
        sentiment: dict[str, Any],
        price: float,
    ) -> dict[str, int]:
        astro_pts = 0
        if astro.get("is_moon_window"):
            illum = float(astro.get("illumination", 0))
            astro_pts = 2 if illum >= 0.85 or illum <= 0.15 else 1

        news_pts = 0
        score = float(sentiment.get("score", 0.0))
        conf = float(sentiment.get("confidence", 0.0))
        if direction == "LONG" and score > 0.15 and conf > 0.4:
            news_pts = 1
        elif direction == "SHORT" and score < -0.15 and conf > 0.4:
            news_pts = 1

        return {"astro_pts": astro_pts, "news_pts": news_pts, "round_pts": self._round_number_score(price)}

    def _tech_total(self, tech: dict[str, int]) -> int:
        return sum(tech.values())

    def _build_signal(
        self,
        direction: str,
        price: float,
        atr: float,
        swings_h: dict[str, Any],
        zone_h: dict[str, Any] | None,
        zone_d: dict[str, Any] | None,
        tech: dict[str, int],
        overlay: dict[str, int],
        sentiment: dict[str, Any],
        astro: dict[str, Any],
        bar_time: datetime | None = None,
    ) -> dict[str, Any] | None:
        tech_total = self._tech_total(tech)
        if tech_total < self.cfg.MIN_TECH_SCORE:
            return None
        if tech["adx_pts"] == 0:
            return None
        if self.cfg.REQUIRE_GOLDEN_FIB and not self._golden_fib(zone_h):
            return None
        if self.cfg.REQUIRE_CANDLE_CONFIRM and tech.get("patterns", 0) == 0:
            return None
        if self._momentum_score(tech) < self.cfg.MIN_MOMENTUM_SCORE:
            return None
        if tech["fib_pts"] == 0 and tech["mtf_pts"] == 0:
            return None

        total = tech_total + sum(overlay.values())
        if total < self.cfg.MIN_CONFLUENCE_SCORE:
            return None

        swing_low = float(swings_h["swing_low"])
        swing_high = float(swings_h["swing_high"])
        fib_anchor = zone_h["price"] if zone_h else price

        if direction == "LONG":
            sl = self.risk.dynamic_sl(
                price, atr, fib_anchor, "LONG", swing_low,
                tick_size=self.cfg.FOREX_TICK_SIZE,
            )
            risk_per_unit = price - sl
            rr = max(self.cfg.MIN_RR_RATIO, 1.5 if self.cfg.EXIT_AT_T1 else 2.0)
            t1 = price + risk_per_unit * rr
            t2 = price + risk_per_unit * (rr * 1.5)
        else:
            sl = self.risk.dynamic_sl(
                price, atr, fib_anchor, "SHORT", swing_high,
                tick_size=self.cfg.FOREX_TICK_SIZE,
            )
            risk_per_unit = sl - price
            rr = max(self.cfg.MIN_RR_RATIO, 1.5 if self.cfg.EXIT_AT_T1 else 2.0)
            t1 = price - risk_per_unit * rr
            t2 = price - risk_per_unit * (rr * 1.5)

        if risk_per_unit <= 0:
            return None

        cap = float(self.risk.bot_state.get("capital", self.cfg.CAPITAL))
        qty, _ = self.risk.position_size(price, sl, cap)
        if qty <= 0:
            return None

        qty_label = self.risk.bot_state.get("_last_size_label", "lots")
        if self.risk._micro_mode(cap):
            qty_label = "oz"

        return {
            "direction": direction,
            "score": int(total),
            "tech_score": int(tech_total),
            "entry": price,
            "sl": sl,
            "t1": t1,
            "t2": t2,
            "qty": qty,
            "qty_label": qty_label,
            "risk_per_unit": risk_per_unit,
            "bar_time": bar_time.isoformat() if bar_time else None,
            **tech,
            **overlay,
            "zones": {"hourly": zone_h, "daily": zone_d},
            "sentiment": sentiment,
            "astro": astro,
        }

    def evaluate_at_index(
        self,
        df1h_enriched: pd.DataFrame,
        df1d: pd.DataFrame,
        bar_index: int,
        astro: dict[str, Any] | None = None,
        sentiment: dict[str, Any] | None = None,
        calendar_safe: bool = True,
        check_risk: bool = True,
        check_session: bool = True,
    ) -> dict[str, Any] | None:
        """Fast path for backtests: pre-enriched 1H frame + bar index."""

        if not calendar_safe:
            return None
        if check_risk and not self.risk.can_trade():
            return None
        if bar_index < 30 or bar_index >= len(df1h_enriched):
            return None

        last = df1h_enriched.iloc[bar_index]
        prev = df1h_enriched.iloc[bar_index - 1]
        bar_ts = pd.Timestamp(last["date"])
        if check_session:
            bt = bar_ts.to_pydatetime() if hasattr(bar_ts, "to_pydatetime") else None
            if bt:
                open_ok, _ = self.risk.is_trading_session_open_at(bt)
                if not open_ok:
                    return None

        window_h = df1h_enriched.iloc[max(0, bar_index - 499) : bar_index + 1]
        df1d_slice = df1d[df1d["date"] <= last["date"]]
        if len(df1d_slice) < 10:
            return None

        rsi = float(last["rsi14"])
        atr = float(last["atr14"])
        adx = float(last["adx14"])
        price = float(last["close"])

        swings_h = self.fib.detect_swings(window_h)
        swings_d = self.fib.detect_swings(df1d_slice)
        fib_h = self.fib.calc_fib_levels(swings_h["swing_high"], swings_h["swing_low"])
        fib_d = self.fib.calc_fib_levels(swings_d["swing_high"], swings_d["swing_low"])
        zone_h = self.fib.find_confluence_zone(price, fib_h, tolerance=0.012)
        zone_d = self.fib.find_confluence_zone(price, fib_d, tolerance=0.005)
        multi_tf = bool(
            zone_h and zone_d
            and abs(zone_h["price"] - zone_d["price"]) / max(price, 1e-9) <= 0.005
        )

        htf = self._htf_trend(df1d_slice)
        direction = self._resolve_direction(swings_h, htf)
        if direction is None:
            return None
        if not self._atr_spike_ok(df1h_enriched, bar_index):
            return None
        if self.cfg.REQUIRE_LIQUIDITY_SWEEP and not self._liquidity_sweep(window_h, direction):
            return None

        tech = self._technical_scores(last, prev, direction, rsi, adx, zone_h, multi_tf)
        overlay = self._overlay_scores(
            direction,
            astro or self._NEUTRAL_ASTRO,
            sentiment or self._NEUTRAL_SENTIMENT,
            price,
        )
        bar_time = bar_ts.to_pydatetime() if hasattr(bar_ts, "to_pydatetime") else None
        return self._build_signal(
            direction, price, atr, swings_h, zone_h, zone_d,
            tech, overlay, sentiment or self._NEUTRAL_SENTIMENT,
            astro or self._NEUTRAL_ASTRO, bar_time,
        )

    def evaluate_at_bar(
        self,
        candles_1h: pd.DataFrame,
        candles_1d: pd.DataFrame,
        astro: dict[str, Any] | None = None,
        sentiment: dict[str, Any] | None = None,
        calendar_safe: bool = True,
        bar_time: datetime | None = None,
        check_risk: bool = True,
        check_session: bool = True,
    ) -> dict[str, Any] | None:
        """
        Evaluate signal on historical or live candle slices.

        Used by live loop (latest bar) and backtester (walk-forward).
        """

        if not calendar_safe:
            return None
        if check_risk and not self.risk.can_trade():
            return None
        if check_session:
            ts = bar_time or datetime.now().astimezone()
            open_ok, _ = self.risk.is_trading_session_open_at(ts)
            if not open_ok:
                return None

        df1h = candles_1h.copy().sort_values("date").reset_index(drop=True)
        df1d = candles_1d.copy().sort_values("date").reset_index(drop=True)
        if len(df1h) < 30 or len(df1d) < 10:
            return None

        df1h["close"] = df1h["close"].astype(float)
        df1h_i = self.indicators.enrich(df1h)
        last = df1h_i.iloc[-1]
        prev = df1h_i.iloc[-2]
        rsi = float(last["rsi14"])
        atr = float(last["atr14"])
        adx = float(last["adx14"])

        swings_h = self.fib.detect_swings(df1h_i)
        swings_d = self.fib.detect_swings(df1d)
        fib_h = self.fib.calc_fib_levels(swings_h["swing_high"], swings_h["swing_low"])
        fib_d = self.fib.calc_fib_levels(swings_d["swing_high"], swings_d["swing_low"])

        price = float(last["close"])
        zone_h = self.fib.find_confluence_zone(price, fib_h, tolerance=0.012)
        zone_d = self.fib.find_confluence_zone(price, fib_d, tolerance=0.005)

        multi_tf = bool(
            zone_h and zone_d
            and abs(zone_h["price"] - zone_d["price"]) / max(price, 1e-9) <= 0.005
        )

        htf = self._htf_trend(df1d)
        direction = self._resolve_direction(swings_h, htf)
        if direction is None:
            return None
        if len(df1h_i) >= 50 and not self._atr_spike_ok(df1h_i, len(df1h_i) - 1):
            return None
        if self.cfg.REQUIRE_LIQUIDITY_SWEEP and not self._liquidity_sweep(
            df1h_i.iloc[max(0, len(df1h_i) - 500):], direction
        ):
            return None

        tech = self._technical_scores(last, prev, direction, rsi, adx, zone_h, multi_tf)
        overlay = self._overlay_scores(
            direction,
            astro or self._NEUTRAL_ASTRO,
            sentiment or self._NEUTRAL_SENTIMENT,
            price,
        )

        if bar_time is None and len(df1h_i):
            ts = pd.Timestamp(df1h_i.iloc[-1]["date"])
            bar_time = ts.to_pydatetime() if hasattr(ts, "to_pydatetime") else None

        return self._build_signal(
            direction, price, atr, swings_h, zone_h, zone_d,
            tech, overlay, sentiment or self._NEUTRAL_SENTIMENT,
            astro or self._NEUTRAL_ASTRO, bar_time,
        )

    def evaluate_smc(
        self,
        candles_1d: pd.DataFrame,
        candles_4h: pd.DataFrame,
        candles_1h: pd.DataFrame,
        candles_15m: pd.DataFrame,
        candles_5m: pd.DataFrame,
        astro: dict[str, Any] | None = None,
        sentiment: dict[str, Any] | None = None,
        calendar_safe: bool = True,
        bar_time: datetime | None = None,
        check_risk: bool = True,
        check_session: bool = True,
    ) -> dict[str, Any] | None:
        """Full SMC top-down evaluation (scalp or H1 SMC mode)."""

        if not calendar_safe:
            return None
        if check_risk and not self.risk.can_trade():
            return None
        if check_session:
            ts = bar_time or datetime.now().astimezone()
            open_ok, _ = self.risk.is_trading_session_open_at(ts)
            if not open_ok:
                return None

        if self.cfg.is_scalp_mode():
            sig = self.scalp.evaluate(
                candles_1d, candles_4h, candles_1h, candles_15m, candles_5m, bar_time,
            )
        else:
            sig = self._evaluate_smc_swing(
                candles_1d, candles_4h, candles_1h, bar_time,
            )

        if sig is None:
            return None

        overlay = self._overlay_scores(
            sig["direction"],
            astro or self._NEUTRAL_ASTRO,
            sentiment or self._NEUTRAL_SENTIMENT,
            float(sig["entry"]),
        )
        sig["score"] = int(sig["score"]) + sum(overlay.values())
        sig.update(overlay)
        sig["sentiment"] = sentiment or self._NEUTRAL_SENTIMENT
        sig["astro"] = astro or self._NEUTRAL_ASTRO
        return sig

    def _evaluate_smc_swing(
        self,
        candles_1d: pd.DataFrame,
        candles_4h: pd.DataFrame,
        candles_1h: pd.DataFrame,
        bar_time: datetime | None,
    ) -> dict[str, Any] | None:
        """SMC on 1H entry (no LTF scalp) — D1/H4 bias + H1 sweep/structure."""

        df_1h = self.smc._prep(candles_1h)
        if len(df_1h) < 30:
            return None

        bias, bias_src = self.smc.htf_bias(
            candles_1d,
            candles_4h if self.cfg.SMC_USE_H4_BIAS else None,
        )
        direction = "LONG" if bias == "UP" else "SHORT" if bias == "DOWN" else None
        if direction is None:
            return None

        pools = self.smc.detect_liquidity_pools(df_1h, "1H")
        sweep = self.smc.detect_liquidity_sweep(df_1h, pools, direction)
        displacement = self.smc.detect_displacement(
            df_1h, direction, atr_mult=self.cfg.SMC_DISPLACEMENT_ATR,
        )
        structure = self.smc.detect_structure(df_1h, direction)
        fvgs = self.smc.detect_fvgs(df_1h)
        obs = self.smc.detect_order_blocks(df_1h)
        pd_zone = self.smc.premium_discount(df_1h)
        price = float(df_1h["close"].iloc[-1])

        snap = self.smc.score_setup(
            direction, bias, sweep, displacement, structure, fvgs, obs, price, pd_zone,
            require_sweep=self.cfg.SMC_REQUIRE_SWEEP,
            require_choch=self.cfg.SMC_REQUIRE_CHOCH,
            require_fvg=self.cfg.SMC_REQUIRE_FVG,
            require_ob=self.cfg.SMC_REQUIRE_OB,
            require_displacement=self.cfg.SMC_REQUIRE_DISPLACEMENT,
        )
        if snap.score < self.cfg.SMC_MIN_SCORE:
            return None

        enriched = self.indicators.enrich(df_1h)
        atr = float(enriched.iloc[-1]["atr14"])
        swings = self.fib.detect_swings(df_1h)
        sweep_ext = sweep.sweep_extreme if sweep else (
            float(df_1h["low"].iloc[-8:].min()) if direction == "LONG"
            else float(df_1h["high"].iloc[-8:].max())
        )
        buf = max(self.cfg.FOREX_TICK_SIZE, atr * 0.15)
        sl = sweep_ext - buf if direction == "LONG" else sweep_ext + buf
        risk_u = abs(price - sl)
        rr = max(self.cfg.MIN_RR_RATIO, 1.5 if self.cfg.EXIT_AT_T1 else 2.0)
        t1 = price + risk_u * rr if direction == "LONG" else price - risk_u * rr
        t2 = price + risk_u * (rr * 1.5) if direction == "LONG" else price - risk_u * (rr * 1.5)

        cap = float(self.risk.bot_state.get("capital", self.cfg.CAPITAL))
        qty, _ = self.risk.position_size(price, sl, cap, risk_pct=self.cfg.effective_risk_percent())
        if qty <= 0:
            return None

        return {
            "direction": direction,
            "mode": "smc",
            "score": snap.score,
            "tech_score": snap.score,
            "entry": price,
            "sl": sl,
            "t1": t1,
            "t2": t2,
            "qty": qty,
            "qty_label": "oz" if self.risk._micro_mode(cap) else "lots",
            "risk_per_unit": risk_u,
            "bar_time": bar_time.isoformat() if bar_time else None,
            "smc": {
                "bias": bias,
                "bias_source": bias_src,
                "entry_tf": "1H",
                "reasons": snap.reasons,
                "sweep": sweep.pool_label if sweep else None,
                "structure": snap.structure.kind if snap.structure else None,
                "premium_discount": pd_zone,
            },
        }

    def evaluate(
        self,
        candles_1h: pd.DataFrame,
        candles_1d: pd.DataFrame,
        astro: dict[str, Any],
        sentiment: dict[str, Any],
        calendar_safe: bool,
        candles_4h: pd.DataFrame | None = None,
        candles_15m: pd.DataFrame | None = None,
        candles_5m: pd.DataFrame | None = None,
    ) -> dict[str, Any] | None:
        """Live evaluation wrapper (includes overlays and risk gates)."""

        if self.cfg.is_smc_mode():
            empty = pd.DataFrame(columns=["date", "open", "high", "low", "close", "volume"])
            return self.evaluate_smc(
                candles_1d,
                candles_4h if candles_4h is not None else empty,
                candles_1h,
                candles_15m if candles_15m is not None else empty,
                candles_5m if candles_5m is not None else empty,
                astro=astro,
                sentiment=sentiment,
                calendar_safe=calendar_safe,
                check_risk=True,
                check_session=True,
            )

        return self.evaluate_at_bar(
            candles_1h,
            candles_1d,
            astro=astro,
            sentiment=sentiment,
            calendar_safe=calendar_safe,
            check_risk=True,
            check_session=True,
        )
