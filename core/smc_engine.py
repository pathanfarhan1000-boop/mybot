"""Smart Money Concepts: liquidity pools, structure, FVG, OB, displacement."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from core.fibonacci import FibonacciEngine
from core.indicators import IndicatorEngine


@dataclass
class LiquidityPool:
    price: float
    kind: str  # BSL | SSL
    label: str  # pdh, pdl, asian_high, swing_high, equal_lows, ...
    strength: int = 1


@dataclass
class FairValueGap:
    top: float
    bottom: float
    mid: float
    direction: str  # LONG | SHORT
    bar_index: int
    filled: bool = False


@dataclass
class OrderBlock:
    top: float
    bottom: float
    mid: float
    direction: str
    bar_index: int


@dataclass
class StructureEvent:
    kind: str  # BOS | CHOCH | MSS
    direction: str  # LONG | SHORT
    level: float
    bar_index: int


@dataclass
class LiquiditySweep:
    direction: str
    level: float
    sweep_extreme: float
    bar_index: int
    pool_label: str


@dataclass
class SMCSnapshot:
    bias: str  # UP | DOWN | NEUTRAL
    bias_source: str
    pools: list[LiquidityPool] = field(default_factory=list)
    sweep: LiquiditySweep | None = None
    displacement: dict[str, Any] | None = None
    structure: StructureEvent | None = None
    fvgs: list[FairValueGap] = field(default_factory=list)
    order_blocks: list[OrderBlock] = field(default_factory=list)
    premium_discount: str = ""  # premium | discount | equilibrium
    score: int = 0
    reasons: list[str] = field(default_factory=list)


class SMCEngine:
    """ICT/SMC analysis: BSL/SSL → sweep → displacement → CHOCH → FVG/OB."""

    ASIAN_START_UTC = 0.0
    ASIAN_END_UTC = 7.0
    EQ_TOLERANCE = 0.003

    def __init__(self) -> None:
        self.fib = FibonacciEngine()
        self.indicators = IndicatorEngine()

    @staticmethod
    def _prep(df: pd.DataFrame) -> pd.DataFrame:
        if df is None or df.empty:
            return pd.DataFrame(columns=["date", "open", "high", "low", "close", "volume"])
        out = df.copy().sort_values("date").reset_index(drop=True)
        for col in ("open", "high", "low", "close"):
            out[col] = out[col].astype(float)
        out["date"] = pd.to_datetime(out["date"], utc=True)
        return out

    def resample_4h(self, df1h: pd.DataFrame) -> pd.DataFrame:
        work = self._prep(df1h).set_index("date")
        h4 = work.resample("4h").agg(
            {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
        ).dropna(subset=["close"])
        return h4.reset_index()

    def htf_bias(self, df1d: pd.DataFrame, df_h4: pd.DataFrame | None = None) -> tuple[str, str]:
        """D1 + optional H4 trend alignment."""

        d1 = self._prep(df1d)
        if len(d1) < 50:
            return "NEUTRAL", "insufficient_d1"

        close = d1["close"]
        ema50 = float(self.indicators.ema(close, 50).iloc[-1])
        ema200 = float(self.indicators.ema(close, 200).iloc[-1])
        price = float(close.iloc[-1])
        swings_d = self.fib.detect_swings(d1)
        rsi_d = float(self.indicators.rsi(close, 14).iloc[-1])

        d1_up = price > ema50 > ema200 and swings_d["trend"] == "UP" and rsi_d < 72
        d1_down = price < ema50 < ema200 and swings_d["trend"] == "DOWN" and rsi_d > 28

        if df_h4 is not None and not df_h4.empty:
            h4 = self._prep(df_h4)
            if len(h4) >= 30:
                c4 = h4["close"]
                e50 = float(self.indicators.ema(c4, 50).iloc[-1])
                e200 = float(self.indicators.ema(c4, 200).iloc[-1])
                p4 = float(c4.iloc[-1])
                sw4 = self.fib.detect_swings(h4)
                h4_up = p4 > e50 > e200 and sw4["trend"] == "UP"
                h4_down = p4 < e50 < e200 and sw4["trend"] == "DOWN"
                if d1_up and h4_up:
                    return "UP", "d1_h4_aligned"
                if d1_down and h4_down:
                    return "DOWN", "d1_h4_aligned"
                if d1_up and not h4_down:
                    return "UP", "d1_primary"
                if d1_down and not h4_up:
                    return "DOWN", "d1_primary"
                return "NEUTRAL", "d1_h4_conflict"

        if d1_up:
            return "UP", "d1_only"
        if d1_down:
            return "DOWN", "d1_only"
        return "NEUTRAL", "d1_neutral"

    def _asian_range(self, df: pd.DataFrame) -> tuple[float | None, float | None]:
        """Asian session high/low (00:00–07:00 UTC) on the current UTC day."""

        work = self._prep(df)
        if work.empty:
            return None, None
        last_day = work["date"].iloc[-1].date()
        day = work[work["date"].dt.date == last_day]
        hours = day["date"].dt.hour + day["date"].dt.minute / 60.0
        asian = day[(hours >= self.ASIAN_START_UTC) & (hours < self.ASIAN_END_UTC)]
        if len(asian) < 2:
            return None, None
        return float(asian["high"].max()), float(asian["low"].min())

    def _prev_day_hl(self, df: pd.DataFrame) -> tuple[float | None, float | None]:
        work = self._prep(df)
        if len(work) < 2:
            return None, None
        days = work["date"].dt.date.unique()
        if len(days) < 2:
            return None, None
        prev = work[work["date"].dt.date == days[-2]]
        if prev.empty:
            return None, None
        return float(prev["high"].max()), float(prev["low"].min())

    def _equal_levels(self, df: pd.DataFrame, tolerance_pct: float = 0.0015) -> tuple[list[float], list[float]]:
        """Detect equal highs (BSL) and equal lows (SSL)."""

        work = self._prep(df)
        if len(work) < 10:
            return [], []
        window = work.iloc[-40:]
        highs = window["high"].values
        lows = window["low"].values
        eq_highs: list[float] = []
        eq_lows: list[float] = []
        for i in range(len(window)):
            for j in range(i + 1, len(window)):
                ref = max(highs[i], highs[j], 1e-9)
                if abs(highs[i] - highs[j]) / ref <= tolerance_pct:
                    eq_highs.append((highs[i] + highs[j]) / 2)
                ref_l = max(lows[i], lows[j], 1e-9)
                if abs(lows[i] - lows[j]) / ref_l <= tolerance_pct:
                    eq_lows.append((lows[i] + lows[j]) / 2)
        return eq_highs[-3:], eq_lows[-3:]

    def detect_liquidity_pools(self, df: pd.DataFrame, tf_label: str = "1H") -> list[LiquidityPool]:
        """Mark BSL/SSL: PDH/PDL, Asian range, swings, equal highs/lows."""

        work = self._prep(df)
        pools: list[LiquidityPool] = []
        if work.empty:
            return pools

        pdh, pdl = self._prev_day_hl(work)
        if pdh is not None:
            pools.append(LiquidityPool(pdh, "BSL", f"pdh_{tf_label}", 3))
        if pdl is not None:
            pools.append(LiquidityPool(pdl, "SSL", f"pdl_{tf_label}", 3))

        ah, al = self._asian_range(work)
        if ah is not None:
            pools.append(LiquidityPool(ah, "BSL", "asian_high", 2))
        if al is not None:
            pools.append(LiquidityPool(al, "SSL", "asian_low", 2))

        swings = self.fib.detect_swings(work)
        if pd.notna(swings["swing_high"]):
            pools.append(LiquidityPool(float(swings["swing_high"]), "BSL", f"swing_high_{tf_label}", 2))
        if pd.notna(swings["swing_low"]):
            pools.append(LiquidityPool(float(swings["swing_low"]), "SSL", f"swing_low_{tf_label}", 2))

        eq_h, eq_l = self._equal_levels(work)
        for i, px in enumerate(eq_h):
            pools.append(LiquidityPool(px, "BSL", f"equal_high_{i}", 2))
        for i, px in enumerate(eq_l):
            pools.append(LiquidityPool(px, "SSL", f"equal_low_{i}", 2))

        return pools

    def premium_discount(self, df: pd.DataFrame) -> str:
        """Price relative to 50% of recent dealing range."""

        work = self._prep(df)
        if len(work) < 5:
            return "equilibrium"
        window = work.iloc[-30:]
        hi = float(window["high"].max())
        lo = float(window["low"].min())
        mid = (hi + lo) / 2
        price = float(work["close"].iloc[-1])
        if price > mid * (1 + self.EQ_TOLERANCE):
            return "premium"
        if price < mid * (1 - self.EQ_TOLERANCE):
            return "discount"
        return "equilibrium"

    def detect_fvgs(self, df: pd.DataFrame, lookback: int = 30) -> list[FairValueGap]:
        """3-candle FVG: gap between candle[i-2] and candle[i]."""

        work = self._prep(df)
        fvgs: list[FairValueGap] = []
        if len(work) < 3:
            return fvgs
        start = max(2, len(work) - lookback)
        for i in range(start, len(work)):
            c0 = work.iloc[i - 2]
            c2 = work.iloc[i]
            # Bullish FVG: c0 high < c2 low
            if float(c0["high"]) < float(c2["low"]):
                top = float(c2["low"])
                bottom = float(c0["high"])
                fvgs.append(
                    FairValueGap(top, bottom, (top + bottom) / 2, "LONG", i)
                )
            # Bearish FVG: c0 low > c2 high
            if float(c0["low"]) > float(c2["high"]):
                top = float(c0["low"])
                bottom = float(c2["high"])
                fvgs.append(
                    FairValueGap(top, bottom, (top + bottom) / 2, "SHORT", i)
                )
        return fvgs[-10:]

    def detect_order_blocks(self, df: pd.DataFrame, lookback: int = 25) -> list[OrderBlock]:
        """Last opposite candle before a displacement move."""

        work = self._prep(df)
        obs: list[OrderBlock] = []
        if len(work) < 5:
            return obs
        atr = self.indicators.atr(work, 14)
        start = max(4, len(work) - lookback)
        for i in range(start, len(work)):
            cur = work.iloc[i]
            prev = work.iloc[i - 1]
            a = float(atr.iloc[i]) if pd.notna(atr.iloc[i]) else abs(float(cur["close"]) * 0.002)
            body = abs(float(cur["close"]) - float(cur["open"]))
            if body < a * 1.2:
                continue
            # Bullish displacement → bearish OB before it
            if float(cur["close"]) > float(cur["open"]) and body >= a * 1.2:
                for j in range(i - 1, max(i - 6, -1), -1):
                    b = work.iloc[j]
                    if float(b["close"]) < float(b["open"]):
                        obs.append(
                            OrderBlock(
                                float(b["high"]),
                                float(b["low"]),
                                (float(b["high"]) + float(b["low"])) / 2,
                                "LONG",
                                j,
                            )
                        )
                        break
            # Bearish displacement → bullish OB before it
            if float(cur["close"]) < float(cur["open"]) and body >= a * 1.2:
                for j in range(i - 1, max(i - 6, -1), -1):
                    b = work.iloc[j]
                    if float(b["close"]) > float(b["open"]):
                        obs.append(
                            OrderBlock(
                                float(b["high"]),
                                float(b["low"]),
                                (float(b["high"]) + float(b["low"])) / 2,
                                "SHORT",
                                j,
                            )
                        )
                        break
        return obs[-8:]

    def _swing_points(self, df: pd.DataFrame, left: int = 2, right: int = 2) -> tuple[list[tuple[int, float]], list[tuple[int, float]]]:
        work = self._prep(df)
        sh: list[tuple[int, float]] = []
        sl: list[tuple[int, float]] = []
        for i in range(left, len(work) - right):
            h = float(work.iloc[i]["high"])
            l = float(work.iloc[i]["low"])
            if h >= float(work.iloc[i - left : i + right + 1]["high"].max()):
                sh.append((i, h))
            if l <= float(work.iloc[i - left : i + right + 1]["low"].min()):
                sl.append((i, l))
        return sh, sl

    def detect_structure(self, df: pd.DataFrame, direction: str) -> StructureEvent | None:
        """BOS (continuation) or CHoCH/MSS (reversal) on recent swings."""

        work = self._prep(df)
        if len(work) < 10:
            return None
        sh, sl = self._swing_points(work.iloc[-40:])
        if len(sh) < 2 or len(sl) < 2:
            return None
        last_close = float(work["close"].iloc[-1])
        last_idx = len(work) - 1

        if direction == "LONG":
            prev_sh = sh[-2][1]
            if last_close > prev_sh:
                kind = "CHOCH" if sl[-1][1] < sl[-2][1] else "BOS"
                return StructureEvent(kind, "LONG", prev_sh, last_idx)
        else:
            prev_sl = sl[-2][1]
            if last_close < prev_sl:
                kind = "CHOCH" if sh[-1][1] > sh[-2][1] else "BOS"
                return StructureEvent(kind, "SHORT", prev_sl, last_idx)
        return None

    def detect_displacement(self, df: pd.DataFrame, direction: str, atr_mult: float = 1.3) -> dict[str, Any] | None:
        """Strong impulsive candle in trade direction."""

        work = self._prep(df)
        if len(work) < 15:
            return None
        atr = self.indicators.atr(work, 14)
        last = work.iloc[-1]
        a = float(atr.iloc[-1]) if pd.notna(atr.iloc[-1]) else 0.0
        body = abs(float(last["close"]) - float(last["open"]))
        if a <= 0:
            return None
        if direction == "LONG" and float(last["close"]) > float(last["open"]) and body >= a * atr_mult:
            return {"bar_index": len(work) - 1, "body": body, "atr": a, "direction": "LONG"}
        if direction == "SHORT" and float(last["close"]) < float(last["open"]) and body >= a * atr_mult:
            return {"bar_index": len(work) - 1, "body": body, "atr": a, "direction": "SHORT"}
        return None

    def detect_liquidity_sweep(
        self,
        df: pd.DataFrame,
        pools: list[LiquidityPool],
        direction: str,
        lookback: int = 8,
    ) -> LiquiditySweep | None:
        """Wick through BSL/SSL pool then close back inside (ICT raid)."""

        work = self._prep(df)
        if len(work) < lookback + 1 or not pools:
            return None
        window = work.iloc[-lookback:]
        last = window.iloc[-1]
        relevant = [p for p in pools if p.kind == ("SSL" if direction == "LONG" else "BSL")]
        if not relevant:
            return None

        best: LiquiditySweep | None = None
        for pool in sorted(relevant, key=lambda p: -p.strength):
            if direction == "LONG":
                swept = float(last["low"]) < pool.price
                reclaim = float(last["close"]) > pool.price
                if swept and reclaim:
                    best = LiquiditySweep(
                        "LONG", pool.price, float(last["low"]),
                        len(work) - 1, pool.label,
                    )
                    break
            else:
                swept = float(last["high"]) > pool.price
                reclaim = float(last["close"]) < pool.price
                if swept and reclaim:
                    best = LiquiditySweep(
                        "SHORT", pool.price, float(last["high"]),
                        len(work) - 1, pool.label,
                    )
                    break
        return best

    def price_in_zone(self, price: float, top: float, bottom: float, tolerance_pct: float = 0.002) -> bool:
        lo, hi = min(top, bottom), max(top, bottom)
        pad = price * tolerance_pct
        return lo - pad <= price <= hi + pad

    def score_setup(
        self,
        direction: str,
        bias: str,
        sweep: LiquiditySweep | None,
        displacement: dict[str, Any] | None,
        structure: StructureEvent | None,
        fvgs: list[FairValueGap],
        order_blocks: list[OrderBlock],
        price: float,
        premium_discount: str,
        require_sweep: bool,
        require_choch: bool,
        require_fvg: bool,
        require_ob: bool,
        require_displacement: bool,
    ) -> SMCSnapshot:
        """Score SMC confluence and apply gates."""

        snap = SMCSnapshot(bias=bias, bias_source="", pools=[])
        snap.premium_discount = premium_discount
        reasons: list[str] = []
        score = 0

        dir_bias = "UP" if direction == "LONG" else "DOWN"
        if bias == dir_bias:
            score += 2
            reasons.append("htf_bias")
        elif bias == "NEUTRAL":
            score += 0
            reasons.append("neutral_bias")
        else:
            reasons.append("bias_conflict")
            snap.score = 0
            snap.reasons = reasons
            return snap

        if sweep:
            score += 3
            snap.sweep = sweep
            reasons.append(f"sweep_{sweep.pool_label}")
        elif require_sweep:
            snap.reasons = ["no_sweep"]
            snap.score = 0
            return snap

        if displacement:
            score += 2
            snap.displacement = displacement
            reasons.append("displacement")
        elif require_displacement:
            snap.reasons = ["no_displacement"]
            snap.score = 0
            return snap

        if structure:
            if structure.kind in {"CHOCH", "MSS"}:
                score += 3
                reasons.append(f"{structure.kind.lower()}")
            else:
                score += 1
                reasons.append("bos")
            snap.structure = structure
        elif require_choch:
            snap.reasons = ["no_choch"]
            snap.score = 0
            return snap

        dir_fvgs = [f for f in fvgs if f.direction == direction]
        snap.fvgs = dir_fvgs
        fvg_hit = any(self.price_in_zone(price, f.top, f.bottom) for f in dir_fvgs[-3:])
        if fvg_hit:
            score += 2
            reasons.append("fvg_entry")
        elif require_fvg:
            snap.reasons = ["no_fvg"]
            snap.score = 0
            return snap

        dir_obs = [o for o in order_blocks if o.direction == direction]
        snap.order_blocks = dir_obs
        ob_hit = any(self.price_in_zone(price, o.top, o.bottom) for o in dir_obs[-3:])
        if ob_hit:
            score += 2
            reasons.append("ob_entry")
        elif require_ob:
            snap.reasons = ["no_ob"]
            snap.score = 0
            return snap

        if direction == "LONG" and premium_discount == "discount":
            score += 1
            reasons.append("discount_zone")
        elif direction == "SHORT" and premium_discount == "premium":
            score += 1
            reasons.append("premium_zone")

        snap.score = score
        snap.reasons = reasons
        return snap
