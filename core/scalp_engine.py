"""LTF scalp entries: HTF bias → M15/M5 sweep + CHoCH + FVG/OB retest."""

from __future__ import annotations

from datetime import datetime
from typing import Any

import pandas as pd

from config import Config
from core.indicators import IndicatorEngine
from core.risk_manager import RiskManager
from core.smc_engine import SMCEngine, SMCSnapshot


class ScalpEngine:
    """Top-down SMC scalp: D1/H4 bias, H1 POI, M15/M5 execution."""

    def __init__(self, cfg: Config, smc: SMCEngine, risk: RiskManager) -> None:
        self.cfg = cfg
        self.smc = smc
        self.risk = risk
        self.indicators = IndicatorEngine()

    def _direction_from_bias(self, bias: str) -> str | None:
        if bias == "UP":
            return "LONG"
        if bias == "DOWN":
            return "SHORT"
        return None

    def _entry_tf_label(self) -> str:
        return self.cfg.SCALP_ENTRY_TF.strip().lower()

    def _select_entry_df(
        self,
        df_15m: pd.DataFrame,
        df_5m: pd.DataFrame,
    ) -> tuple[pd.DataFrame, str]:
        tf = self._entry_tf_label()
        if tf in {"5m", "5"} and len(df_5m) >= 20:
            return df_5m, "5m"
        return df_15m, "15m"

    def _sl_beyond_sweep(
        self,
        direction: str,
        entry: float,
        sweep_extreme: float,
        atr: float,
        tick_size: float,
    ) -> float:
        buf = max(tick_size, abs(entry) * 1e-6, atr * 0.15)
        if direction == "LONG":
            sl = sweep_extreme - buf
            max_down = entry * (self.cfg.SCALP_MAX_SL_PCT / 100.0)
            if entry - sl > max_down:
                sl = entry - max_down
            return sl
        sl = sweep_extreme + buf
        max_up = entry * (self.cfg.SCALP_MAX_SL_PCT / 100.0)
        if sl - entry > max_up:
            sl = entry + max_up
        return sl

    def _target_liquidity(
        self,
        direction: str,
        entry: float,
        sl: float,
        pools: list,
    ) -> tuple[float, float]:
        risk = abs(entry - sl)
        rr = max(self.cfg.SCALP_MIN_RR, self.cfg.MIN_RR_RATIO)
        if direction == "LONG":
            t1 = entry + risk * rr
            bsl = [p.price for p in pools if p.kind == "BSL" and p.price > entry]
            t2 = min(bsl) if bsl else entry + risk * (rr * 1.5)
            if t2 <= t1:
                t2 = entry + risk * (rr * 1.5)
        else:
            t1 = entry - risk * rr
            ssl = [p.price for p in pools if p.kind == "SSL" and p.price < entry]
            t2 = max(ssl) if ssl else entry - risk * (rr * 1.5)
            if t2 >= t1:
                t2 = entry - risk * (rr * 1.5)
        return t1, t2

    def _select_entry_df(
        self,
        df_15m: pd.DataFrame,
        df_5m: pd.DataFrame,
    ) -> tuple[pd.DataFrame, str]:
        tf = self._entry_tf_label()
        if tf in {"5m", "5"} and len(df_5m) >= 20:
            return df_5m, "5m"
        return df_15m, "15m"

    def evaluate(
        self,
        df_1d: pd.DataFrame,
        df_h4: pd.DataFrame,
        df_1h: pd.DataFrame,
        df_15m: pd.DataFrame,
        df_5m: pd.DataFrame,
        bar_time: datetime | None = None,
    ) -> dict[str, Any] | None:
        """Evaluate 15m and/or 5m; picks best score when SCALP_ENTRY_TF=both."""

        tf = self._entry_tf_label()
        if tf in {"both", "dual"}:
            sig15 = self._evaluate_tf(df_1d, df_h4, df_1h, df_15m, "15m", bar_time)
            sig5 = self._evaluate_tf(df_1d, df_h4, df_1h, df_5m, "5m", bar_time)
            candidates = [s for s in (sig15, sig5) if s]
            return max(candidates, key=lambda s: int(s["score"])) if candidates else None

        df_entry, entry_tf = self._select_entry_df(df_15m, df_5m)
        return self._evaluate_tf(df_1d, df_h4, df_1h, df_entry, entry_tf, bar_time)

    def _evaluate_tf(
        self,
        df_1d: pd.DataFrame,
        df_h4: pd.DataFrame,
        df_1h: pd.DataFrame,
        df_entry: pd.DataFrame,
        entry_tf: str,
        bar_time: datetime | None,
    ) -> dict[str, Any] | None:
        min_score = self.cfg.SMC_MIN_SCORE
        bias, bias_src = self.smc.htf_bias(
            df_1d,
            df_h4 if self.cfg.SMC_USE_H4_BIAS else None,
        )
        direction = self._direction_from_bias(bias)
        if direction is None:
            return None

        df_1h_p = self.smc._prep(df_1h)
        df_entry_p = self.smc._prep(df_entry)
        if len(df_1h_p) < 30 or len(df_entry_p) < 20:
            return None

        pools_h1 = self.smc.detect_liquidity_pools(df_1h_p, "1H")
        pools_ltf = self.smc.detect_liquidity_pools(df_entry_p, entry_tf)
        all_pools = pools_h1 + pools_ltf

        sweep = self.smc.detect_liquidity_sweep(df_entry_p, all_pools, direction)
        displacement = self.smc.detect_displacement(
            df_entry_p, direction, atr_mult=self.cfg.SMC_DISPLACEMENT_ATR,
        )
        structure = self.smc.detect_structure(df_entry_p, direction)
        fvgs = self.smc.detect_fvgs(df_entry_p)
        obs = self.smc.detect_order_blocks(df_entry_p)
        pd_zone = self.smc.premium_discount(df_1h_p)

        price = float(df_entry_p["close"].iloc[-1])
        snap = self.smc.score_setup(
            direction,
            bias,
            sweep,
            displacement,
            structure,
            fvgs,
            obs,
            price,
            pd_zone,
            require_sweep=self.cfg.SMC_REQUIRE_SWEEP,
            require_choch=self.cfg.SMC_REQUIRE_CHOCH,
            require_fvg=self.cfg.SMC_REQUIRE_FVG,
            require_ob=self.cfg.SMC_REQUIRE_OB,
            require_displacement=self.cfg.SMC_REQUIRE_DISPLACEMENT,
        )
        snap.bias_source = bias_src
        snap.pools = all_pools

        if snap.score < min_score:
            return None

        df_enriched = self.indicators.enrich(df_entry_p)
        atr = float(df_enriched.iloc[-1]["atr14"])
        if pd.isna(atr) or atr <= 0:
            atr = abs(price * 0.002)

        sweep_ext = sweep.sweep_extreme if sweep else (
            float(df_entry_p["low"].iloc[-8:].min()) if direction == "LONG"
            else float(df_entry_p["high"].iloc[-8:].max())
        )
        sl = self._sl_beyond_sweep(
            direction, price, sweep_ext, atr, self.cfg.FOREX_TICK_SIZE,
        )
        t1, t2 = self._target_liquidity(direction, price, sl, all_pools)

        cap = float(self.risk.bot_state.get("capital", self.cfg.CAPITAL))
        risk_pct = self.cfg.effective_risk_percent()
        qty, _ = self.risk.position_size(price, sl, cap, risk_pct=risk_pct)
        if qty <= 0:
            return None

        qty_label = "oz" if self.risk._micro_mode(cap) else "lots"

        return {
            "direction": direction,
            "mode": "smc_scalp",
            "score": snap.score,
            "tech_score": snap.score,
            "entry": price,
            "sl": sl,
            "t1": t1,
            "t2": t2,
            "qty": qty,
            "qty_label": qty_label,
            "risk_per_unit": abs(price - sl),
            "bar_time": bar_time.isoformat() if bar_time else None,
            "smc": {
                "bias": bias,
                "bias_source": bias_src,
                "entry_tf": entry_tf,
                "reasons": snap.reasons,
                "sweep": sweep.pool_label if sweep else None,
                "structure": snap.structure.kind if snap.structure else None,
                "premium_discount": pd_zone,
            },
        }
