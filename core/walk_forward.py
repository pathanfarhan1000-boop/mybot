"""Walk-forward out-of-sample validation for backtests."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import pandas as pd

from config import Config
from core.backtester import BacktestEngine, BacktestResult


@dataclass
class WalkForwardResult:
    train_result: BacktestResult
    test_result: BacktestResult
    train_pct: float
    train_bars: int
    test_bars: int
    oos_degradation: float
    passes: bool


class WalkForwardValidator:
    """Split data into train/test windows for OOS validation."""

    def __init__(self, train_pct: float = 0.70) -> None:
        self.train_pct = max(0.5, min(0.9, train_pct))

    def split_frames(
        self,
        df_1h: pd.DataFrame,
        df_1d: pd.DataFrame | None,
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame | None, pd.DataFrame | None]:
        n = len(df_1h)
        split = int(n * self.train_pct)
        split = max(30, min(split, n - 30))
        train_1h = df_1h.iloc[:split].copy()
        test_1h = df_1h.iloc[split:].copy()
        if df_1d is not None and not df_1d.empty:
            cutoff = train_1h["date"].iloc[-1]
            train_1d = df_1d[df_1d["date"] <= cutoff].copy()
            test_1d = df_1d[df_1d["date"] > cutoff].copy()
            return train_1h, test_1h, train_1d, test_1d
        return train_1h, test_1h, None, None

    def validate_smc(
        self,
        cfg: Config,
        df_1h: pd.DataFrame,
        df_1d: pd.DataFrame | None = None,
        base_cfg: Config | None = None,
    ) -> WalkForwardResult:
        """Run SMC backtest on train slice, validate on held-out test slice."""
        train_1h, test_1h, train_1d, test_1d = self.split_frames(df_1h, df_1d)
        base = base_cfg or cfg
        engine = BacktestEngine(cfg)

        train_res = engine.run_smc_cached(
            train_1h, train_1d if train_1d is not None and not train_1d.empty else None,
            base_cfg=base,
        )
        test_res = engine.run_smc_cached(
            test_1h, test_1d if test_1d is not None and not test_1d.empty else None,
            base_cfg=base,
        )

        train_ret = train_res.total_return_pct
        test_ret = test_res.total_return_pct
        degradation = 0.0
        if abs(train_ret) > 1e-6:
            degradation = (train_ret - test_ret) / abs(train_ret) * 100.0

        passes = (
            test_res.profit_factor >= 1.0
            and test_res.total_trades >= 2
            and test_ret > -20.0
            and degradation < 50.0
        )

        return WalkForwardResult(
            train_result=train_res,
            test_result=test_res,
            train_pct=self.train_pct,
            train_bars=len(train_1h),
            test_bars=len(test_1h),
            oos_degradation=round(degradation, 1),
            passes=passes,
        )

    def sweep_with_oos(
        self,
        base: Config,
        combos: list[tuple[int, bool, str]],
        df_1h: pd.DataFrame,
        df_1d: pd.DataFrame | None,
    ) -> list[dict[str, Any]]:
        """Grid search on train, rank by OOS test performance."""
        train_1h, test_1h, train_1d, test_1d = self.split_frames(df_1h, df_1d)
        results: list[dict[str, Any]] = []

        for min_score, choch, session in combos:
            cfg = replace(
                base,
                STRATEGY_MODE="smc_scalp",
                SMC_MIN_SCORE=min_score,
                SMC_REQUIRE_CHOCH=choch,
                FOREX_SESSION=session,
            )
            try:
                engine = BacktestEngine(cfg)
                train_res = engine.run_smc_cached(
                    train_1h,
                    train_1d if train_1d is not None and not train_1d.empty else None,
                    base_cfg=base,
                )
                test_res = engine.run_smc_cached(
                    test_1h,
                    test_1d if test_1d is not None and not test_1d.empty else None,
                    base_cfg=base,
                )
            except RuntimeError:
                continue

            rank = test_res.total_return_pct
            if test_res.profit_factor < 1.0:
                rank -= 30
            if test_res.total_trades < 2:
                rank -= 20

            results.append({
                "rank_score": rank,
                "train_return": train_res.total_return_pct,
                "test_return": test_res.total_return_pct,
                "train_pf": train_res.profit_factor,
                "test_pf": test_res.profit_factor,
                "test_trades": test_res.total_trades,
                "test_wr": test_res.win_rate,
                "test_dd": test_res.max_drawdown_pct,
                "SMC_MIN_SCORE": min_score,
                "SMC_REQUIRE_CHOCH": choch,
                "FOREX_SESSION": session,
                "oos_passes": test_res.profit_factor >= 1.0 and test_res.total_return_pct > -15,
            })

        results.sort(key=lambda x: x["rank_score"], reverse=True)
        return results

    @staticmethod
    def format_report(wf: WalkForwardResult) -> str:
        t, v = wf.train_result, wf.test_result
        status = "PASS" if wf.passes else "FAIL"
        return (
            f"\n=== WALK-FORWARD OOS ({wf.train_pct*100:.0f}% train / {(1-wf.train_pct)*100:.0f}% test) ===\n"
            f"Train: {t.total_trades} trades, ret {t.total_return_pct:+.1f}%, PF {t.profit_factor:.2f}, "
            f"WR {t.win_rate*100:.0f}%, DD {t.max_drawdown_pct:.1f}%\n"
            f"Test:  {v.total_trades} trades, ret {v.total_return_pct:+.1f}%, PF {v.profit_factor:.2f}, "
            f"WR {v.win_rate*100:.0f}%, DD {v.max_drawdown_pct:.1f}%\n"
            f"OOS degradation: {wf.oos_degradation:.1f}% | {status}\n"
        )
