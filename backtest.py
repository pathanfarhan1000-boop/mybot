#!/usr/bin/env python3
"""Run XAU/USD strategy backtest and optional parameter sweep."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import pandas as pd

from config import Config
from core.backtester import BacktestEngine
from core.data_store import DataStore
from core.ltf_backtester import LtfBacktestEngine
from core.walk_forward import WalkForwardValidator


def _patch_env(text: str, key: str, value: str) -> str:
    import re

    pattern = rf"^{re.escape(key)}=.*$"
    replacement = f"{key}={value}"
    if re.search(pattern, text, flags=re.MULTILINE):
        return re.sub(pattern, replacement, text, count=1, flags=re.MULTILINE)
    return text.rstrip() + f"\n{replacement}\n"


def _run_wfo_sweep(base: Config) -> dict | None:
    """OOS grid search — optimize on train, rank by test performance."""
    from core.backtester import BacktestEngine

    store = DataStore(base)
    frames = store.load_backtest_frames(days=base.BACKTEST_DAYS if base.BACKTEST_DAYS > 0 else None)
    df_1h, df_1d = frames["1H"], frames["1D"]
    if df_1h.empty:
        print("No 1H data — run: python download_data.py", file=sys.stderr)
        return None

    BacktestEngine.clear_smc_cache()
    combos: list[tuple[int, bool, str]] = []
    for min_score in (4, 5, 6, 7):
        for choch in (True, False):
            for session in ("silver_bullet", "24h"):
                combos.append((min_score, choch, session))

    wfo = WalkForwardValidator(train_pct=base.WFO_TRAIN_PCT)
    results = wfo.sweep_with_oos(base, combos, df_1h, df_1d if not df_1d.empty else None)

    print(f"\n=== OOS WFO SWEEP ({base.WFO_TRAIN_PCT*100:.0f}% train) ===\n")
    for i, row in enumerate(results[:10], 1):
        print(
            f"{i}. TEST ret={row['test_return']:+.1f}% PF={row['test_pf']:.2f} "
            f"trades={row['test_trades']} | train {row['train_return']:+.1f}% | "
            f"score>={row['SMC_MIN_SCORE']} choch={row['SMC_REQUIRE_CHOCH']} "
            f"session={row['FOREX_SESSION']} {'✓ OOS' if row['oos_passes'] else '✗'}"
        )

    passing = [r for r in results if r["oos_passes"]]
    return passing[0] if passing else (results[0] if results else None)


def _run_smc_sweep(base: Config) -> dict | None:
    """Grid search SMC_MIN_SCORE, CHOCH, session — uses one-time SMC cache."""

    from dataclasses import replace

    store = DataStore(base)
    if store.load("1H").empty:
        print("No cached data — run: python download_data.py", file=sys.stderr)
        return None

    BacktestEngine.clear_smc_cache()

    days = base.BACKTEST_DAYS if base.BACKTEST_DAYS > 0 else None
    frames = store.load_backtest_frames(days=days)
    df1h, df1d = frames["1H"], frames["1D"]
    if df1h.empty:
        print("No 1H data — run: python download_data.py", file=sys.stderr)
        return None
    if days and days > 0:
        print(f"  Sweep window: last {days} days ({len(df1h)} x 1H bars)\n", flush=True)

    combos: list[tuple[int, bool, str]] = []
    for min_score in (4, 5, 6, 7):
        for choch in (True, False):
            for session in ("silver_bullet", "24h"):
                combos.append((min_score, choch, session))

    total = len(combos)
    best: list[tuple[float, dict]] = []

    print(f"\n=== SMC SWEEP ({total} combos, cached — fast) ===\n")

    for n, (min_score, choch, session) in enumerate(combos, 1):
        cfg = replace(
            base,
            STRATEGY_MODE="smc_scalp",
            SMC_MIN_SCORE=min_score,
            SMC_REQUIRE_CHOCH=choch,
            FOREX_SESSION=session,
        )
        try:
            res = BacktestEngine(cfg).run_smc_cached(
                df1h, df1d if not df1d.empty else None, base_cfg=base,
            )
        except RuntimeError as exc:
            print(f"  [{n}/{total}] score>={min_score} choch={choch} session={session} — skip ({exc})")
            continue

        rank_score = res.total_return_pct
        if res.profit_factor < 1.0:
            rank_score -= 30
        if res.total_trades < 3:
            rank_score -= 20
        elif res.total_trades < 8:
            rank_score -= 5

        row = {
            "return_pct": res.total_return_pct,
            "pf": res.profit_factor,
            "wr": res.win_rate,
            "trades": res.total_trades,
            "dd": res.max_drawdown_pct,
            "SMC_MIN_SCORE": min_score,
            "SMC_REQUIRE_CHOCH": choch,
            "FOREX_SESSION": session,
        }
        best.append((rank_score, row))
        print(
            f"  [{n}/{total}] score>={min_score} choch={choch} session={session:14s} → "
            f"{res.total_trades:2d} trades WR={res.win_rate*100:4.0f}% "
            f"PF={res.profit_factor:4.2f} ret={res.total_return_pct:+5.1f}% DD={res.max_drawdown_pct:4.1f}%"
        )

    best.sort(key=lambda x: x[0], reverse=True)
    print("\n=== TOP 10 SMC PARAMETER SETS ===")
    for rank, (_, row) in enumerate(best[:10], 1):
        print(
            f"{rank}. return={row['return_pct']:+.1f}% PF={row['pf']:.2f} "
            f"WR={row['wr']*100:.0f}% trades={row['trades']} DD={row['dd']:.1f}% | "
            f"SMC_MIN_SCORE={row['SMC_MIN_SCORE']} CHOCH={row['SMC_REQUIRE_CHOCH']} "
            f"session={row['FOREX_SESSION']}"
        )

    if best:
        top = best[0][1]
        print("\n=== RECOMMENDED .env TWEAKS (best ranked) ===")
        print(f"SMC_MIN_SCORE={top['SMC_MIN_SCORE']}")
        print(f"SMC_REQUIRE_CHOCH={'true' if top['SMC_REQUIRE_CHOCH'] else 'false'}")
        print(f"FOREX_SESSION={top['FOREX_SESSION']}")
        return top
    return None


def _run_sweep(base: Config) -> None:
    """Grid search key parameters and print top combinations."""

    from dataclasses import replace

    best: list[tuple[float, dict]] = []
    for min_tech in (3, 4, 5):
        for min_conf in (5, 6, 7):
            for adx in (18.0, 20.0, 25.0):
                for rr in (1.5, 2.0, 2.5):
                    cfg = replace(
                        base,
                        MIN_TECH_SCORE=min_tech,
                        MIN_CONFLUENCE_SCORE=min_conf,
                        ADX_MIN=adx,
                        MIN_RR_RATIO=rr,
                    )
                    try:
                        res = BacktestEngine(cfg).load_and_run()
                    except RuntimeError:
                        continue
                    score = res.total_return_pct
                    if res.profit_factor < 1.0 or res.total_trades < 5:
                        score -= 50
                    best.append(
                        (
                            score,
                            {
                                "return_pct": res.total_return_pct,
                                "pf": res.profit_factor,
                                "wr": res.win_rate,
                                "trades": res.total_trades,
                                "dd": res.max_drawdown_pct,
                                "MIN_TECH_SCORE": min_tech,
                                "MIN_CONFLUENCE_SCORE": min_conf,
                                "ADX_MIN": adx,
                                "MIN_RR_RATIO": rr,
                            },
                        )
                    )

    best.sort(key=lambda x: x[0], reverse=True)
    print("\n=== TOP 10 PARAMETER SETS ===")
    for rank, (_, row) in enumerate(best[:10], 1):
        print(
            f"{rank}. return={row['return_pct']:+.1f}% PF={row['pf']:.2f} "
            f"WR={row['wr']*100:.0f}% trades={row['trades']} DD={row['dd']:.1f}% | "
            f"tech>={row['MIN_TECH_SCORE']} conf>={row['MIN_CONFLUENCE_SCORE']} "
            f"adx>={row['ADX_MIN']} rr={row['MIN_RR_RATIO']}"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description="Backtest XAU/USD confluence strategy")
    parser.add_argument("--sweep", action="store_true", help="Run swing parameter grid search")
    parser.add_argument("--smc-sweep", action="store_true", help="Run SMC parameter grid search")
    parser.add_argument("--ltf", choices=("15m", "5m", "both"), help="Run true LTF backtest")
    parser.add_argument("--ltf-sweep", action="store_true", help="Compare 15m vs 5m vs both")
    parser.add_argument("--wfo", action="store_true", help="Walk-forward OOS validation on current config")
    parser.add_argument("--wfo-sweep", action="store_true", help="OOS sweep (train 70%% / test 30%%)")
    parser.add_argument("--min-tech", type=int, help="Override MIN_TECH_SCORE")
    parser.add_argument("--min-score", type=int, help="Override MIN_CONFLUENCE_SCORE")
    parser.add_argument("--adx", type=float, help="Override ADX_MIN")
    parser.add_argument("--rr", type=float, help="Override MIN_RR_RATIO")
    args = parser.parse_args()

    cfg = Config.from_env()
    if args.min_tech is not None:
        os.environ["MIN_TECH_SCORE"] = str(args.min_tech)
        cfg = Config.from_env()
    if args.min_score is not None:
        os.environ["MIN_CONFLUENCE_SCORE"] = str(args.min_score)
        cfg = Config.from_env()
    if args.adx is not None:
        os.environ["ADX_MIN"] = str(args.adx)
        cfg = Config.from_env()
    if args.rr is not None:
        os.environ["MIN_RR_RATIO"] = str(args.rr)
        cfg = Config.from_env()

    if args.ltf_sweep:
        cfg = Config.from_env()
        print("\n=== LTF COMPARISON (daily trade focus) ===\n")
        for mode, ltf in (("15m only", "15m"), ("5m only", "5m")):
            os.environ["SCALP_ENTRY_TF"] = ltf
            c = Config.from_env()
            try:
                r = LtfBacktestEngine(c).load_and_run_ltf(ltf)
                days = max(c.BACKTEST_DAYS, 1)
                print(
                    f"{mode}: {r.total_trades} trades ({r.total_trades/(days/30.44):.1f}/mo) "
                    f"WR={r.win_rate*100:.0f}% ret={r.total_return_pct:+.1f}% PF={r.profit_factor:.2f}"
                )
            except RuntimeError as e:
                print(f"{mode}: skip ({e})")
        os.environ["SCALP_ENTRY_TF"] = "both"
        c = Config.from_env()
        try:
            r = LtfBacktestEngine(c).load_and_run_ltf("15m")
            days = max(c.BACKTEST_DAYS, 1)
            print(
                f"both (live): {r.total_trades} trades ({r.total_trades/(days/30.44):.1f}/mo) "
                f"WR={r.win_rate*100:.0f}% ret={r.total_return_pct:+.1f}%"
            )
        except RuntimeError as e:
            print(f"both: skip ({e})")
        return 0

    if args.ltf:
        cfg = Config.from_env()
        if args.ltf == "both":
            os.environ["SCALP_ENTRY_TF"] = "both"
            cfg = Config.from_env()
            result = LtfBacktestEngine(cfg).load_and_run_ltf("15m")
        else:
            os.environ["SCALP_ENTRY_TF"] = args.ltf
            cfg = Config.from_env()
            result = LtfBacktestEngine(cfg).load_and_run_ltf(args.ltf)
        print(LtfBacktestEngine.format_report(result))
        return 0

    if args.wfo_sweep:
        top = _run_wfo_sweep(Config.from_env())
        if top and top.get("oos_passes"):
            env_path = Path(".env")
            if env_path.is_file():
                text = env_path.read_text(encoding="utf-8")
                text = _patch_env(text, "SMC_MIN_SCORE", str(top["SMC_MIN_SCORE"]))
                text = _patch_env(
                    text, "SMC_REQUIRE_CHOCH",
                    "true" if top["SMC_REQUIRE_CHOCH"] else "false",
                )
                text = _patch_env(text, "FOREX_SESSION", top["FOREX_SESSION"])
                env_path.write_text(text, encoding="utf-8")
                print("\n✅ Applied OOS-validated settings to .env")
        return 0

    if args.wfo:
        cfg = Config.from_env()
        store = DataStore(cfg)
        frames = store.load_backtest_frames(days=cfg.BACKTEST_DAYS if cfg.BACKTEST_DAYS > 0 else None)
        df_1h, df_1d = frames["1H"], frames["1D"]
        if df_1h.empty:
            print("No data — run: python download_data.py", file=sys.stderr)
            return 1
        from core.backtester import BacktestEngine
        BacktestEngine.clear_smc_cache()
        wfo = WalkForwardValidator(train_pct=cfg.WFO_TRAIN_PCT)
        result = wfo.validate_smc(cfg, df_1h, df_1d if not df_1d.empty else None)
        print(WalkForwardValidator.format_report(result))
        return 0 if result.passes else 1

    if args.smc_sweep:
        top = _run_smc_sweep(Config.from_env())
        if top:
            env_path = Path(".env")
            if env_path.is_file():
                text = env_path.read_text(encoding="utf-8")
                text = _patch_env(text, "SMC_MIN_SCORE", str(top["SMC_MIN_SCORE"]))
                text = _patch_env(
                    text, "SMC_REQUIRE_CHOCH",
                    "true" if top["SMC_REQUIRE_CHOCH"] else "false",
                )
                text = _patch_env(text, "FOREX_SESSION", top["FOREX_SESSION"])
                env_path.write_text(text, encoding="utf-8")
                print("\n✅ Applied best settings to .env")
        return 0

    if args.sweep:
        _run_sweep(Config.from_env())
        return 0

    engine = BacktestEngine(cfg)
    try:
        result = engine.load_and_run()
    except RuntimeError as exc:
        print(f"Backtest failed: {exc}", file=sys.stderr)
        return 1

    print(BacktestEngine.format_report(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
