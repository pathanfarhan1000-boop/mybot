#!/usr/bin/env python3
"""Evolution plane: walk-forward optimization, promote/rollback params (Autarch-style)."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

from config import Config
from core.data_store import DataStore
from core.signal_scorecard import SignalScorecard
from core.walk_forward import WalkForwardValidator


def _patch_env(text: str, key: str, value: str) -> str:
    import re

    pattern = rf"^{re.escape(key)}=.*$"
    replacement = f"{key}={value}"
    if re.search(pattern, text, flags=re.MULTILINE):
        return re.sub(pattern, replacement, text, count=1, flags=re.MULTILINE)
    return text.rstrip() + f"\n{replacement}\n"


def run_evolution(
    base: Config,
    apply: bool = False,
    train_pct: float = 0.70,
) -> dict | None:
    """Run OOS walk-forward sweep and optionally promote best params."""
    store = DataStore(base)
    frames = store.load_backtest_frames(days=base.BACKTEST_DAYS if base.BACKTEST_DAYS > 0 else None)
    df_1h, df_1d = frames["1H"], frames["1D"]
    if df_1h.empty:
        print("No 1H data — run: python download_data.py", file=sys.stderr)
        return None

    from core.backtester import BacktestEngine

    BacktestEngine.clear_smc_cache()

    combos: list[tuple[int, bool, str]] = []
    for min_score in (4, 5, 6, 7):
        for choch in (True, False):
            for session in ("silver_bullet", "24h"):
                combos.append((min_score, choch, session))

    wfo = WalkForwardValidator(train_pct=train_pct)
    results = wfo.sweep_with_oos(base, combos, df_1h, df_1d if not df_1d.empty else None)

    print(f"\n=== EVOLUTION PLANE — OOS WFO ({train_pct*100:.0f}% train) ===\n")
    for i, row in enumerate(results[:10], 1):
        print(
            f"{i}. TEST ret={row['test_return']:+.1f}% PF={row['test_pf']:.2f} "
            f"trades={row['test_trades']} DD={row['test_dd']:.1f}% "
            f"(train {row['train_return']:+.1f}%) | "
            f"score>={row['SMC_MIN_SCORE']} choch={row['SMC_REQUIRE_CHOCH']} "
            f"session={row['FOREX_SESSION']} {'✓' if row['oos_passes'] else '✗'}"
        )

    passing = [r for r in results if r["oos_passes"]]
    if not passing:
        print("\n⚠️  No params passed OOS validation — keeping current config")
        return None

    top = passing[0]
    scorecard = SignalScorecard()
    state = scorecard.load_state()
    prev = state.get("last_promoted_params", {})

    rollback = False
    if prev:
        prev_test = prev.get("test_return", 0)
        if top["test_return"] < prev_test * 0.8:
            rollback = True
            print(f"\n⚠️  New params worse than last promotion ({top['test_return']:+.1f}% vs {prev_test:+.1f}%)")
            if prev.get("SMC_MIN_SCORE"):
                top = prev
                print("   Rolling back to previous promoted params")

    state["last_promoted_params"] = {
        **top,
        "promoted_at": datetime.now(timezone.utc).isoformat(),
        "rolled_back": rollback,
    }
    scorecard.save_state(state)

    print("\n=== PROMOTED PARAMS ===")
    print(f"SMC_MIN_SCORE={top['SMC_MIN_SCORE']}")
    print(f"SMC_REQUIRE_CHOCH={'true' if top['SMC_REQUIRE_CHOCH'] else 'false'}")
    print(f"FOREX_SESSION={top['FOREX_SESSION']}")

    if apply:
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
            print("\n✅ Applied promoted params to .env")

    evolution_log = Path("data/evolution_log.jsonl")
    evolution_log.parent.mkdir(parents=True, exist_ok=True)
    with evolution_log.open("a", encoding="utf-8") as fp:
        fp.write(json.dumps({**top, "applied": apply, "rollback": rollback}) + "\n")

    return top


def run_weekly_review() -> str:
    """Write weekly review markdown from trade journal."""
    scorecard = SignalScorecard()
    text = scorecard.write_weekly_review()
    print(text)
    return text


def main() -> int:
    parser = argparse.ArgumentParser(description="Evolution plane — OOS optimize and review")
    parser.add_argument("--evolve", action="store_true", help="Run OOS parameter evolution")
    parser.add_argument("--apply", action="store_true", help="Apply promoted params to .env")
    parser.add_argument("--review", action="store_true", help="Generate weekly review markdown")
    parser.add_argument("--train-pct", type=float, default=0.70, help="Train window fraction")
    args = parser.parse_args()

    if args.review:
        run_weekly_review()
        return 0

    if args.evolve:
        run_evolution(Config.from_env(), apply=args.apply, train_pct=args.train_pct)
        return 0

    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
