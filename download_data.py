#!/usr/bin/env python3
"""Download XAU/USD OHLCV to data/ohlcv/ for fast offline backtests."""

from __future__ import annotations

import argparse
import sys

from config import Config
from core.data_store import DataStore


def main() -> int:
    parser = argparse.ArgumentParser(description="Download and cache gold OHLCV locally")
    parser.add_argument(
        "--timeframes",
        default="1D,1H,15m,5m",
        help="Comma-separated: 1D,1H,15m,5m,1m",
    )
    parser.add_argument("--force", action="store_true", help="Re-download even if cached")
    parser.add_argument("--info", action="store_true", help="Show cached bar counts only")
    parser.add_argument("--ltf", action="store_true", help="Download 15m and 5m only")
    args = parser.parse_args()

    cfg = Config.from_env()
    store = DataStore(cfg)

    if args.info:
        for tf in args.timeframes.split(","):
            tf = tf.strip()
            df = store.load(tf)
            if df.empty:
                print(f"{tf}: no data")
            else:
                print(
                    f"{tf}: {len(df)} bars | "
                    f"{df['date'].iloc[0]} → {df['date'].iloc[-1]}"
                )
        return 0

    tfs = ("15m", "5m") if args.ltf else tuple(t.strip() for t in args.timeframes.split(",") if t.strip())
    print(f"Downloading {cfg.FOREX_YAHOO_SYMBOL} → data/ohlcv/ ...")
    counts = store.download(tfs, force=args.force)
    print("\n=== DOWNLOAD COMPLETE ===")
    for tf, n in counts.items():
        print(f"  {tf}: {n} bars")
    print("\nRun LTF backtest: python backtest.py --ltf both")
    print("Run LTF sweep:    python backtest.py --ltf-sweep")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
