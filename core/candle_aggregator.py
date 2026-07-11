"""Multi-timeframe OHLCV aggregation from live ticks."""

from __future__ import annotations

from collections import deque
from threading import Lock
from typing import Any

import pandas as pd


class CandleAggregator:
    """Thread-safe tick buffer rolling into 1m / 15m / 1H / 1D candles (UTC buckets)."""

    TIMEFRAMES: dict[str, int] = {
        "1m": 60,
        "5m": 300,
        "15m": 900,
        "1H": 3600,
        "4H": 14400,
        "1D": 86400,
    }

    def __init__(self) -> None:
        self.ticks: deque[dict[str, Any]] = deque(maxlen=10000)
        self.candles: dict[str, deque[dict[str, Any]]] = {
            tf: deque(maxlen=500) for tf in self.TIMEFRAMES
        }
        self.current_candle: dict[str, dict[str, Any] | None] = {
            tf: None for tf in self.TIMEFRAMES
        }
        self._lock = Lock()

    def _bucket_start(self, ts: float, seconds: int) -> float:
        return ts - (ts % seconds)

    def _finalize_current(self, tf: str) -> None:
        cur = self.current_candle[tf]
        if cur is None:
            return
        row = {
            "date": pd.Timestamp(cur["bucket"], unit="s", tz="UTC"),
            "open": cur["open"],
            "high": cur["high"],
            "low": cur["low"],
            "close": cur["close"],
            "volume": cur["volume"],
        }
        self.candles[tf].append(row)
        self.current_candle[tf] = None

    def add_tick(self, price: float, timestamp: float, volume: int = 0) -> None:
        """
        Ingest a tick and update every timeframe candle.

        Args:
            price: Last traded price.
            timestamp: Unix epoch seconds (float allowed).
            volume: Optional traded quantity increment.
        """

        ts = float(timestamp)
        vol = int(volume) if volume else 0
        with self._lock:
            self.ticks.append({"price": price, "ts": ts, "volume": vol})
            for tf, sec in self.TIMEFRAMES.items():
                bucket = self._bucket_start(ts, sec)
                cur = self.current_candle[tf]
                if cur is None:
                    self.current_candle[tf] = {
                        "bucket": bucket,
                        "open": price,
                        "high": price,
                        "low": price,
                        "close": price,
                        "volume": vol,
                    }
                    continue
                if bucket > cur["bucket"]:
                    self._finalize_current(tf)
                    self.current_candle[tf] = {
                        "bucket": bucket,
                        "open": price,
                        "high": price,
                        "low": price,
                        "close": price,
                        "volume": vol,
                    }
                else:
                    cur["high"] = max(cur["high"], price)
                    cur["low"] = min(cur["low"], price)
                    cur["close"] = price
                    cur["volume"] += vol

    def get_candles_df(self, timeframe: str) -> pd.DataFrame:
        """
        Completed candles plus the current in-progress bar (if any).

        Args:
            timeframe: One of ``1m``, ``15m``, ``1H``, ``1D``.

        Returns:
            DataFrame columns ``date,open,high,low,close,volume``.
        """

        if timeframe not in self.TIMEFRAMES:
            raise ValueError(f"Unknown timeframe {timeframe}")
        with self._lock:
            rows = list(self.candles[timeframe])
            cur = self.current_candle[timeframe]
            if cur is not None:
                rows.append(
                    {
                        "date": pd.Timestamp(cur["bucket"], unit="s", tz="UTC"),
                        "open": cur["open"],
                        "high": cur["high"],
                        "low": cur["low"],
                        "close": cur["close"],
                        "volume": cur["volume"],
                    }
                )
        if not rows:
            return pd.DataFrame(columns=["date", "open", "high", "low", "close", "volume"])
        df = pd.DataFrame(rows)
        df = df.sort_values("date").reset_index(drop=True)
        return df

    def get_latest_price(self) -> float | None:
        """Most recent tick price, if any."""

        with self._lock:
            if not self.ticks:
                return None
            return float(self.ticks[-1]["price"])

    def seed_candles(self, timeframe: str, df: pd.DataFrame) -> int:
        """
        Pre-load historical OHLCV bars (typically from Yahoo bootstrap).

        Args:
            timeframe: One of ``1m``, ``15m``, ``1H``, ``1D``.
            df: Columns ``date,open,high,low,close,volume``.

        Returns:
            Number of bars seeded.
        """

        if timeframe not in self.TIMEFRAMES:
            raise ValueError(f"Unknown timeframe {timeframe}")
        if df is None or df.empty:
            return 0

        required = {"date", "open", "high", "low", "close", "volume"}
        if not required.issubset(set(df.columns)):
            raise ValueError(f"DataFrame missing columns; need {required}")

        rows: list[dict[str, Any]] = []
        for _, row in df.iterrows():
            ts = pd.Timestamp(row["date"])
            if ts.tzinfo is None:
                ts = ts.tz_localize("UTC")
            else:
                ts = ts.tz_convert("UTC")
            rows.append(
                {
                    "date": ts,
                    "open": float(row["open"]),
                    "high": float(row["high"]),
                    "low": float(row["low"]),
                    "close": float(row["close"]),
                    "volume": int(row.get("volume", 0) or 0),
                }
            )

        with self._lock:
            self.candles[timeframe].clear()
            self.current_candle[timeframe] = None
            for row in rows:
                self.candles[timeframe].append(row)
            if rows:
                last = rows[-1]
                px = float(last["close"])
                bucket = self._bucket_start(last["date"].timestamp(), self.TIMEFRAMES[timeframe])
                self.ticks.append({"price": px, "ts": last["date"].timestamp(), "volume": 0})

        return len(rows)
