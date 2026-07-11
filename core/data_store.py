"""Local OHLCV cache: download once, backtest fast from parquet/json."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import pandas as pd

from config import Config
from core.forex_history import ForexHistoryLoader
from utils.logger import get_logger

log = get_logger("data_store")

DATA_DIR = Path("data")
OHLCV_DIR = DATA_DIR / "ohlcv"
CACHE_DIR = DATA_DIR / "cache"


def _symbol_slug(cfg: Config) -> str:
    sym = (cfg.FOREX_YAHOO_SYMBOL or "GC=F").replace("=", "").replace("^", "")
    return sym.lower()


class DataStore:
    """Download, persist, and slice historical bars for backtesting."""

    DEFAULT_TFS: tuple[str, ...] = ("1D", "1H", "15m", "5m")

    def __init__(self, cfg: Config, root: Path | None = None) -> None:
        self.cfg = cfg
        self.loader = ForexHistoryLoader(cfg)
        self.root = root or DATA_DIR
        self.ohlcv_dir = self.root / "ohlcv"
        self.cache_dir = self.root / "cache"
        self.ohlcv_dir.mkdir(parents=True, exist_ok=True)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _path(self, timeframe: str, ext: str = "parquet") -> Path:
        return self.ohlcv_dir / f"{_symbol_slug(self.cfg)}_{timeframe.lower()}.{ext}"

    def _legacy_json_path(self, timeframe: str) -> Path:
        legacy = {"1H": "gc_1h.json", "1D": "gc_1d.json"}
        name = legacy.get(timeframe)
        return self.root / name if name else self._path(timeframe, "json")

    def save_df(self, timeframe: str, df: pd.DataFrame) -> Path:
        if df.empty:
            raise ValueError(f"Cannot save empty {timeframe} frame")
        pq = self._path(timeframe, "parquet")
        df = df.copy().sort_values("date").reset_index(drop=True)
        df.to_parquet(pq, index=False)
        if timeframe in {"1H", "1D"}:
            legacy = self._legacy_json_path(timeframe)
            self._write_yahoo_json(legacy, df)
        log.info("Saved %s bars → %s", len(df), pq.name)
        return pq

    def _write_yahoo_json(self, path: Path, df: pd.DataFrame) -> None:
        stamps: list[int] = []
        o, h, l, c, v = [], [], [], [], []
        for _, row in df.iterrows():
            ts = pd.Timestamp(row["date"])
            if ts.tzinfo is None:
                ts = ts.tz_localize("UTC")
            stamps.append(int(ts.timestamp()))
            o.append(float(row["open"]))
            h.append(float(row["high"]))
            l.append(float(row["low"]))
            c.append(float(row["close"]))
            v.append(int(row.get("volume", 0) or 0))
        payload = {
            "chart": {
                "result": [
                    {
                        "timestamp": stamps,
                        "indicators": {"quote": [{"open": o, "high": h, "low": l, "close": c, "volume": v}]},
                    }
                ]
            }
        }
        path.write_text(json.dumps(payload), encoding="utf-8")

    def load(self, timeframe: str) -> pd.DataFrame:
        pq = self._path(timeframe, "parquet")
        if pq.is_file():
            df = pd.read_parquet(pq)
            df["date"] = pd.to_datetime(df["date"], utc=True)
            return df.sort_values("date").reset_index(drop=True)

        legacy = self._legacy_json_path(timeframe)
        if legacy.is_file():
            with open(legacy, encoding="utf-8") as fp:
                df = self.loader._parse_chart(json.load(fp))
            if not df.empty:
                self.save_df(timeframe, df)
            return df

        js = self._path(timeframe, "json")
        if js.is_file():
            with open(js, encoding="utf-8") as fp:
                return self.loader._parse_chart(json.load(fp))

        return pd.DataFrame(columns=["date", "open", "high", "low", "close", "volume"])

    @staticmethod
    def _expand_from_1h(df_1h: pd.DataFrame, minutes: int) -> pd.DataFrame:
        """Build synthetic 15m/5m bars from 1H when LTF parquet is unavailable."""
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

    def load_bootstrap_frames(self, timeframes: tuple[str, ...]) -> dict[str, pd.DataFrame]:
        """Load startup seed data: local cache first, expand LTF from 1H if needed."""
        h1 = self.load("1H")
        d1 = self.load("1D")
        if self.cfg.FOREX_HISTORY_DAYS_1H > 0 and not h1.empty:
            h1 = self.slice_days(h1, self.cfg.FOREX_HISTORY_DAYS_1H)
        out: dict[str, pd.DataFrame] = {}
        for tf in timeframes:
            if tf == "1H":
                out[tf] = h1
            elif tf == "1D":
                out[tf] = d1
            elif tf == "15m":
                m15 = self.load("15m")
                out[tf] = m15 if not m15.empty else self._expand_from_1h(h1, 15)
            elif tf == "5m":
                m5 = self.load("5m")
                out[tf] = m5 if not m5.empty else self._expand_from_1h(h1, 5)
            else:
                out[tf] = self.load(tf)
        return out

    def download(self, timeframes: tuple[str, ...] | None = None, force: bool = False) -> dict[str, int]:
        """Fetch from Yahoo/Stooq and save locally."""

        tfs = timeframes or self.DEFAULT_TFS
        counts: dict[str, int] = {}
        for i, tf in enumerate(tfs):
            if i:
                time.sleep(1.5)
            pq = self._path(tf, "parquet")
            if pq.is_file() and not force:
                counts[tf] = len(self.load(tf))
                log.info("Skip download %s (%s bars cached)", tf, counts[tf])
                continue
            if tf in {"15m", "5m", "1m"}:
                days = max(30, self.cfg.BACKTEST_DAYS)
                df = self.loader.fetch_ohlcv_extended(tf, days=min(days, 730))
            else:
                df = self.loader.fetch_ohlcv(tf)
            if df.empty:
                if pq.is_file() and not force:
                    counts[tf] = len(self.load(tf))
                    log.warning("Download failed for %s — using cache (%s bars)", tf, counts[tf])
                    continue
                log.warning("No data for %s", tf)
                counts[tf] = 0
                continue
            self.save_df(tf, df)
            counts[tf] = len(df)
        return counts

    def slice_days(self, df: pd.DataFrame, days: int) -> pd.DataFrame:
        """Keep only the last N calendar days (for faster backtests)."""

        if df.empty or days <= 0:
            return df
        work = df.copy()
        work["date"] = pd.to_datetime(work["date"], utc=True)
        end = work["date"].max()
        start = end - pd.Timedelta(days=days)
        out = work[work["date"] >= start].reset_index(drop=True)
        return out

    def load_backtest_frames(self, days: int | None = None) -> dict[str, pd.DataFrame]:
        """Load 1H + 1D for backtest, optionally trimmed to last N days."""

        d1 = self.load("1D")
        h1 = self.load("1H")
        if days and days > 0:
            h1 = self.slice_days(h1, days)
            if not h1.empty:
                end = pd.Timestamp(h1["date"].iloc[-1])
                d1 = d1[pd.to_datetime(d1["date"], utc=True) <= end].reset_index(drop=True)
        return {"1H": h1, "1D": d1}

    def load_ltf_frames(self, days: int | None = None) -> dict[str, pd.DataFrame]:
        """Load 1D, 1H, 15m, 5m for LTF scalp backtest."""

        frames = {
            "1D": self.load("1D"),
            "1H": self.load("1H"),
            "15m": self.load("15m"),
            "5m": self.load("5m"),
        }
        trim = days if days and days > 0 else self.cfg.BACKTEST_DAYS
        if trim > 0:
            for tf in ("15m", "5m", "1H"):
                if not frames[tf].empty:
                    frames[tf] = self.slice_days(frames[tf], trim)
            if not frames["1H"].empty:
                end = pd.Timestamp(frames["1H"]["date"].iloc[-1])
                frames["1D"] = frames["1D"][
                    pd.to_datetime(frames["1D"]["date"], utc=True) <= end
                ].reset_index(drop=True)
        return frames

    def smc_cache_path(self, cache_key: str) -> Path:
        safe = cache_key.replace("/", "_")
        return self.cache_dir / f"smc_{safe}.parquet"

    def save_smc_cache(self, cache_key: str, rows: list[dict[str, Any]]) -> None:
        path = self.smc_cache_path(cache_key)
        pd.DataFrame(rows).to_parquet(path, index=False)
        log.info("SMC disk cache saved (%s rows) → %s", len(rows), path.name)

    def load_smc_cache(self, cache_key: str) -> list[dict[str, Any]] | None:
        path = self.smc_cache_path(cache_key)
        if not path.is_file():
            return None
        df = pd.read_parquet(path)
        return df.to_dict("records")
