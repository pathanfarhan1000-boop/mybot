"""Historical OHLCV bootstrap for XAU/USD via Yahoo Finance chart API."""

from __future__ import annotations

import time
from typing import Any

import pandas as pd
import requests

from config import Config
from utils.logger import get_logger

log = get_logger("forex_history")

_UA = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
)

# Yahoo interval token -> CandleAggregator timeframe key
_BOOTSTRAP_MAP: dict[str, tuple[str, str, int]] = {
    "1H": ("60m", "60d", 60),
    "1D": ("1d", "1y", 365),
    "15m": ("15m", "5d", 5),
    "5m": ("5m", "5d", 5),
    "1m": ("1m", "5d", 5),
}


class ForexHistoryLoader:
    """Fetch and normalize Yahoo chart candles for strategy warm-up."""

    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self._session = requests.Session()
        self._session.headers.update({"User-Agent": _UA, "Accept": "application/json"})

    def _range_for(self, timeframe: str) -> str:
        if timeframe == "1H":
            days = max(5, self.cfg.FOREX_HISTORY_DAYS_1H)
            return f"{days}d" if days <= 730 else "2y"
        if timeframe == "1D":
            days = max(30, self.cfg.FOREX_HISTORY_DAYS_1D)
            return f"{days}d" if days <= 730 else "5y"
        spec = _BOOTSTRAP_MAP.get(timeframe)
        if spec:
            return spec[1]
        return "60d"

    def _fetch_stooq(self, timeframe: str) -> pd.DataFrame:
        """Stooq CSV fallback when Yahoo throttles."""

        interval_map = {"1H": "1h", "4H": "1h", "1D": "d", "15m": "15", "5m": "5", "1m": "1"}
        interval = interval_map.get(timeframe, "d")
        url = f"https://stooq.com/q/d/l/?s=xauusd&i={interval}"
        try:
            resp = self._session.get(url, timeout=self.cfg.HTTP_TIMEOUT_SEC)
            resp.raise_for_status()
            lines = [ln.strip() for ln in resp.text.strip().splitlines() if ln.strip()]
            if len(lines) < 2:
                return pd.DataFrame(columns=["date", "open", "high", "low", "close", "volume"])
            rows: list[dict[str, Any]] = []
            for line in lines[1:]:
                parts = line.split(",")
                if len(parts) < 6:
                    continue
                dt = pd.Timestamp(parts[0], tz="UTC")
                rows.append(
                    {
                        "date": dt,
                        "open": float(parts[1]),
                        "high": float(parts[2]),
                        "low": float(parts[3]),
                        "close": float(parts[4]),
                        "volume": int(float(parts[5] or 0)),
                    }
                )
            if not rows:
                return pd.DataFrame(columns=["date", "open", "high", "low", "close", "volume"])
            df = pd.DataFrame(rows).sort_values("date").reset_index(drop=True)
            log.info("Bootstrapped %s x %s bars from Stooq fallback", len(df), timeframe)
            return df
        except Exception as exc:
            log.debug("Stooq history failed (%s): %s", timeframe, exc)
            return pd.DataFrame(columns=["date", "open", "high", "low", "close", "volume"])

    def fetch_ohlcv_range(
        self,
        timeframe: str,
        period1: int,
        period2: int,
    ) -> pd.DataFrame:
        """Fetch OHLCV for explicit unix period (Yahoo chart API)."""

        interval_map = {"1m": "1m", "5m": "5m", "15m": "15m", "1H": "60m", "1D": "1d"}
        interval = interval_map.get(timeframe)
        if not interval:
            raise ValueError(f"Unsupported timeframe {timeframe}")

        sym = self.cfg.FOREX_YAHOO_SYMBOL.strip() or "GC=F"
        fallback = self.cfg.FOREX_YAHOO_FALLBACK.strip() or "GC=F"
        for candidate in (sym, fallback):
            if not candidate:
                continue
            for host in ("query2.finance.yahoo.com", "query1.finance.yahoo.com"):
                url = (
                    f"https://{host}/v8/finance/chart/{candidate}"
                    f"?period1={period1}&period2={period2}&interval={interval}"
                )
                try:
                    resp = self._session.get(url, timeout=self.cfg.HTTP_TIMEOUT_SEC)
                    if resp.status_code == 429 or not resp.ok:
                        continue
                    df = self._parse_chart(resp.json())
                    if not df.empty:
                        return df
                except Exception as exc:
                    log.debug("Range fetch failed (%s): %s", url, exc)
        return pd.DataFrame(columns=["date", "open", "high", "low", "close", "volume"])

    def fetch_ohlcv_extended(self, timeframe: str, days: int = 60) -> pd.DataFrame:
        """
        Download LTF history in Yahoo-sized chunks (15m/5m max ~60 days per call).
        """

        if timeframe not in {"15m", "5m", "1m"}:
            return self.fetch_ohlcv(timeframe)

        chunk_days = 59
        now = int(time.time())
        start = now - int(days * 86400)
        frames: list[pd.DataFrame] = []
        cursor = start
        while cursor < now:
            end = min(cursor + chunk_days * 86400, now)
            df = self.fetch_ohlcv_range(timeframe, cursor, end)
            if not df.empty:
                frames.append(df)
            cursor = end + 1
            time.sleep(2.0)

        if not frames:
            return self.fetch_ohlcv(timeframe)

        out = pd.concat(frames, ignore_index=True)
        out["date"] = pd.to_datetime(out["date"], utc=True)
        out = out.drop_duplicates(subset=["date"]).sort_values("date").reset_index(drop=True)
        log.info("Extended %s download: %s bars (%sd)", timeframe, len(out), days)
        return out

    def fetch_ohlcv(self, timeframe: str) -> pd.DataFrame:
        """
        Download completed OHLCV bars for a timeframe.

        Args:
            timeframe: ``1m``, ``5m``, ``15m``, ``1H``, ``4H``, or ``1D``.

        Returns:
            DataFrame with ``date,open,high,low,close,volume`` (UTC).
        """

        spec = _BOOTSTRAP_MAP.get(timeframe)
        if not spec:
            raise ValueError(f"Unsupported bootstrap timeframe {timeframe}")
        interval = spec[0]
        range_token = self._range_for(timeframe)
        sym = self.cfg.FOREX_YAHOO_SYMBOL.strip() or "GC=F"
        seen: set[str] = set()
        for candidate in (sym, self.cfg.FOREX_YAHOO_FALLBACK.strip() or "GC=F"):
            if not candidate or candidate in seen:
                continue
            seen.add(candidate)
            for host in ("query2.finance.yahoo.com", "query1.finance.yahoo.com"):
                url = f"https://{host}/v8/finance/chart/{candidate}?interval={interval}&range={range_token}"
                try:
                    resp = self._session.get(url, timeout=self.cfg.HTTP_TIMEOUT_SEC)
                    if resp.status_code == 429:
                        log.warning("Yahoo 429 while bootstrapping %s history (%s)", timeframe, candidate)
                        continue
                    if not resp.ok:
                        continue
                    df = self._parse_chart(resp.json())
                    if not df.empty:
                        if candidate != sym:
                            log.info(
                                "Using fallback symbol %s for %s history (primary %s empty)",
                                candidate,
                                timeframe,
                                sym,
                            )
                        log.info(
                            "Bootstrapped %s x %s bars for %s (%s)",
                            len(df),
                            timeframe,
                            candidate,
                            range_token,
                        )
                        return df
                except Exception as exc:
                    log.debug("History fetch failed (%s %s %s): %s", host, timeframe, candidate, exc)
        return self._fetch_stooq(timeframe)

    def _parse_chart(self, payload: dict[str, Any]) -> pd.DataFrame:
        chart = (payload.get("chart") or {}).get("result") or []
        if not chart:
            return pd.DataFrame(columns=["date", "open", "high", "low", "close", "volume"])
        block = chart[0]
        stamps = block.get("timestamp") or []
        quotes = (block.get("indicators") or {}).get("quote") or []
        if not stamps or not quotes:
            return pd.DataFrame(columns=["date", "open", "high", "low", "close", "volume"])
        q = quotes[0]
        rows: list[dict[str, Any]] = []
        for i, ts in enumerate(stamps):
            o, h, l, c = q["open"][i], q["high"][i], q["low"][i], q["close"][i]
            if o is None or h is None or l is None or c is None:
                continue
            vol = q.get("volume", [0] * len(stamps))[i]
            rows.append(
                {
                    "date": pd.Timestamp(ts, unit="s", tz="UTC"),
                    "open": float(o),
                    "high": float(h),
                    "low": float(l),
                    "close": float(c),
                    "volume": int(vol or 0),
                }
            )
        if not rows:
            return pd.DataFrame(columns=["date", "open", "high", "low", "close", "volume"])
        df = pd.DataFrame(rows).sort_values("date").reset_index(drop=True)
        return df

    def bootstrap_timeframes(self, timeframes: tuple[str, ...] = ("1H", "1D")) -> dict[str, pd.DataFrame]:
        """Fetch multiple timeframes for startup seeding (paced to avoid 429)."""

        out: dict[str, pd.DataFrame] = {}
        for i, tf in enumerate(timeframes):
            if i:
                time.sleep(1.5)
            out[tf] = self.fetch_ohlcv(tf)
        return out
