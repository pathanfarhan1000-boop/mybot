"""Spot XAU/USD ticks — Pyth Hermes primary (real-time, no Yahoo 429)."""

from __future__ import annotations

import random
import threading
import time
from typing import Any, Callable

import requests

from config import Config
from utils.logger import get_logger

log = get_logger("forex_paper_feed")

# Pyth Network XAU/USD (Metal) — https://docs.pyth.network/price-feeds
_PYTH_XAU_USD_ID = "765d2ba906dbc32ca17cc11f5310a89e9ee1f6420508c63861f2f8ba4ee34bb2"
_PYTH_HERMES = "https://hermes.pyth.network/api/latest_price_feeds"
_STALE_PRICE_MAX_SEC = 4 * 3600


class ForexPaperPriceFeed:
    """
    Live gold price for paper trading.

    Default chain (``FOREX_PRICE_SOURCE=pyth``):
      1. **Pyth Hermes** — real-time XAU/USD, public, ~10 req/10s (no Yahoo 429)
      2. **goldprice.dev** — backup
      3. **mintedmetal.com** — LBMA backup (no hard rate limit)
      4. Cached last price

    Between API polls the feed re-emits the last price so candles/heartbeats stay alive
    without burning API quota.
    """

    _UA = "xauusd-dynamic-bot/1.0 (+paper-trading)"

    def __init__(
        self,
        cfg: Config,
        on_tick_callback: Callable[[float, float, int], None],
    ) -> None:
        self.cfg = cfg
        self.on_tick = on_tick_callback
        self.last_price: float | None = None
        self.connected = False
        self._stop = threading.Event()
        self._heartbeat_cb: Callable[[], None] | None = None
        self._http = requests.Session()
        self._http.headers.update({"User-Agent": self._UA, "Accept": "application/json"})
        self._last_good_price: float | None = None
        self._last_good_ts = 0.0
        self._last_source = ""
        self._stale_log_ts = 0.0
        self._last_api_fetch = 0.0
        self._mode = (cfg.FOREX_PRICE_SOURCE or "pyth").strip().lower()
        self._tick_sec = max(15.0, float(cfg.FOREX_POLL_SECONDS))
        self._api_sec = max(self._tick_sec, float(cfg.FOREX_API_POLL_SECONDS))

    def set_heartbeat(self, cb: Callable[[], None] | None) -> None:
        self._heartbeat_cb = cb

    def _pulse(self) -> None:
        if self._heartbeat_cb:
            try:
                self._heartbeat_cb()
            except Exception:
                pass

    def _wait_with_pulse(self, seconds: float, chunk: float = 15.0) -> None:
        deadline = time.time() + max(0.0, seconds)
        while not self._stop.is_set() and time.time() < deadline:
            self._pulse()
            remaining = deadline - time.time()
            self._stop.wait(timeout=min(chunk, max(0.5, remaining)))

    def _emit_tick(self, price: float, ts: float, volume: int = 0) -> None:
        self.last_price = price
        self.connected = True
        self._last_good_price = price
        self._last_good_ts = ts
        try:
            self.on_tick(price, ts, volume)
        except Exception as exc:
            log.error("on_tick error: %s", exc, exc_info=True)
        self._pulse()

    @staticmethod
    def _parse_pyth(payload: list[Any]) -> float | None:
        if not payload:
            return None
        row = payload[0]
        price = row.get("price") or {}
        raw = price.get("price")
        expo = price.get("expo", -8)
        if raw is None:
            return None
        val = float(raw) * (10 ** int(expo))
        return val if val > 0 else None

    def _fetch_pyth(self) -> float | None:
        try:
            r = self._http.get(
                _PYTH_HERMES,
                params={"ids[]": _PYTH_XAU_USD_ID},
                timeout=self.cfg.HTTP_TIMEOUT_SEC,
            )
            if r.status_code == 429:
                log.info("Pyth Hermes rate limit — using backup source")
                return None
            if not r.ok:
                return None
            px = self._parse_pyth(r.json())
            if px is not None:
                self._last_source = "pyth.network"
                return px
        except Exception as exc:
            log.debug("Pyth Hermes failed: %s", exc)
        return None

    def _fetch_goldprice_dev(self) -> float | None:
        try:
            r = self._http.get(
                "https://api.goldprice.dev/v1/spot/gold",
                timeout=self.cfg.HTTP_TIMEOUT_SEC,
            )
            if not r.ok:
                return None
            px = r.json().get("price")
            if px is not None:
                val = float(px)
                if val > 0:
                    self._last_source = "goldprice.dev"
                    return val
        except Exception as exc:
            log.debug("goldprice.dev failed: %s", exc)
        return None

    def _fetch_minted(self) -> float | None:
        try:
            r = self._http.get(
                "https://mintedmetal.com/api/prices.json",
                timeout=self.cfg.HTTP_TIMEOUT_SEC,
            )
            if not r.ok:
                return None
            gold = (r.json().get("metals") or {}).get("gold") or {}
            px = gold.get("price")
            if px is not None:
                val = float(px)
                if val > 0:
                    self._last_source = "mintedmetal.com"
                    return val
        except Exception as exc:
            log.debug("mintedmetal failed: %s", exc)
        return None

    def _cached_price(self) -> float | None:
        if self._last_good_price is None or self._last_good_ts <= 0:
            return None
        age = time.time() - self._last_good_ts
        if age > _STALE_PRICE_MAX_SEC:
            return None
        self._last_source = "cache"
        return self._last_good_price

    def _fetch_from_api(self) -> float | None:
        if self._mode == "goldprice":
            chain = ["goldprice", "pyth", "minted", "cache"]
        elif self._mode == "yahoo":
            chain = ["goldprice", "pyth", "minted", "cache"]
        else:
            chain = ["pyth", "goldprice", "minted", "cache"]

        for src in chain:
            px: float | None = None
            if src == "pyth":
                px = self._fetch_pyth()
            elif src == "goldprice":
                px = self._fetch_goldprice_dev()
            elif src == "minted":
                px = self._fetch_minted()
            elif src == "cache":
                px = self._cached_price()
            if px is not None and px > 0:
                return px
        log.warning("All gold price APIs failed")
        return None

    def run_until_stopped(self) -> None:
        self._stop.clear()
        log.info(
            "Forex feed started | primary=Pyth Hermes XAU/USD | tick=%.0fs | api=%.0fs",
            self._tick_sec,
            self._api_sec,
        )
        while not self._stop.is_set():
            self._pulse()
            now = time.time()
            if now - self._last_api_fetch >= self._api_sec or self._last_good_price is None:
                px = self._fetch_from_api()
                self._last_api_fetch = now
                if px is not None:
                    log.info("Gold $%.2f via %s", px, self._last_source)
                    self._emit_tick(px, now, 0)
            elif self._last_good_price is not None:
                self._emit_tick(self._last_good_price, now, 0)

            jitter = random.uniform(0.95, 1.05)
            self._wait_with_pulse(self._tick_sec * jitter)

        log.info("Forex paper feed stopped")

    def start(self) -> None:
        pass

    def stop(self) -> None:
        self._stop.set()
