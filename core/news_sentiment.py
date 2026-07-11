"""Gold headline sentiment via RSS / News APIs + VADER."""

from __future__ import annotations

import threading
import time
from datetime import datetime, timedelta, timezone
from typing import Any, Callable
from xml.etree import ElementTree

import feedparser
import requests
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from config import Config


class NewsSentimentEngine:
    """Aggregate sentiment from multiple free sources with graceful degradation."""

    SEARCH_QUERIES: tuple[str, ...] = (
        "gold price XAU",
        "gold forecast today",
        "gold market news",
        "Federal Reserve gold",
        "inflation gold",
        "DXY dollar gold",
        "MCX gold India",
        "geopolitical gold safe haven",
    )

    _HIGH_IMPACT_WORDS: tuple[str, ...] = (
        "fed",
        "fomc",
        "cpi",
        "nfp",
        "war",
        "crisis",
        "rate decision",
        "inflation report",
    )

    _RSS_FEEDS: tuple[str, ...] = (
        "https://feeds.finance.yahoo.com/rss/2.0/headline?s=GC=F",
        "https://www.kitco.com/rss/",
        "https://www.investing.com/rss/news_14.rss",
    )

    def __init__(
        self,
        cfg: Config,
        pulse_callback: Callable[[], None] | None = None,
    ) -> None:
        self.cfg = cfg
        self._pulse_callback = pulse_callback
        self.analyzer = SentimentIntensityAnalyzer()
        self.cache: dict[str, Any] = {
            "score": 0.0,
            "headlines": [],
            "timestamp": None,
            "full_result": {},
        }
        self.refresh_interval_minutes = 30
        self._lock = threading.Lock()
        self._stop = threading.Event()

    def _within_hours(self, published: datetime | None, hours: int = 6) -> bool:
        if published is None:
            return True
        return datetime.now(timezone.utc) - published <= timedelta(hours=hours)

    def _fetch_gnews(self, query: str) -> list[tuple[str, datetime | None]]:
        if not self.cfg.GNEWS_API_KEY:
            return []
        url = "https://gnews.io/api/v4/search"
        params = {
            "q": query,
            "token": self.cfg.GNEWS_API_KEY,
            "lang": "en",
            "max": 10,
        }
        try:
            r = requests.get(
                url,
                params=params,
                timeout=self.cfg.HTTP_TIMEOUT_SEC,
            )
            r.raise_for_status()
            data = r.json()
        except Exception:
            return []
        out: list[tuple[str, datetime | None]] = []
        for art in data.get("articles") or []:
            title = (art.get("title") or "").strip()
            pub = art.get("publishedAt")
            ts: datetime | None = None
            if pub:
                try:
                    ts = datetime.fromisoformat(pub.replace("Z", "+00:00"))
                except ValueError:
                    ts = None
            if title and self._within_hours(ts, 6):
                out.append((title, ts))
        return out

    def _fetch_newsapi(self, query: str) -> list[tuple[str, datetime | None]]:
        if not self.cfg.NEWSAPI_KEY:
            return []
        url = "https://newsapi.org/v2/everything"
        params = {
            "q": query,
            "language": "en",
            "sortBy": "publishedAt",
            "pageSize": 15,
            "apiKey": self.cfg.NEWSAPI_KEY,
        }
        try:
            r = requests.get(
                url,
                params=params,
                timeout=self.cfg.HTTP_TIMEOUT_SEC,
            )
            r.raise_for_status()
            data = r.json()
        except Exception:
            return []
        out: list[tuple[str, datetime | None]] = []
        for art in data.get("articles") or []:
            title = (art.get("title") or "").strip()
            pub = art.get("publishedAt")
            ts: datetime | None = None
            if pub:
                try:
                    ts = datetime.fromisoformat(pub.replace("Z", "+00:00"))
                except ValueError:
                    ts = None
            if title and self._within_hours(ts, 6):
                out.append((title, ts))
        return out

    def _fetch_rss_feed(self, feed_url: str) -> list[tuple[str, datetime | None]]:
        try:
            parsed = feedparser.parse(
                feed_url,
                request_headers={"User-Agent": "xauusd-dynamic-bot/1.0"},
            )
        except Exception:
            return []
        rows: list[tuple[str, datetime | None]] = []
        for entry in getattr(parsed, "entries", []) or []:
            title = (entry.get("title") or "").strip()
            ts: datetime | None = None
            struct = entry.get("published_parsed") or entry.get("updated_parsed")
            if struct:
                try:
                    ts = datetime(*struct[:6], tzinfo=timezone.utc)
                except (TypeError, ValueError):
                    ts = None
            if title and self._within_hours(ts, 12):
                rows.append((title, ts))
        return rows

    def fetch_headlines(self) -> list[str]:
        """
        Pull gold-related headlines using API → RSS fallback chain.

        Returns:
            Unique headline strings from roughly the last 6–12 hours.
        """

        collected: list[tuple[str, datetime | None]] = []
        for q in self.SEARCH_QUERIES[:3]:
            collected.extend(self._fetch_gnews(q))
            if len(collected) >= 20:
                break
        if len(collected) < 8:
            for q in self.SEARCH_QUERIES[:3]:
                collected.extend(self._fetch_newsapi(q))
                if len(collected) >= 20:
                    break
        if len(collected) < 5:
            for feed in self._RSS_FEEDS:
                try:
                    collected.extend(self._fetch_rss_feed(feed))
                except Exception:
                    continue

        # Manual Yahoo RSS fallback via requests + ElementTree if feedparser chokes
        if len(collected) < 3:
            try:
                r = requests.get(
                    self._RSS_FEEDS[0],
                    timeout=self.cfg.HTTP_TIMEOUT_SEC,
                    headers={"User-Agent": "xauusd-dynamic-bot/1.0"},
                )
                r.raise_for_status()
                root = ElementTree.fromstring(r.content)
                for item in root.findall(".//item"):
                    title_el = item.find("title")
                    if title_el is not None and title_el.text:
                        collected.append((title_el.text.strip(), None))
            except Exception:
                pass

        seen: set[str] = set()
        uniq: list[str] = []
        for h, _ in sorted(collected, key=lambda x: x[1] or datetime.now(timezone.utc), reverse=True):
            key = h.lower()
            if key not in seen:
                seen.add(key)
                uniq.append(h)
        return uniq[:40]

    def score_sentiment(self, headlines: list[str]) -> dict[str, Any]:
        """
        VADER-based aggregation with recency weights and impact detection.

        Args:
            headlines: Headline strings.

        Returns:
            Score summary dict per specification.
        """

        if not headlines:
            return {
                "score": 0.0,
                "label": "NEUTRAL",
                "confidence": 0.0,
                "headline_count": 0,
                "top_headlines": [],
                "high_impact_event": False,
                "event_keywords": [],
            }

        n = len(headlines)
        weights = [float(i + 1) for i in range(n)]  # oldest lower weight
        wsum = sum(weights)
        compounds: list[float] = []
        event_keywords: list[str] = []
        high_impact = False

        for idx, h in enumerate(headlines):
            lower = h.lower()
            scores = self.analyzer.polarity_scores(h)
            compounds.append(scores["compound"])
            for kw in self._HIGH_IMPACT_WORDS:
                if kw in lower:
                    high_impact = True
                    if kw not in event_keywords:
                        event_keywords.append(kw)

        weighted = sum(c * w for c, w in zip(compounds, weights)) / wsum
        pos = sum(1 for c in compounds if c > 0.05)
        neg = sum(1 for c in compounds if c < -0.05)
        agree = max(pos, neg)
        confidence = min(1.0, agree / max(1, n))

        if weighted > 0.1:
            label = "BULLISH"
        elif weighted < -0.1:
            label = "BEARISH"
        else:
            label = "NEUTRAL"

        ranked = sorted(
            zip(headlines, compounds),
            key=lambda t: abs(t[1]),
            reverse=True,
        )
        top_headlines = [h for h, _ in ranked[:3]]

        return {
            "score": float(weighted),
            "label": label,
            "confidence": float(confidence),
            "headline_count": n,
            "top_headlines": top_headlines,
            "high_impact_event": high_impact,
            "event_keywords": event_keywords,
        }

    def get_cached_or_refresh(self) -> dict[str, Any]:
        """Return cached sentiment if fresh; otherwise refresh."""

        with self._lock:
            ts = self.cache.get("timestamp")
            now = datetime.now(timezone.utc)
            if ts and (now - ts) < timedelta(minutes=self.refresh_interval_minutes):
                return dict(self.cache["full_result"])

            headlines = self.fetch_headlines()
            scored = self.score_sentiment(headlines)
            self.cache = {
                "score": scored["score"],
                "headlines": headlines,
                "timestamp": now,
                "full_result": scored,
            }
            return dict(scored)

    def should_avoid_trading(self) -> tuple[bool, str]:
        """
        Determine whether headline risk warrants standing aside.

        Returns:
            ``(True, reason)`` to pause, else ``(False, "")``.
        """

        data = self.get_cached_or_refresh()
        if data.get("high_impact_event"):
            return True, "High-impact headline keywords detected"
        conf = float(data.get("confidence") or 0.0)
        if conf < 0.3 and data.get("headline_count", 0) >= 5:
            return True, "Low sentiment confidence / conflicting headlines"
        return False, ""

    def background_refresh(self) -> None:
        """Blocking loop for watchdog thread — refreshes cache periodically."""

        while not self._stop.is_set():
            if self._pulse_callback:
                try:
                    self._pulse_callback()
                except Exception:
                    pass
            try:
                self.get_cached_or_refresh()
            except Exception:
                pass
            wait_sec = self.refresh_interval_minutes * 60
            deadline = time.time() + wait_sec
            while not self._stop.is_set() and time.time() < deadline:
                if self._pulse_callback:
                    try:
                        self._pulse_callback()
                    except Exception:
                        pass
                remaining = deadline - time.time()
                self._stop.wait(timeout=min(60.0, max(1.0, remaining)))

    def start_background(self) -> threading.Thread:
        """Spawn daemon thread running :meth:`background_refresh`."""

        t = threading.Thread(target=self.background_refresh, daemon=True, name="news_refresh")
        t.start()
        return t

    def stop_background(self) -> None:
        """Signal background refresh loop to stop."""

        self._stop.set()

    def reset_stop(self) -> None:
        """Clear stop flag so supervised restarts can resume."""

        self._stop.clear()
