"""Economic calendar via Forex Factory RSS (runtime, no hardcoded events)."""

from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone
from typing import Any

import feedparser
from config import Config


class MarketCalendar:
    """Fetch and filter high-impact macro events relevant to gold."""

    FF_RSS: str = "https://nfs.faireconomy.media/ff_calendar_thisweek.xml"

    _IMPACT_KEYWORDS: tuple[str, ...] = (
        "fed",
        "fomc",
        "cpi",
        "nfp",
        "gdp",
        "interest rate",
        "inflation",
        "unemployment",
        "ppi",
        "retail sales",
        "jobs",
        "payrolls",
    )

    _CURRENCY_MARKERS: tuple[str, ...] = ("USD", "EUR", "EURO", "UNITED STATES", "EURO ZONE")

    def __init__(self, cfg: Config | None = None) -> None:
        self._cfg = cfg or Config.from_env()

    def fetch_events(self) -> list[dict[str, Any]]:
        """
        Parse Forex Factory RSS and return structured upcoming events.

        Returns:
            List of dicts with title, datetime (UTC ISO), impact, currency.
        """

        events: list[dict[str, Any]] = []
        try:
            parsed = feedparser.parse(
                self.FF_RSS,
                request_headers={"User-Agent": "xauusd-dynamic-bot/1.0"},
            )
        except Exception:
            return events

        for entry in getattr(parsed, "entries", []) or []:
            title = (entry.get("title") or "").strip()
            summary = (entry.get("summary") or entry.get("description") or "").strip()
            blob = f"{title} {summary}".upper()
            if not any(k.upper() in blob for k in self._IMPACT_KEYWORDS):
                continue
            if not any(c in blob for c in self._CURRENCY_MARKERS):
                continue

            impact = "HIGH"
            ev_dt: datetime | None = None
            struct = entry.get("published_parsed") or entry.get("updated_parsed")
            if struct:
                try:
                    ev_dt = datetime(*struct[:6], tzinfo=timezone.utc)
                except (TypeError, ValueError):
                    ev_dt = None
            if ev_dt is None:
                # Attempt ISO/date patterns inside title/summary
                m = re.search(
                    r"(\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2})",
                    f"{title} {summary}",
                )
                if m:
                    try:
                        raw = m.group(1).replace("T", " ")
                        ev_dt = datetime.strptime(raw, "%Y-%m-%d %H:%M").replace(
                            tzinfo=timezone.utc
                        )
                    except ValueError:
                        ev_dt = None
            if ev_dt is None:
                continue

            currency = "USD"
            if "EUR" in blob or "EURO" in blob:
                currency = "EUR"

            events.append(
                {
                    "title": title,
                    "datetime": ev_dt,
                    "impact": impact,
                    "currency": currency,
                }
            )

        events.sort(key=lambda e: e["datetime"])
        return events

    def get_next_high_impact_event(self) -> dict[str, Any] | None:
        """
        Next HIGH-impact filtered event within 24 hours from now (UTC).

        Returns:
            Event dict or ``None``.
        """

        now = datetime.now(timezone.utc)
        horizon = now + timedelta(hours=24)
        for ev in self.fetch_events():
            dt = ev["datetime"]
            if now <= dt <= horizon:
                out = dict(ev)
                out["datetime_iso"] = dt.isoformat()
                return out
        return None

    def is_news_blackout(self, window_minutes: int = 30) -> tuple[bool, str]:
        """
        Determine if current time is inside a pre/post event blackout window.

        Args:
            window_minutes: Minutes before/after event to suppress trading.

        Returns:
            ``(True, event_name)`` if blackout active, else ``(False, "")``.
        """

        now = datetime.now(timezone.utc)
        span = timedelta(minutes=window_minutes)
        try:
            events = self.fetch_events()
        except Exception:
            return False, ""
        for ev in events:
            dt = ev["datetime"]
            if dt - span <= now <= dt + span:
                return True, ev["title"]
        return False, ""
