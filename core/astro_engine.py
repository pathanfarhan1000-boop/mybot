"""Runtime lunar and planetary calculations via PyEphem (no hardcoded dates)."""

from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone
from typing import Any

import ephem


_SIGN_NAMES: tuple[str, ...] = (
    "ARIES",
    "TAURUS",
    "GEMINI",
    "CANCER",
    "LEO",
    "VIRGO",
    "LIBRA",
    "SCORPIO",
    "SAGITTARIUS",
    "CAPRICORN",
    "AQUARIUS",
    "PISCES",
)


class AstroEngine:
    """Ephemeris-based moon phases and planetary bias for discretionary overlays."""

    def __init__(self) -> None:
        self._observer = ephem.Observer()
        self._observer.pressure = 0
        self._observer.horizon = "0"
        self._observer.lat, self._observer.lon = "0", "0"

    def _utc_now(self) -> datetime:
        return datetime.now(timezone.utc)

    def _ephem_date_to_utc(self, d: ephem.Date) -> datetime:
        y, m, day, h, mi, s = d.tuple()
        return datetime(int(y), int(m), int(day), int(h), int(mi), int(s), tzinfo=timezone.utc)

    def _illumination_fraction(self, when: datetime | None = None) -> float:
        when = when or self._utc_now()
        self._observer.date = ephem.Date(when)
        moon = ephem.Moon(self._observer)
        # PyEphem: moon.phase is percent illuminated (0-100)
        return float(moon.phase) / 100.0

    def _phase_name(self, illum: float, waxing: bool) -> str:
        """Map illumination + elongation-derived waxing flag to an 8-phase label."""

        if illum < 0.05:
            return "NEW_MOON"
        if waxing:
            if illum < 0.45:
                return "WAXING_CRESCENT"
            if illum < 0.55:
                return "FIRST_QUARTER"
            if illum < 0.93:
                return "WAXING_GIBBOUS"
            return "FULL_MOON"
        if illum > 0.93:
            return "FULL_MOON"
        if illum > 0.55:
            return "WANING_GIBBOUS"
        if illum > 0.45:
            return "LAST_QUARTER"
        return "WANING_CRESCENT"

    def _moon_window(self, days_full: float, days_new: float) -> bool:
        return min(days_full, days_new) <= 3.0

    def get_moon_phase_today(self) -> dict[str, Any]:
        """
        Runtime moon statistics for the current UTC instant.

        Returns:
            Dict with phase name, illumination, distances to full/new, bias hints.
        """

        now = self._utc_now()
        self._observer.date = ephem.Date(now)
        moon = ephem.Moon(self._observer)
        sun = ephem.Sun()
        sun.compute(self._observer)
        moon.compute(self._observer)
        elong_deg = float(ephem.separation(moon, sun)) * 180.0 / math.pi
        waxing = elong_deg < 180.0
        illum = float(moon.phase) / 100.0
        phase_name = self._phase_name(illum, waxing)

        next_full = ephem.next_full_moon(self._observer.date)
        next_new = ephem.next_new_moon(self._observer.date)
        prev_full = ephem.previous_full_moon(self._observer.date)
        prev_new = ephem.previous_new_moon(self._observer.date)

        dt_nf = self._ephem_date_to_utc(next_full)
        dt_nn = self._ephem_date_to_utc(next_new)
        dt_pf = self._ephem_date_to_utc(prev_full)
        dt_pn = self._ephem_date_to_utc(prev_new)

        days_to_next_full = max(0.0, (dt_nf - now).total_seconds() / 86400.0)
        days_to_next_new = max(0.0, (dt_nn - now).total_seconds() / 86400.0)
        days_since_last_full = max(0.0, (now - dt_pf).total_seconds() / 86400.0)

        moon_win = self._moon_window(days_to_next_full, days_to_next_new) or self._moon_window(
            days_since_last_full,
            max(0.0, (now - dt_pn).total_seconds() / 86400.0),
        )

        if moon_win and phase_name in {"FULL_MOON", "NEW_MOON", "WANING_GIBBOUS", "WAXING_GIBBOUS"}:
            bias = "LONG_BIAS" if illum >= 0.5 else "SHORT_BIAS"
        else:
            bias = "NEUTRAL"

        return {
            "phase_name": phase_name,
            "illumination": illum,
            "days_to_next_full": int(math.ceil(days_to_next_full)),
            "days_to_next_new": int(math.ceil(days_to_next_new)),
            "days_since_last_full": int(math.floor(days_since_last_full)),
            "is_moon_window": moon_win,
            "trading_bias": bias,
            "utc_iso": now.isoformat(),
        }

    def get_next_moon_events(self, days_ahead: int = 30) -> list[dict[str, Any]]:
        """
        Enumerate full and new moon events over the next ``days_ahead`` days.

        Args:
            days_ahead: Horizon in days from now.

        Returns:
            Sorted list of events with type and UTC ISO timestamp.
        """

        now = self._utc_now()
        end = now + timedelta(days=days_ahead)
        self._observer.date = ephem.Date(now)
        events: list[dict[str, Any]] = []

        cursor = self._observer.date
        guard = 0
        while guard < 128:
            guard += 1
            nf = ephem.next_full_moon(cursor)
            nn = ephem.next_new_moon(cursor)
            dt_nf = self._ephem_date_to_utc(nf)
            dt_nn = self._ephem_date_to_utc(nn)
            pick_full = dt_nf <= dt_nn
            if pick_full:
                if dt_nf > end:
                    break
                events.append({"type": "FULL_MOON", "utc_iso": dt_nf.isoformat()})
                cursor = nf + ephem.hour * 6
            else:
                if dt_nn > end:
                    break
                events.append({"type": "NEW_MOON", "utc_iso": dt_nn.isoformat()})
                cursor = nn + ephem.hour * 6

        events.sort(key=lambda e: e["utc_iso"])
        return events

    def _ecliptic_lon_deg(self, body: ephem.Body, when: datetime) -> float:
        self._observer.date = ephem.Date(when)
        body.compute(self._observer)
        eq = ephem.Equatorial(body.ra, body.dec, epoch=self._observer.date)
        ecl = ephem.Ecliptic(eq)
        return math.degrees(float(ecl.lon)) % 360.0

    def _tropical_sign(self, lon_deg: float) -> str:
        idx = int(lon_deg // 30) % 12
        return _SIGN_NAMES[idx]

    def _is_retrograde(self, body_factory: type, when: datetime, step_hours: float = 6.0) -> bool:
        lon0 = self._ecliptic_lon_deg(body_factory(), when)
        when2 = when + timedelta(hours=step_hours)
        lon1 = self._ecliptic_lon_deg(body_factory(), when2)
        d = (lon1 - lon0 + 540.0) % 360.0 - 180.0
        return d < 0

    def get_planetary_data(self) -> dict[str, Any]:
        """
        Tropical-sign snapshot for Venus, Mars, Jupiter, Saturn with retrograde flags.

        Returns:
            Nested dict suitable for logging / signal overlays.
        """

        now = self._utc_now()
        planets = {
            "Venus": ephem.Venus,
            "Mars": ephem.Mars,
            "Jupiter": ephem.Jupiter,
            "Saturn": ephem.Saturn,
        }
        out: dict[str, Any] = {}
        for name, factory in planets.items():
            lon = self._ecliptic_lon_deg(factory(), now)
            out[name.lower()] = {
                "longitude_deg": lon,
                "sign": self._tropical_sign(lon),
                "retrograde": self._is_retrograde(factory, now),
            }
        return {"utc_iso": now.isoformat(), "bodies": out}

    def get_trading_bias(self) -> str:
        """
        Combined qualitative bias from moon window and planetary heuristics.

        Returns:
            One of STRONG_LONG, LONG_BIAS, NEUTRAL, SHORT_BIAS, STRONG_SHORT.
        """

        moon = self.get_moon_phase_today()
        planets = self.get_planetary_data()
        score = 0
        if moon["is_moon_window"]:
            score += 1 if moon["illumination"] >= 0.5 else -1

        v = planets["bodies"]["venus"]["sign"]
        if v in {"TAURUS", "LIBRA"}:
            score += 1
        j = planets["bodies"]["jupiter"]
        if not j["retrograde"]:
            score += 1
        if planets["bodies"]["saturn"]["retrograde"]:
            score -= 1

        if score >= 3:
            return "STRONG_LONG"
        if score >= 1:
            return "LONG_BIAS"
        if score <= -3:
            return "STRONG_SHORT"
        if score <= -1:
            return "SHORT_BIAS"
        return "NEUTRAL"
