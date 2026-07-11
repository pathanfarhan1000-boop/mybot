"""Sanity checks for runtime ephemeris calculations."""

from __future__ import annotations

import unittest

from core.astro_engine import AstroEngine


class AstroEngineTests(unittest.TestCase):
    """Validate moon phase + planetary helpers."""

    def setUp(self) -> None:
        self.engine = AstroEngine()

    def test_moon_phase_keys(self) -> None:
        moon = self.engine.get_moon_phase_today()
        required = {
            "phase_name",
            "illumination",
            "days_to_next_full",
            "days_to_next_new",
            "days_since_last_full",
            "is_moon_window",
            "trading_bias",
            "utc_iso",
        }
        self.assertTrue(required.issubset(moon.keys()))
        self.assertGreaterEqual(moon["illumination"], 0.0)
        self.assertLessEqual(moon["illumination"], 1.0)

    def test_next_moon_events_sorted(self) -> None:
        ev = self.engine.get_next_moon_events(45)
        self.assertGreater(len(ev), 1)
        times = [e["utc_iso"] for e in ev]
        self.assertEqual(times, sorted(times))

    def test_planetary_structure(self) -> None:
        pdata = self.engine.get_planetary_data()
        self.assertIn("bodies", pdata)
        for key in ("venus", "mars", "jupiter", "saturn"):
            self.assertIn(key, pdata["bodies"])
            body = pdata["bodies"][key]
            self.assertIn("sign", body)
            self.assertIn("retrograde", body)

    def test_trading_bias_enum(self) -> None:
        bias = self.engine.get_trading_bias()
        self.assertIn(
            bias,
            {"STRONG_LONG", "LONG_BIAS", "NEUTRAL", "SHORT_BIAS", "STRONG_SHORT"},
        )


if __name__ == "__main__":
    unittest.main()
