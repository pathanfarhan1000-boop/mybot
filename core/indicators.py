"""Technical indicators: EMA, RSI, ATR, VWAP (pandas/numpy)."""

from __future__ import annotations

import numpy as np
import pandas as pd


class IndicatorEngine:
    """Compute standard indicators on OHLCV frames."""

    def ema(self, series: pd.Series, period: int) -> pd.Series:
        """
        Exponential moving average.

        Args:
            series: Price series (typically close).
            period: Lookback window.

        Returns:
            EMA series aligned to input index.
        """

        return series.ewm(span=period, adjust=False).mean()

    def rsi(self, close: pd.Series, period: int = 14) -> pd.Series:
        """
        Relative Strength Index (Wilder's smoothing).

        Args:
            close: Close prices.
            period: RSI period.

        Returns:
            RSI series (0-100).
        """

        delta = close.diff()
        gain = delta.clip(lower=0.0)
        loss = (-delta).clip(lower=0.0)
        avg_gain = gain.ewm(alpha=1 / period, adjust=False).mean()
        avg_loss = loss.ewm(alpha=1 / period, adjust=False).mean()
        rs = avg_gain / avg_loss.replace(0, np.nan)
        rsi_val = 100 - (100 / (1 + rs))
        return rsi_val.fillna(50.0)

    def atr(self, df: pd.DataFrame, period: int = 14) -> pd.Series:
        """
        Average True Range.

        Args:
            df: DataFrame with ``high``, ``low``, ``close``.
            period: ATR period.

        Returns:
            ATR series.
        """

        high = df["high"].astype(float)
        low = df["low"].astype(float)
        close = df["close"].astype(float)
        prev_close = close.shift(1)
        tr = pd.concat(
            [
                (high - low),
                (high - prev_close).abs(),
                (low - prev_close).abs(),
            ],
            axis=1,
        ).max(axis=1)
        return tr.ewm(alpha=1 / period, adjust=False).mean()

    def vwap(self, df: pd.DataFrame) -> pd.Series:
        """
        Session VWAP using cumulative typical price * volume.

        Args:
            df: OHLCV with ``high``, ``low``, ``close``, ``volume``.

        Returns:
            VWAP series for the ordered candle sequence.
        """

        typical = (df["high"] + df["low"] + df["close"]) / 3.0
        vol = df["volume"].astype(float).replace(0, np.nan).fillna(1.0)
        pv = typical * vol
        return pv.cumsum() / vol.cumsum()

    def enrich(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Append ``ema9``, ``ema21``, ``ema200``, ``rsi14``, ``atr14``, ``vwap``.

        Args:
            df: OHLCV DataFrame.

        Returns:
            Copy with indicator columns added.
        """

        out = df.copy()
        close = out["close"].astype(float)
        out["ema9"] = self.ema(close, 9)
        out["ema21"] = self.ema(close, 21)
        out["ema200"] = self.ema(close, 200)
        out["rsi14"] = self.rsi(close, 14)
        out["atr14"] = self.atr(out, 14)
        out["vwap"] = self.vwap(out)
        out["adx14"] = self.adx(out, 14)
        macd_line, macd_signal, macd_hist = self.macd(close)
        out["macd"] = macd_line
        out["macd_signal"] = macd_signal
        out["macd_hist"] = macd_hist
        return out

    def adx(self, df: pd.DataFrame, period: int = 14) -> pd.Series:
        """Average Directional Index (trend strength)."""

        high = df["high"].astype(float)
        low = df["low"].astype(float)
        close = df["close"].astype(float)
        up = high.diff()
        down = -low.diff()
        plus_dm = up.where((up > down) & (up > 0), 0.0)
        minus_dm = down.where((down > up) & (down > 0), 0.0)
        tr = pd.concat(
            [(high - low), (high - close.shift()).abs(), (low - close.shift()).abs()],
            axis=1,
        ).max(axis=1)
        atr = tr.ewm(alpha=1 / period, adjust=False).mean()
        plus_di = 100 * plus_dm.ewm(alpha=1 / period, adjust=False).mean() / atr.replace(0, np.nan)
        minus_di = 100 * minus_dm.ewm(alpha=1 / period, adjust=False).mean() / atr.replace(0, np.nan)
        dx = (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan) * 100
        return dx.ewm(alpha=1 / period, adjust=False).mean().fillna(0.0)

    def macd(
        self, close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9
    ) -> tuple[pd.Series, pd.Series, pd.Series]:
        """MACD line, signal line, and histogram."""

        ema_fast = close.ewm(span=fast, adjust=False).mean()
        ema_slow = close.ewm(span=slow, adjust=False).mean()
        line = ema_fast - ema_slow
        sig = line.ewm(span=signal, adjust=False).mean()
        hist = line - sig
        return line, sig, hist
