"""
Pine Script-like indicator library for Python.
Provides ta.* functions matching TradingView's implementations.
"""

import numpy as np
from typing import Tuple


class TA:
    """Technical Analysis indicators matching Pine Script ta.* namespace"""

    @staticmethod
    def atr(high: np.ndarray, low: np.ndarray, close: np.ndarray, period: int) -> np.ndarray:
        """
        Calculate Average True Range (ATR).

        Args:
            high: High prices
            low: Low prices
            close: Close prices
            period: ATR period

        Returns:
            ATR values as numpy array
        """
        n = len(close)

        # True Range components
        high_low = high - low
        high_close = np.abs(high - np.roll(close, 1))
        low_close = np.abs(low - np.roll(close, 1))

        # True Range is max of the three
        tr = np.maximum(np.maximum(high_low, high_close), low_close)
        tr[0] = high_low[0]  # First bar only uses high-low

        # ATR using SMA of TR (Pine Script uses RMA, but for simplicity we use SMA)
        # For exact Pine Script matching, should use Wilder's smoothing (RMA)
        atr = np.zeros(n)
        atr[0] = tr[0]

        # Use RMA (Wilder's smoothing) to match Pine Script exactly
        alpha = 1.0 / period
        for i in range(1, n):
            if i < period:
                atr[i] = np.mean(tr[:i+1])
            else:
                atr[i] = alpha * tr[i] + (1 - alpha) * atr[i-1]

        return atr

    @staticmethod
    def sma(data: np.ndarray, period: int) -> np.ndarray:
        """
        Simple Moving Average.

        Args:
            data: Input data
            period: SMA period

        Returns:
            SMA values
        """
        n = len(data)
        sma = np.zeros(n)

        for i in range(n):
            if i < period - 1:
                sma[i] = np.mean(data[:i+1])
            else:
                sma[i] = np.mean(data[i-period+1:i+1])

        return sma

    @staticmethod
    def supertrend(high: np.ndarray, low: np.ndarray, close: np.ndarray,
                   factor: float, atr_period: int) -> Tuple[np.ndarray, np.ndarray]:
        """
        Calculate Supertrend indicator matching TradingView's ta.supertrend().

        Args:
            high: High prices
            low: Low prices
            close: Close prices
            factor: ATR multiplier
            atr_period: ATR calculation period

        Returns:
            Tuple of (supertrend_values, direction)
            direction: 1 = uptrend (bullish), -1 = downtrend (bearish)
        """
        n = len(close)

        # Calculate ATR
        atr = TA.atr(high, low, close, atr_period)

        # HL2 (average of high and low)
        hl2 = (high + low) / 2

        # Basic bands
        basic_ub = hl2 + (factor * atr)
        basic_lb = hl2 - (factor * atr)

        # Initialize arrays
        final_ub = np.zeros(n)
        final_lb = np.zeros(n)
        supertrend = np.zeros(n)
        direction = np.ones(n, dtype=int)  # 1 = downtrend, -1 = uptrend

        final_ub[0] = basic_ub[0]
        final_lb[0] = basic_lb[0]

        for i in range(1, n):
            # Final upper band
            if basic_ub[i] < final_ub[i-1] or close[i-1] > final_ub[i-1]:
                final_ub[i] = basic_ub[i]
            else:
                final_ub[i] = final_ub[i-1]

            # Final lower band
            if basic_lb[i] > final_lb[i-1] or close[i-1] < final_lb[i-1]:
                final_lb[i] = basic_lb[i]
            else:
                final_lb[i] = final_lb[i-1]

            # Direction
            # Pine Script: dir = 1 when bearish (price below ST), -1 when bullish (price above ST)
            if close[i] > final_ub[i]:
                direction[i] = -1  # Uptrend (bullish)
            elif close[i] < final_lb[i]:
                direction[i] = 1   # Downtrend (bearish)
            else:
                direction[i] = direction[i-1]

            # Supertrend value
            if direction[i] == -1:
                supertrend[i] = final_lb[i]
            else:
                supertrend[i] = final_ub[i]

        return supertrend, direction

    @staticmethod
    def dmi(high: np.ndarray, low: np.ndarray, close: np.ndarray,
            period: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Calculate DMI (Directional Movement Index) and ADX.

        Args:
            high: High prices
            low: Low prices
            close: Close prices
            period: DMI period

        Returns:
            Tuple of (di_plus, di_minus, adx)
        """
        n = len(close)

        # Directional movements
        plus_dm = np.zeros(n)
        minus_dm = np.zeros(n)

        for i in range(1, n):
            up_move = high[i] - high[i-1]
            down_move = low[i-1] - low[i]

            if up_move > down_move and up_move > 0:
                plus_dm[i] = up_move
            if down_move > up_move and down_move > 0:
                minus_dm[i] = down_move

        # True Range
        atr = TA.atr(high, low, close, period)

        # Smooth DM using RMA
        alpha = 1.0 / period
        plus_dm_smooth = np.zeros(n)
        minus_dm_smooth = np.zeros(n)

        plus_dm_smooth[0] = plus_dm[0]
        minus_dm_smooth[0] = minus_dm[0]

        for i in range(1, n):
            if i < period:
                plus_dm_smooth[i] = np.mean(plus_dm[:i+1])
                minus_dm_smooth[i] = np.mean(minus_dm[:i+1])
            else:
                plus_dm_smooth[i] = alpha * plus_dm[i] + (1 - alpha) * plus_dm_smooth[i-1]
                minus_dm_smooth[i] = alpha * minus_dm[i] + (1 - alpha) * minus_dm_smooth[i-1]

        # Directional Indicators
        di_plus = 100 * plus_dm_smooth / atr
        di_minus = 100 * minus_dm_smooth / atr

        # DX
        dx = 100 * np.abs(di_plus - di_minus) / (di_plus + di_minus + 1e-10)

        # ADX (smoothed DX)
        adx = np.zeros(n)
        adx[0] = dx[0]

        for i in range(1, n):
            if i < period:
                adx[i] = np.mean(dx[:i+1])
            else:
                adx[i] = alpha * dx[i] + (1 - alpha) * adx[i-1]

        return di_plus, di_minus, adx


# Create singleton instance for convenient usage
ta = TA()
