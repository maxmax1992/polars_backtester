"""
3 ST Trailing Strategy - Reverse engineered from PineScript.
Simple strategy with 3 Supertrend indicators + SMA filter + ATR trailing stop.
"""

from typing import Any

import numpy as np
import polars as pl

from capital_backtesting.core.config import BacktestConfig
from capital_backtesting.indicators.pinescript import ta
from capital_backtesting.strategies.base import BaseStrategy


class Strategy3STTrailing(BaseStrategy):
    """3 Supertrend Strategy with ATR trailing stop from highest high."""

    def __init__(
        self,
        config: BacktestConfig,
        sma_length: int = 200,
        st1_period: int = 10,
        st1_factor: float = 5.0,
        st2_period: int = 20,
        st2_factor: float = 10.0,
        st3_period: int = 30,
        st3_factor: float = 15.0,
        trail_atr_period: int = 24,
        trail_atr_mult: float = 12.0,
    ):
        """
        Initialize strategy parameters.

        Args:
            config: Backtest configuration
            sma_length: SMA period for trend filter
            st1_period: Supertrend 1 ATR period
            st1_factor: Supertrend 1 factor
            st2_period: Supertrend 2 ATR period
            st2_factor: Supertrend 2 factor
            st3_period: Supertrend 3 ATR period
            st3_factor: Supertrend 3 factor
            trail_atr_period: ATR period for trailing stop
            trail_atr_mult: ATR multiplier for trailing stop
        """
        super().__init__(config)

        self.sma_length = sma_length
        self.st1_period = st1_period
        self.st1_factor = st1_factor
        self.st2_period = st2_period
        self.st2_factor = st2_factor
        self.st3_period = st3_period
        self.st3_factor = st3_factor
        self.trail_atr_period = trail_atr_period
        self.trail_atr_mult = trail_atr_mult

    def get_strategy_params(self) -> dict[str, Any]:
        """Get strategy-specific parameters."""
        return {
            "sma_length": self.sma_length,
            "st1_period": self.st1_period,
            "st1_factor": self.st1_factor,
            "st2_period": self.st2_period,
            "st2_factor": self.st2_factor,
            "st3_period": self.st3_period,
            "st3_factor": self.st3_factor,
            "trail_atr_period": self.trail_atr_period,
            "trail_atr_mult": self.trail_atr_mult,
        }

    def calculate_indicators(self, df: pl.DataFrame) -> dict[str, np.ndarray]:
        """Calculate all strategy indicators."""
        close = df["close"].to_numpy()
        high = df["high"].to_numpy()
        low = df["low"].to_numpy()

        print(f"   - SMA {self.sma_length}...")
        sma = ta.sma(close, self.sma_length)

        print(f"   - Supertrend 1 ({self.st1_period}, {self.st1_factor})...")
        st1, st1_dir = ta.supertrend(high, low, close, self.st1_factor, self.st1_period)

        print(f"   - Supertrend 2 ({self.st2_period}, {self.st2_factor})...")
        st2, st2_dir = ta.supertrend(high, low, close, self.st2_factor, self.st2_period)

        print(f"   - Supertrend 3 ({self.st3_period}, {self.st3_factor})...")
        st3, st3_dir = ta.supertrend(high, low, close, self.st3_factor, self.st3_period)

        print(f"   - ATR {self.trail_atr_period} for trailing stop...")
        trail_atr = ta.atr(high, low, close, self.trail_atr_period)

        return {
            "sma": sma,
            "st1": st1,
            "st1_dir": st1_dir,
            "st2": st2,
            "st2_dir": st2_dir,
            "st3": st3,
            "st3_dir": st3_dir,
            "trail_atr": trail_atr,
        }

    def check_entry_conditions(
        self,
        i: int,
        close: np.ndarray,
        high: np.ndarray,
        low: np.ndarray,
        indicators: dict[str, np.ndarray],
    ) -> bool:
        """Check if entry conditions are met."""
        # All 3 supertrends bullish (dir == -1 in PineScript means bullish)
        st1_bull = indicators["st1_dir"][i] == -1
        st2_bull = indicators["st2_dir"][i] == -1
        st3_bull = indicators["st3_dir"][i] == -1

        # Price above SMA
        above_sma = close[i] > indicators["sma"][i]

        # ATR must be valid
        atr_valid = not np.isnan(indicators["trail_atr"][i])

        return st1_bull and st2_bull and st3_bull and above_sma and atr_valid

    def calculate_exit_stop(
        self,
        i: int,
        entry_price: float,
        highest_since_entry: float,
        bars_since_entry: int,
        high: np.ndarray,
        low: np.ndarray,
        close: np.ndarray,
        indicators: dict[str, np.ndarray],
        current_stop: float | None,
    ) -> float:
        """
        Calculate exit stop for current bar.

        PineScript logic:
        - On entry: trailStop = high - trailAtr * trailAtrMult
        - While in position:
            - highSince = max(highSince, high)
            - newStop = highSince - trailAtr * trailAtrMult
            - if newStop > trailStop: trailStop = newStop
        """
        atr = indicators["trail_atr"][i]

        if current_stop is None:
            # Initial stop on entry bar: use high - ATR * mult
            return high[i] - (atr * self.trail_atr_mult)
        else:
            # Update stop: calculate from highest high, but only raise (never lower)
            new_stop = highest_since_entry - (atr * self.trail_atr_mult)
            return max(current_stop, new_stop)

    def get_warmup_period(self) -> int:
        """Get minimum warmup period needed."""
        return self.sma_length
