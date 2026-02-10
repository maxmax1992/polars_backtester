"""
45s Supertrend Strategy - Refactored to use BaseStrategy.
Matches TradingView strategy exactly.
"""

from typing import Any

import numpy as np
import polars as pl

from capital_backtesting.core.config import BacktestConfig
from capital_backtesting.strategies.base import BaseStrategy
from capital_backtesting.indicators.pinescript import ta


class Strategy45s(BaseStrategy):
    """45s Supertrend Strategy with ATR trailing stop."""

    def __init__(
        self,
        config: BacktestConfig,
        use_break_even: bool = False,
        trail_atr_mult: float | None = None,
        sma_length: int = 900,
        st1_period: int = 10,
        st1_factor: float = 5.0,
        st2_period: int = 20,
        st2_factor: float = 10.0,
        st3_period: int = 30,
        st3_factor: float = 15.0,
        trail_atr_period: int = 24,
        adx_period: int = 28,
        adx_threshold: float = 25.0,
        be_atr_mult: float = 2.0,
        be_offset: float = 0.1,
        time_decay_rate: float = 0.02,
        min_trail_mult: float = 0.6,
    ):
        """
        Initialize strategy parameters.

        Args:
            config: Backtest configuration
            use_break_even: Enable break-even logic with parabolic tightening
            trail_atr_mult: ATR multiplier for trailing stop (15.0 standard, 5.0 BE mode)
            sma_length: SMA period for trend filter
            st1_period: Supertrend 1 period
            st1_factor: Supertrend 1 ATR factor
            st2_period: Supertrend 2 period
            st2_factor: Supertrend 2 ATR factor
            st3_period: Supertrend 3 period
            st3_factor: Supertrend 3 ATR factor
            trail_atr_period: ATR period for trailing stop
            adx_period: ADX period
            adx_threshold: ADX threshold for consolidation filter
            be_atr_mult: Break-even trigger (price must move this many ATRs above entry)
            be_offset: Break-even offset (stop placed at entry + offset×ATR)
            time_decay_rate: Rate at which trailing multiplier decreases per bar
            min_trail_mult: Minimum trailing multiplier after decay
        """
        super().__init__(config)

        self.use_break_even = use_break_even
        self.sma_length = sma_length
        self.st1_period = st1_period
        self.st1_factor = st1_factor
        self.st2_period = st2_period
        self.st2_factor = st2_factor
        self.st3_period = st3_period
        self.st3_factor = st3_factor
        self.trail_atr_period = trail_atr_period
        self.adx_period = adx_period
        self.adx_threshold = adx_threshold

        # Trail multiplier depends on mode
        if trail_atr_mult is None:
            self.trail_atr_mult = 5.0 if use_break_even else 15.0
        else:
            self.trail_atr_mult = trail_atr_mult

        # Break-even parameters
        self.be_atr_mult = be_atr_mult
        self.be_offset = be_offset
        self.time_decay_rate = time_decay_rate
        self.min_trail_mult = min_trail_mult

    def get_strategy_params(self) -> dict[str, Any]:
        """Get strategy-specific parameters."""
        return {
            "use_break_even": self.use_break_even,
            "sma_length": self.sma_length,
            "st1_period": self.st1_period,
            "st1_factor": self.st1_factor,
            "st2_period": self.st2_period,
            "st2_factor": self.st2_factor,
            "st3_period": self.st3_period,
            "st3_factor": self.st3_factor,
            "trail_atr_period": self.trail_atr_period,
            "trail_atr_mult": self.trail_atr_mult,
            "adx_period": self.adx_period,
            "adx_threshold": self.adx_threshold,
            "be_atr_mult": self.be_atr_mult,
            "be_offset": self.be_offset,
            "time_decay_rate": self.time_decay_rate,
            "min_trail_mult": self.min_trail_mult,
        }

    def calculate_indicators(self, df: pl.DataFrame) -> dict[str, np.ndarray]:
        """Calculate all strategy indicators."""
        close = df["close"].to_numpy()
        high = df["high"].to_numpy()
        low = df["low"].to_numpy()

        print("   - SMA 900...")
        sma_900 = ta.sma(close, self.sma_length)

        print("   - Supertrend 1 (14, 2.0)...")
        st1, st1_dir = ta.supertrend(high, low, close, self.st1_factor, self.st1_period)

        print("   - Supertrend 2 (20, 4.0)...")
        st2, st2_dir = ta.supertrend(high, low, close, self.st2_factor, self.st2_period)

        print("   - Supertrend 3 (30, 7.0)...")
        st3, st3_dir = ta.supertrend(high, low, close, self.st3_factor, self.st3_period)

        print("   - ATR 14 for trailing stop...")
        atr_14 = ta.atr(high, low, close, self.trail_atr_period)

        print("   - ADX 28 for consolidation filter...")
        di_plus, di_minus, adx = ta.dmi(high, low, close, self.adx_period)

        return {
            "sma_900": sma_900,
            "st1": st1,
            "st1_dir": st1_dir,
            "st2": st2,
            "st2_dir": st2_dir,
            "st3": st3,
            "st3_dir": st3_dir,
            "atr_14": atr_14,
            "adx": adx,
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
        # All supertrends bullish (dir == -1)
        st_all_bullish = (
            indicators["st1_dir"][i] == -1
            and indicators["st2_dir"][i] == -1
            and indicators["st3_dir"][i] == -1
        )

        # Price above SMA
        above_sma = close[i] > indicators["sma_900"][i]

        # Not consolidating (ADX >= threshold)
        # not_consolidating = indicators["adx"][i] >= self.adx_threshold

        # ATR must be valid
        atr_valid = not np.isnan(indicators["atr_14"][i])

        return st_all_bullish and atr_valid and above_sma #and not_consolidating and atr_valid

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
        """Calculate exit stop for current bar."""
        atr = indicators["atr_14"][i]

        if current_stop is None:
            # Initial stop on entry bar
            if self.use_break_even:
                # Break-even mode: use high for initial stop
                return high[i] - (atr * self.trail_atr_mult)
            else:
                # Standard mode: use close for initial stop
                return close[i] - (atr * self.trail_atr_mult)
        else:
            # Update stop on subsequent bars
            if self.use_break_even:
                # Parabolic tightening: reduce multiplier over time
                time_decay = max(
                    self.min_trail_mult,
                    self.trail_atr_mult - (bars_since_entry * self.time_decay_rate),
                )

                # Chandelier: trail from highest high
                new_stop = highest_since_entry - (atr * time_decay)

                # Break-even logic: floor stop once trigger is hit
                be_level = entry_price + (atr * self.be_offset)
                be_trigger = entry_price + (atr * self.be_atr_mult)

                if highest_since_entry >= be_trigger:
                    new_stop = max(new_stop, be_level)

                return new_stop
            else:
                # Standard mode: simple trailing from close
                return close[i] - (atr * self.trail_atr_mult)

    def get_warmup_period(self) -> int:
        """Get minimum warmup period needed."""
        return self.sma_length
