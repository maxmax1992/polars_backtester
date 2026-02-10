"""Base strategy abstract class for all trading strategies."""

from abc import ABC, abstractmethod
from typing import Any

import numpy as np
import polars as pl

from capital_backtesting.core.config import BacktestConfig


class BaseStrategy(ABC):
    """
    Abstract base class for trading strategies.

    All strategies must implement:
    - get_strategy_params(): Return dict of strategy-specific parameters
    - calculate_indicators(): Calculate all indicators
    - check_entry_conditions(): Check if entry conditions are met
    - calculate_exit_stop(): Calculate stop loss for exit
    - get_warmup_period(): Return minimum warmup period needed
    """

    def __init__(self, config: BacktestConfig) -> None:
        """
        Initialize strategy with configuration.

        Args:
            config: Backtest configuration
        """
        self.config = config

    @abstractmethod
    def get_strategy_params(self) -> dict[str, Any]:
        """
        Get strategy-specific parameters.

        Returns:
            Dictionary of parameter names and values
        """
        pass

    @abstractmethod
    def calculate_indicators(self, df: pl.DataFrame) -> dict[str, np.ndarray]:
        """
        Calculate all indicators needed for the strategy.

        Args:
            df: Polars DataFrame with OHLCV data

        Returns:
            Dictionary mapping indicator names to numpy arrays
        """
        pass

    @abstractmethod
    def check_entry_conditions(
        self,
        i: int,
        close: np.ndarray,
        high: np.ndarray,
        low: np.ndarray,
        indicators: dict[str, np.ndarray],
    ) -> bool:
        """
        Check if entry conditions are met at given index.

        Args:
            i: Current bar index
            close: Close prices array
            high: High prices array
            low: Low prices array
            indicators: Dictionary of indicator arrays

        Returns:
            True if can enter, False otherwise
        """
        pass

    @abstractmethod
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

        Args:
            i: Current bar index
            entry_price: Entry price of position
            highest_since_entry: Highest price since entry
            bars_since_entry: Number of bars since entry
            high: High prices array
            low: Low prices array
            close: Close prices array
            indicators: Dictionary of indicator arrays
            current_stop: Current stop value (None on entry bar)

        Returns:
            New stop level
        """
        pass

    @abstractmethod
    def get_warmup_period(self) -> int:
        """
        Get minimum warmup period needed for indicators.

        Returns:
            Number of bars needed for warmup
        """
        pass

    def get_position_size(self, equity: float, entry_price: float) -> float:
        """
        Calculate position size based on equity and leverage.

        Args:
            equity: Current equity
            entry_price: Entry price

        Returns:
            Position size (number of contracts/shares)
        """
        position_value = equity * self.config.leverage
        position_size = position_value / entry_price
        return round(position_size, 1)  # Match TradingView rounding

    def calculate_commission(self, position_size: float) -> float:
        """
        Calculate commission for a trade (entry + exit).

        Args:
            position_size: Position size

        Returns:
            Total commission (entry + exit)
        """
        return position_size * self.config.commission * 2
