"""Backtest engine for executing strategies."""

from datetime import datetime

import numpy as np
import polars as pl

from capital_backtesting.core.config import BacktestResult, TradeResult
from capital_backtesting.strategies.base import BaseStrategy


class BacktestEngine:
    """Engine for running backtests on strategies."""

    def __init__(self, strategy: BaseStrategy) -> None:
        """
        Initialize backtest engine.

        Args:
            strategy: Strategy instance to backtest
        """
        self.strategy = strategy

    def run(self, df: pl.DataFrame) -> BacktestResult:
        """
        Run backtest on historical data.

        Args:
            df: Polars DataFrame with OHLCV data (columns: timestamp, open, high, low, close, volume)

        Returns:
            BacktestResult with equity curve and trades
        """
        print(f"📊 Loaded {len(df):,} candles")
        print(f"   Date range: {df['timestamp'].min()} to {df['timestamp'].max()}")

        print("\n⚙️  Calculating indicators on full dataset...")
        indicators = self.strategy.calculate_indicators(df)

        # Extract price arrays
        open_price = df["open"].to_numpy()
        high = df["high"].to_numpy()
        low = df["low"].to_numpy()
        close = df["close"].to_numpy()
        timestamp = df["timestamp"].to_numpy()

        # Determine start index
        warmup_period = self.strategy.get_warmup_period()
        start_idx = warmup_period

        if self.strategy.config.start_date:
            start_dt = datetime.fromisoformat(self.strategy.config.start_date)
            start_dt_np = np.datetime64(start_dt)
            for i in range(warmup_period, len(timestamp)):
                if timestamp[i] >= start_dt_np:
                    start_idx = i
                    print(
                        f"   Filtered trades to start from: {self.strategy.config.start_date} (index {start_idx})"
                    )
                    break

        print(f"\n🔄 Running simulation from index {start_idx}...")
        equity_curve, trades = self._simulate_trades(
            open_price, high, low, close, timestamp, indicators, start_idx
        )

        return BacktestResult(equity_curve=equity_curve, trades=trades, config=self.strategy.config)

    def _simulate_trades(
        self,
        open_price: np.ndarray,
        high: np.ndarray,
        low: np.ndarray,
        close: np.ndarray,
        timestamp: np.ndarray,
        indicators: dict[str, np.ndarray],
        start_idx: int,
    ) -> tuple[list[float], list[TradeResult]]:
        """
        Simulate trading with position management.

        Args:
            open_price: Open prices
            high: High prices
            low: Low prices
            close: Close prices
            timestamp: Timestamps
            indicators: Dictionary of indicator arrays
            start_idx: Index to start trading from

        Returns:
            Tuple of (equity_curve, trades)
        """
        equity = self.strategy.config.initial_capital
        position_size = 0.0
        entry_price = 0.0
        trail_stop: float | None = None
        highest_since_entry: float | None = None
        bars_since_entry = 0

        trades: list[TradeResult] = []
        equity_curve = [equity] * start_idx

        print(f"   Starting trading from bar index {start_idx}")

        for i in range(start_idx, len(close)):
            current_high = high[i]
            current_close = close[i]
            current_time = timestamp[i]

            # Check entry conditions
            if position_size == 0:
                if self.strategy.check_entry_conditions(i, close, high, low, indicators):
                    # Enter position
                    position_size = self.strategy.get_position_size(equity, current_close)
                    entry_price = current_close
                    highest_since_entry = current_high
                    bars_since_entry = 0

                    # Initialize stop
                    trail_stop = self.strategy.calculate_exit_stop(
                        i,
                        entry_price,
                        highest_since_entry,
                        bars_since_entry,
                        high,
                        low,
                        close,
                        indicators,
                        None,
                    )

                    position_value = equity * self.strategy.config.leverage

                    trades.append(
                        TradeResult(
                            trade_num=len([t for t in trades if t.is_completed()]) + 1,
                            entry_time=current_time,
                            entry_price=current_close,
                            position_size=position_size,
                            position_value=position_value,
                            equity_before=equity,
                        )
                    )

            # Update trailing stop if in position
            elif position_size > 0 and highest_since_entry is not None and trail_stop is not None:
                highest_since_entry = max(highest_since_entry, current_high)
                bars_since_entry += 1

                new_stop = self.strategy.calculate_exit_stop(
                    i,
                    entry_price,
                    highest_since_entry,
                    bars_since_entry,
                    high,
                    low,
                    close,
                    indicators,
                    trail_stop,
                )

                # Only ratchet up
                if new_stop > trail_stop:
                    trail_stop = new_stop

            # Check exit
            if position_size > 0 and trail_stop is not None:
                if current_close < trail_stop:
                    # Close position
                    commission = self.strategy.calculate_commission(position_size)
                    pnl = (current_close - entry_price) * position_size - commission
                    equity += pnl

                    # Update last trade
                    last_trade = trades[-1]
                    last_trade.exit_time = current_time
                    last_trade.exit_price = current_close
                    last_trade.pnl = pnl
                    last_trade.equity_after = equity
                    last_trade.return_pct = (
                        pnl / (entry_price * position_size / self.strategy.config.leverage)
                    ) * 100

                    position_size = 0.0
                    trail_stop = None
                    highest_since_entry = None
                    bars_since_entry = 0

            # Update equity curve
            if position_size > 0:
                unrealized_pnl = (current_close - entry_price) * position_size
                equity_curve.append(equity + unrealized_pnl)
            else:
                equity_curve.append(equity)

        return equity_curve, trades
