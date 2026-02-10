"""
45s Supertrend Strategy - Modular implementation
Matches TradingView strategy exactly
"""

from datetime import datetime

import numpy as np
import polars as pl

from capital_backtesting.indicators import add_dmi, add_supertrend, ta


class Strategy45s:
    """45s Supertrend Strategy with ATR trailing stop"""

    def __init__(
        self,
        initial_capital: float = 798.12,
        leverage: float = 20.0,
        commission: float = 0.25,
        use_break_even: bool = False,
        trail_atr_mult: float = None,
        be_atr_mult: float = 2.0,
        be_offset: float = 0.1,
        time_decay_rate: float = 0.02,
        min_trail_mult: float = 0.6,
    ):
        """
        Initialize strategy parameters.

        Args:
            initial_capital: Starting capital in USD
            leverage: Position leverage (1-100x)
            commission: Commission per trade
            use_break_even: Enable break-even logic with parabolic tightening
            trail_atr_mult: ATR multiplier for trailing stop (15.0 for standard, 5.0 for BE mode)
            be_atr_mult: Break-even trigger (price must move this many ATRs above entry)
            be_offset: Break-even offset (stop placed at entry + offset×ATR)
            time_decay_rate: Rate at which trailing multiplier decreases per bar
            min_trail_mult: Minimum trailing multiplier after decay
        """
        self.initial_capital = initial_capital
        self.leverage = leverage
        self.commission = commission
        self.use_break_even = use_break_even

        # Strategy parameters (from Pine Script)
        self.sma_length = 900
        self.st1_period = 14
        self.st1_factor = 2.0
        self.st2_period = 20
        self.st2_factor = 4.0
        self.st3_period = 30
        self.st3_factor = 7.0
        self.trail_atr_period = 14
        # Trail multiplier depends on mode
        if trail_atr_mult is None:
            self.trail_atr_mult = 5.0 if use_break_even else 15.0
        else:
            self.trail_atr_mult = trail_atr_mult
        self.adx_period = 28
        self.adx_threshold = 25

        # Break-even parameters
        self.be_atr_mult = be_atr_mult
        self.be_offset = be_offset
        self.time_decay_rate = time_decay_rate
        self.min_trail_mult = min_trail_mult

    def calculate_indicators(self, df: pl.DataFrame) -> dict[str, np.ndarray]:
        """
        Calculate all strategy indicators using Polars expressions.

        Args:
            df: Polars DataFrame with OHLCV data

        Returns:
            Dictionary of indicator arrays (NumPy for backward compatibility)
        """
        print("   - Calculating indicators with Polars...")

        # Add SMA using Polars expression
        print("   - SMA 900...")
        df = df.with_columns(ta.sma(pl.col("close"), self.sma_length).alias("sma_900"))

        # Add Supertrend indicators using helper function
        print("   - Supertrend 1 (14, 2.0)...")
        df = add_supertrend(df, factor=self.st1_factor, atr_period=self.st1_period, suffix="_1")

        print("   - Supertrend 2 (20, 4.0)...")
        df = add_supertrend(df, factor=self.st2_factor, atr_period=self.st2_period, suffix="_2")

        print("   - Supertrend 3 (30, 7.0)...")
        df = add_supertrend(df, factor=self.st3_factor, atr_period=self.st3_period, suffix="_3")

        # Add ATR for trailing stop
        print("   - ATR 14 for trailing stop...")
        df = df.with_columns(
            ta.atr(pl.col("high"), pl.col("low"), pl.col("close"), self.trail_atr_period).alias(
                "atr_14"
            )
        )

        # Add DMI/ADX using helper function
        print("   - ADX 28 for consolidation filter...")
        df = add_dmi(df, period=self.adx_period)

        # Extract NumPy arrays for backward compatibility with existing backtest logic
        return {
            "sma_900": df["sma_900"].to_numpy(),
            "st1": df["supertrend_1"].to_numpy(),
            "st1_dir": df["st_direction_1"].to_numpy(),
            "st2": df["supertrend_2"].to_numpy(),
            "st2_dir": df["st_direction_2"].to_numpy(),
            "st3": df["supertrend_3"].to_numpy(),
            "st3_dir": df["st_direction_3"].to_numpy(),
            "atr_14": df["atr_14"].to_numpy(),
            "adx": df["adx"].to_numpy(),
        }

    def check_conditions(self, indicators: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        """
        Check entry conditions.

        Args:
            indicators: Dictionary of calculated indicators

        Returns:
            Dictionary of condition arrays
        """
        # All supertrends bullish (dir == -1)
        st_all_bullish = (
            (indicators["st1_dir"] == -1)
            & (indicators["st2_dir"] == -1)
            & (indicators["st3_dir"] == -1)
        )

        # Price above SMA
        # above_sma will be calculated in backtest (requires sma_900 indicator)

        # Not consolidating (ADX >= 25)
        not_consolidating = indicators["adx"] >= self.adx_threshold

        return {
            "st_all_bullish": st_all_bullish,
            "not_consolidating": not_consolidating,
        }

    def run_backtest(
        self, df: pl.DataFrame, start_date: str = None
    ) -> tuple[list[float], list[dict]]:
        """
        Run backtest on historical data.

        Args:
            df: Polars DataFrame with OHLCV data
            start_date: Optional start date filter (YYYY-MM-DD) for TRADING, not data loading

        Returns:
            Tuple of (equity_curve, trades)
        """
        print(f"📊 Loaded {len(df):,} candles")
        print(f"   Date range: {df['timestamp'].min()} to {df['timestamp'].max()}")

        print("\n⚙️  Calculating indicators on full dataset...")

        # Calculate indicators on FULL dataset (don't filter yet - need history for warmup)
        indicators = self.calculate_indicators(df)

        # Get price data
        open_price = df["open"].to_numpy()
        high = df["high"].to_numpy()
        low = df["low"].to_numpy()
        close = df["close"].to_numpy()
        timestamp = df["timestamp"].to_numpy()

        # Check conditions
        conditions = self.check_conditions(indicators)

        # Add close-dependent conditions
        above_sma = close > indicators["sma_900"]

        # Final entry condition
        can_enter = conditions["st_all_bullish"] & above_sma & conditions["not_consolidating"]

        # Debug stats
        print("\n📈 Condition Analysis:")
        print(
            f"   ST1 Bullish: {(indicators['st1_dir'] == -1).sum():,} bars ({(indicators['st1_dir'] == -1).mean() * 100:.2f}%)"
        )
        print(
            f"   ST2 Bullish: {(indicators['st2_dir'] == -1).sum():,} bars ({(indicators['st2_dir'] == -1).mean() * 100:.2f}%)"
        )
        print(
            f"   ST3 Bullish: {(indicators['st3_dir'] == -1).sum():,} bars ({(indicators['st3_dir'] == -1).mean() * 100:.2f}%)"
        )
        print(
            f"   All ST Bullish: {conditions['st_all_bullish'].sum():,} bars ({conditions['st_all_bullish'].mean() * 100:.2f}%)"
        )
        print(f"   Above SMA900: {above_sma.sum():,} bars ({above_sma.mean() * 100:.2f}%)")
        print(
            f"   NOT Consolidating: {conditions['not_consolidating'].sum():,} bars ({conditions['not_consolidating'].mean() * 100:.2f}%)"
        )
        print(f"   ✅ All Conditions Met: {can_enter.sum():,} bars ({can_enter.mean() * 100:.2f}%)")

        # Determine start index for trading (after warmup + optional start_date filter)
        warmup_period = self.sma_length
        start_idx = warmup_period

        if start_date:
            start_dt = datetime.fromisoformat(start_date)
            start_dt_np = np.datetime64(start_dt)
            # Find first index >= start_date that's also >= warmup_period
            for i in range(warmup_period, len(timestamp)):
                if timestamp[i] >= start_dt_np:
                    start_idx = i
                    print(f"   Filtered trades to start from: {start_date} (index {start_idx})")
                    break

        # Run simulation
        print(f"\n🔄 Running simulation from index {start_idx}...")
        equity_curve, trades = self._simulate_trades(
            open_price, high, low, close, timestamp, can_enter, indicators["atr_14"], start_idx
        )

        return equity_curve, trades

    def _simulate_trades(
        self,
        open_price: np.ndarray,
        high: np.ndarray,
        low: np.ndarray,
        close: np.ndarray,
        timestamp: np.ndarray,
        can_enter: np.ndarray,
        atr_14: np.ndarray,
        start_idx: int,
    ) -> tuple[list[float], list[dict]]:
        """
        Simulate trading with proper position management.

        Args:
            open_price: Open prices (used for entries)
            high: High prices (used for Chandelier trailing stop)
            low: Low prices
            close: Close prices (used for exits)
            timestamp: Timestamps
            can_enter: Entry condition array
            atr_14: ATR values for trailing stop
            start_idx: Index to start trading from (after warmup and date filter)

        Returns:
            Tuple of (equity_curve, trades)
        """
        equity = self.initial_capital
        position_size = 0.0
        entry_price = 0.0
        trail_stop = None
        highest_since_entry = None
        bars_since_entry = 0

        trades = []

        print(f"   Starting trading from bar index {start_idx}")

        # Initialize equity curve up to start_idx
        equity_curve = [equity] * start_idx

        for i in range(start_idx, len(close)):
            open_price[i]
            current_high = high[i]
            low[i]
            current_close = close[i]
            current_time = timestamp[i]

            # Check entry conditions (enter on SAME bar, not next bar)
            if position_size == 0 and can_enter[i] and not np.isnan(atr_14[i]):
                # Enter at CLOSE of current bar (matching Pine Script)
                position_value = equity * self.leverage
                position_size = position_value / current_close

                # Round to 1 decimal place like TradingView
                position_size = round(position_size, 1)

                # Store entry price as CLOSE (matching Pine Script line 115)
                entry_price = current_close
                highest_since_entry = current_high
                bars_since_entry = 0

                # Initialize stop based on mode using current bar's high and ATR
                if self.use_break_even:
                    # Break-even mode: use high for initial stop (Pine line 116)
                    trail_stop = current_high - (atr_14[i] * self.trail_atr_mult)
                else:
                    # Standard mode: use close for initial stop
                    trail_stop = current_close - (atr_14[i] * self.trail_atr_mult)

                trades.append(
                    {
                        "trade_num": len([t for t in trades if "pnl" in t]) + 1,
                        "entry_time": current_time,
                        "entry_price": current_close,
                        "position_size": position_size,
                        "position_value": position_value,
                        "equity_before": equity,
                    }
                )

            # Update trailing stop if in position (NOT on entry bar - matches Pine's 'else if')
            elif position_size > 0 and not np.isnan(atr_14[i]):
                # Update highest high
                highest_since_entry = max(highest_since_entry, current_high)
                bars_since_entry += 1

                if self.use_break_even:
                    # === Break-even mode: parabolic tightening + Chandelier + break-even floor ===

                    # 1. Parabolic tightening: reduce multiplier over time
                    time_decay = max(
                        self.min_trail_mult,
                        self.trail_atr_mult - (bars_since_entry * self.time_decay_rate),
                    )

                    # 2. Chandelier: trail from highest high
                    new_stop = highest_since_entry - (atr_14[i] * time_decay)

                    # 3. Break-even logic: floor stop once trigger is hit
                    be_level = entry_price + (atr_14[i] * self.be_offset)
                    be_trigger = entry_price + (atr_14[i] * self.be_atr_mult)

                    if highest_since_entry >= be_trigger:
                        new_stop = max(new_stop, be_level)

                    # Only ratchet up
                    if new_stop > trail_stop:
                        trail_stop = new_stop
                else:
                    # === Standard mode: simple trailing from close ===
                    new_stop = current_close - (atr_14[i] * self.trail_atr_mult)

                    if new_stop > trail_stop:
                        trail_stop = new_stop

            # Check exit (runs every bar, including entry bar - matches Pine line 138)
            if position_size > 0 and trail_stop is not None:
                if current_close < trail_stop:
                    # Close position
                    # Commission is per contract: $0.25 on entry + $0.25 on exit
                    entry_commission = position_size * self.commission
                    exit_commission = position_size * self.commission
                    total_commission = entry_commission + exit_commission
                    pnl = (current_close - entry_price) * position_size - total_commission
                    equity += pnl

                    trades[-1]["exit_time"] = current_time
                    trades[-1]["exit_price"] = current_close
                    trades[-1]["pnl"] = pnl
                    trades[-1]["equity_after"] = equity
                    trades[-1]["return_pct"] = (
                        pnl / (entry_price * position_size / self.leverage)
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

    def print_results(self, equity_curve: list[float], trades: list[dict]):
        """Print backtest results"""
        print("\n" + "=" * 70)
        print("💰 BACKTEST RESULTS")
        print("=" * 70)

        final_equity = equity_curve[-1]
        total_return = (final_equity / self.initial_capital - 1) * 100

        print("\n💵 Capital:")
        print(f"   Initial: ${self.initial_capital:.2f}")
        print(f"   Final: ${final_equity:.2f}")
        print(f"   Total Return: {total_return:.2f}%")

        print("\n📊 Trades:")
        completed = [t for t in trades if "pnl" in t]
        open_trades = [t for t in trades if "pnl" not in t]

        print(f"   Total: {len(trades)}")
        print(f"   Completed: {len(completed)}")
        print(f"   Open: {len(open_trades)}")

        if completed:
            wins = [t for t in completed if t["pnl"] > 0]
            losses = [t for t in completed if t["pnl"] <= 0]

            print("\n📈 Performance:")
            print(f"   Wins: {len(wins)}")
            print(f"   Losses: {len(losses)}")
            if len(completed) > 0:
                print(f"   Win Rate: {len(wins) / len(completed) * 100:.2f}%")

            if wins:
                print(f"   Avg Win: ${np.mean([t['pnl'] for t in wins]):.2f}")
                print(f"   Max Win: ${max([t['pnl'] for t in wins]):.2f}")

            if losses:
                print(f"   Avg Loss: ${np.mean([t['pnl'] for t in losses]):.2f}")
                print(f"   Max Loss: ${min([t['pnl'] for t in losses]):.2f}")

            # Show first 5 trades
            print("\n📝 First 5 Completed Trades:")
            for trade in completed[:5]:
                print(
                    f"   #{trade['trade_num']}: {trade['entry_time']} Entry ${trade['entry_price']:.2f} → "
                    f"{trade['exit_time']} Exit ${trade['exit_price']:.2f} | P&L: ${trade['pnl']:.2f} ({trade['return_pct']:.2f}%)"
                )

        # Drawdown
        peak = equity_curve[0]
        max_dd = 0
        for eq in equity_curve:
            if eq > peak:
                peak = eq
            dd = (peak - eq) / peak * 100
            if dd > max_dd:
                max_dd = dd

        print("\n⚠️  Risk:")
        print(f"   Max Drawdown: {max_dd:.2f}%")
        print(f"   Leverage: {self.leverage}x")

        print("=" * 70)

        return completed
