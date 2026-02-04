"""
45s Supertrend Strategy - Modular implementation
Matches TradingView strategy exactly
"""

import polars as pl
import numpy as np
from datetime import datetime
from typing import List, Dict, Tuple
from pinescript_indicators import ta


class Strategy45s:
    """45s Supertrend Strategy with ATR trailing stop"""

    def __init__(self,
                 initial_capital: float = 798.12,
                 leverage: float = 20.0,
                 commission: float = 0.25):
        """
        Initialize strategy parameters.

        Args:
            initial_capital: Starting capital in USD
            leverage: Position leverage (1-100x)
            commission: Commission per trade
        """
        self.initial_capital = initial_capital
        self.leverage = leverage
        self.commission = commission

        # Strategy parameters (from Pine Script)
        self.sma_length = 900
        self.st1_period = 14
        self.st1_factor = 2.0
        self.st2_period = 20
        self.st2_factor = 4.0
        self.st3_period = 30
        self.st3_factor = 7.0
        self.trail_atr_period = 14
        self.trail_atr_mult = 15.0  # Key parameter!
        self.adx_period = 28
        self.adx_threshold = 25

    def calculate_indicators(self, df: pl.DataFrame) -> Dict[str, np.ndarray]:
        """
        Calculate all strategy indicators.

        Args:
            df: Polars DataFrame with OHLCV data

        Returns:
            Dictionary of indicator arrays
        """
        # Convert to numpy
        close = df['close'].to_numpy()
        high = df['high'].to_numpy()
        low = df['low'].to_numpy()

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
            'sma_900': sma_900,
            'st1': st1,
            'st1_dir': st1_dir,
            'st2': st2,
            'st2_dir': st2_dir,
            'st3': st3,
            'st3_dir': st3_dir,
            'atr_14': atr_14,
            'adx': adx,
        }

    def check_conditions(self, indicators: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        """
        Check entry conditions.

        Args:
            indicators: Dictionary of calculated indicators

        Returns:
            Dictionary of condition arrays
        """
        # All supertrends bullish (dir == -1)
        st_all_bullish = (
            (indicators['st1_dir'] == -1) &
            (indicators['st2_dir'] == -1) &
            (indicators['st3_dir'] == -1)
        )

        # Price above SMA
        above_sma = indicators['sma_900'] != 0  # Avoid division issues
        close = indicators['sma_900']  # Will be passed from outside
        # above_sma will be calculated in backtest

        # Not consolidating (ADX >= 25)
        not_consolidating = indicators['adx'] >= self.adx_threshold

        return {
            'st_all_bullish': st_all_bullish,
            'not_consolidating': not_consolidating,
        }

    def run_backtest(self, df: pl.DataFrame, start_date: str = None) -> Tuple[List[float], List[Dict]]:
        """
        Run backtest on historical data.

        Args:
            df: Polars DataFrame with OHLCV data
            start_date: Optional start date filter (YYYY-MM-DD)

        Returns:
            Tuple of (equity_curve, trades)
        """
        print(f"📊 Loaded {len(df):,} candles")
        print(f"   Date range: {df['timestamp'].min()} to {df['timestamp'].max()}")

        # Filter by start date
        if start_date:
            df = df.filter(pl.col('timestamp') >= datetime.fromisoformat(start_date))
            print(f"   Filtered to: {len(df):,} candles from {start_date}")

        print(f"\n⚙️  Calculating indicators...")

        # Calculate indicators
        indicators = self.calculate_indicators(df)

        # Get price data
        open_price = df['open'].to_numpy()
        close = df['close'].to_numpy()
        timestamp = df['timestamp'].to_numpy()

        # Check conditions
        conditions = self.check_conditions(indicators)

        # Add close-dependent conditions
        above_sma = close > indicators['sma_900']

        # Final entry condition
        can_enter = (
            conditions['st_all_bullish'] &
            above_sma &
            conditions['not_consolidating']
        )

        # Debug stats
        print(f"\n📈 Condition Analysis:")
        print(f"   ST1 Bullish: {(indicators['st1_dir'] == -1).sum():,} bars ({(indicators['st1_dir'] == -1).mean()*100:.2f}%)")
        print(f"   ST2 Bullish: {(indicators['st2_dir'] == -1).sum():,} bars ({(indicators['st2_dir'] == -1).mean()*100:.2f}%)")
        print(f"   ST3 Bullish: {(indicators['st3_dir'] == -1).sum():,} bars ({(indicators['st3_dir'] == -1).mean()*100:.2f}%)")
        print(f"   All ST Bullish: {conditions['st_all_bullish'].sum():,} bars ({conditions['st_all_bullish'].mean()*100:.2f}%)")
        print(f"   Above SMA900: {above_sma.sum():,} bars ({above_sma.mean()*100:.2f}%)")
        print(f"   NOT Consolidating: {conditions['not_consolidating'].sum():,} bars ({conditions['not_consolidating'].mean()*100:.2f}%)")
        print(f"   ✅ All Conditions Met: {can_enter.sum():,} bars ({can_enter.mean()*100:.2f}%)")

        # Run simulation
        print(f"\n🔄 Running simulation...")
        equity_curve, trades = self._simulate_trades(
            open_price, close, timestamp, can_enter, indicators['atr_14']
        )

        return equity_curve, trades

    def _simulate_trades(self, open_price: np.ndarray, close: np.ndarray,
                        timestamp: np.ndarray, can_enter: np.ndarray,
                        atr_14: np.ndarray) -> Tuple[List[float], List[Dict]]:
        """
        Simulate trading with proper position management.

        Args:
            open_price: Open prices (used for entries)
            close: Close prices (used for exits and trailing stop)
            timestamp: Timestamps
            can_enter: Entry condition array
            atr_14: ATR values for trailing stop

        Returns:
            Tuple of (equity_curve, trades)
        """
        equity = self.initial_capital
        position_size = 0.0
        entry_price = 0.0
        trail_stop = None

        trades = []

        entry_signal_pending = False
        pending_atr = None

        # Start after SMA warmup period (like TradingView)
        # But check conditions from (warmup - 1) to allow signal at warmup-1 → entry at warmup
        warmup_period = self.sma_length
        start_idx = max(warmup_period - 1, 1)

        print(f"   Skipping first {warmup_period} bars for indicator warmup")

        # Initialize equity curve with warmup period
        equity_curve = [equity] * warmup_period

        for i in range(start_idx, len(close)):
            current_open = open_price[i]
            current_close = close[i]
            current_time = timestamp[i]

            # Execute pending entry from previous bar (only after warmup)
            if entry_signal_pending and position_size == 0 and i >= warmup_period:
                # Enter at OPEN of current bar (matching TradingView)
                position_value = equity * self.leverage
                position_size = position_value / current_open

                # Round to 1 decimal place like TradingView
                position_size = round(position_size, 1)

                entry_price = current_open
                trail_stop = current_open - (pending_atr * self.trail_atr_mult)

                trades.append({
                    'trade_num': len([t for t in trades if 'pnl' in t]) + 1,
                    'entry_time': current_time,
                    'entry_price': current_open,
                    'position_size': position_size,
                    'position_value': position_value,
                    'equity_before': equity,
                })

                entry_signal_pending = False
                pending_atr = None

            # Update trailing stop if in position (use close price)
            if position_size > 0 and not np.isnan(atr_14[i]):
                new_stop = current_close - (atr_14[i] * self.trail_atr_mult)

                if trail_stop is None or new_stop > trail_stop:
                    trail_stop = new_stop

                # Check exit (use close price)
                if current_close < trail_stop:
                    # Close position
                    # Commission is per contract: $0.25 on entry + $0.25 on exit
                    entry_commission = position_size * self.commission
                    exit_commission = position_size * self.commission
                    total_commission = entry_commission + exit_commission
                    pnl = (current_close - entry_price) * position_size - total_commission
                    equity += pnl

                    trades[-1]['exit_time'] = current_time
                    trades[-1]['exit_price'] = current_close
                    trades[-1]['pnl'] = pnl
                    trades[-1]['equity_after'] = equity
                    trades[-1]['return_pct'] = (pnl / (entry_price * position_size / self.leverage)) * 100

                    position_size = 0.0
                    trail_stop = None

            # Check entry conditions for NEXT bar
            if position_size == 0 and not entry_signal_pending and can_enter[i] and not np.isnan(atr_14[i]):
                # Signal to enter on next bar
                entry_signal_pending = True
                pending_atr = atr_14[i]

            # Update equity curve (only after warmup)
            if i >= warmup_period:
                if position_size > 0:
                    unrealized_pnl = (current_close - entry_price) * position_size
                    equity_curve.append(equity + unrealized_pnl)
                else:
                    equity_curve.append(equity)

        return equity_curve, trades

    def print_results(self, equity_curve: List[float], trades: List[Dict]):
        """Print backtest results"""
        print("\n" + "="*70)
        print("💰 BACKTEST RESULTS")
        print("="*70)

        final_equity = equity_curve[-1]
        total_return = (final_equity / self.initial_capital - 1) * 100

        print(f"\n💵 Capital:")
        print(f"   Initial: ${self.initial_capital:.2f}")
        print(f"   Final: ${final_equity:.2f}")
        print(f"   Total Return: {total_return:.2f}%")

        print(f"\n📊 Trades:")
        completed = [t for t in trades if 'pnl' in t]
        open_trades = [t for t in trades if 'pnl' not in t]

        print(f"   Total: {len(trades)}")
        print(f"   Completed: {len(completed)}")
        print(f"   Open: {len(open_trades)}")

        if completed:
            wins = [t for t in completed if t['pnl'] > 0]
            losses = [t for t in completed if t['pnl'] <= 0]

            print(f"\n📈 Performance:")
            print(f"   Wins: {len(wins)}")
            print(f"   Losses: {len(losses)}")
            if len(completed) > 0:
                print(f"   Win Rate: {len(wins)/len(completed)*100:.2f}%")

            if wins:
                print(f"   Avg Win: ${np.mean([t['pnl'] for t in wins]):.2f}")
                print(f"   Max Win: ${max([t['pnl'] for t in wins]):.2f}")

            if losses:
                print(f"   Avg Loss: ${np.mean([t['pnl'] for t in losses]):.2f}")
                print(f"   Max Loss: ${min([t['pnl'] for t in losses]):.2f}")

            # Show first 5 trades
            print(f"\n📝 First 5 Completed Trades:")
            for trade in completed[:5]:
                print(f"   #{trade['trade_num']}: {trade['entry_time']} Entry ${trade['entry_price']:.2f} → "
                      f"{trade['exit_time']} Exit ${trade['exit_price']:.2f} | P&L: ${trade['pnl']:.2f} ({trade['return_pct']:.2f}%)")

        # Drawdown
        peak = equity_curve[0]
        max_dd = 0
        for eq in equity_curve:
            if eq > peak:
                peak = eq
            dd = (peak - eq) / peak * 100
            if dd > max_dd:
                max_dd = dd

        print(f"\n⚠️  Risk:")
        print(f"   Max Drawdown: {max_dd:.2f}%")
        print(f"   Leverage: {self.leverage}x")

        print("="*70)

        return completed
