#!/usr/bin/env python3
"""
Validate Python strategy implementation against TradingView results.
Compares trades, P&L, and final equity.
"""

import polars as pl
import pandas as pd
from pathlib import Path
from datetime import datetime
from strategy_45s import Strategy45s


def load_tradingview_results(csv_path: str) -> pd.DataFrame:
    """Load TradingView trade results from CSV"""
    df = pd.read_csv(csv_path)

    # Clean up column names (remove BOM)
    df.columns = df.columns.str.replace('﻿', '')

    # Parse dates
    df['Date and time'] = pd.to_datetime(df['Date and time'])

    # Separate entries and exits
    entries = df[df['Type'] == 'Entry long'].copy()
    exits = df[df['Type'] == 'Exit long'].copy()

    # Match entries with exits
    trades = []
    for _, exit_row in exits.iterrows():
        trade_num = exit_row['Trade #']
        entry_row = entries[entries['Trade #'] == trade_num].iloc[0]

        trades.append({
            'trade_num': int(trade_num),
            'entry_time': entry_row['Date and time'],
            'entry_price': entry_row['Price USD'],
            'exit_time': exit_row['Date and time'],
            'exit_price': exit_row['Price USD'],
            'position_size': exit_row['Position size (qty)'],
            'position_value': exit_row['Position size (value)'],
            'pnl': exit_row['Net P&L USD'],
            'pnl_pct': exit_row['Net P&L %'],
            'cumulative_pnl': exit_row['Cumulative P&L USD'],
            'cumulative_pct': exit_row['Cumulative P&L %'],
        })

    return pd.DataFrame(trades)


def compare_trades(tv_trades: pd.DataFrame, py_trades: list) -> None:
    """Compare TradingView trades with Python implementation"""
    print("\n" + "="*70)
    print("📊 TRADE COMPARISON")
    print("="*70)

    print(f"\n🔢 Trade Count:")
    print(f"   TradingView: {len(tv_trades)} trades")
    print(f"   Python: {len(py_trades)} trades")

    if len(tv_trades) != len(py_trades):
        print(f"   ⚠️  MISMATCH: Different number of trades!")
        print(f"   Analyzing first {min(len(tv_trades), len(py_trades))} trades...")

    # Compare first few trades in detail
    print(f"\n🔍 First 5 Trades Comparison:")
    print("-" * 70)

    n_compare = min(5, len(tv_trades), len(py_trades))

    for i in range(n_compare):
        tv = tv_trades.iloc[i]
        py = py_trades[i]

        print(f"\nTrade #{i+1}:")
        print(f"  Entry Time:")
        print(f"    TV: {tv['entry_time']}")
        print(f"    Py: {py['entry_time']}")
        print(f"    Match: {'✅' if abs((tv['entry_time'] - py['entry_time']).total_seconds()) < 120 else '❌'}")

        print(f"  Entry Price:")
        print(f"    TV: ${tv['entry_price']:.2f}")
        print(f"    Py: ${py['entry_price']:.2f}")
        price_diff = abs(tv['entry_price'] - py['entry_price'])
        print(f"    Diff: ${price_diff:.2f} {'✅' if price_diff < 1.0 else '❌'}")

        print(f"  Exit Time:")
        print(f"    TV: {tv['exit_time']}")
        print(f"    Py: {py['exit_time']}")
        print(f"    Match: {'✅' if abs((tv['exit_time'] - py['exit_time']).total_seconds()) < 120 else '❌'}")

        print(f"  Exit Price:")
        print(f"    TV: ${tv['exit_price']:.2f}")
        print(f"    Py: ${py['exit_price']:.2f}")
        price_diff = abs(tv['exit_price'] - py['exit_price'])
        print(f"    Diff: ${price_diff:.2f} {'✅' if price_diff < 1.0 else '❌'}")

        print(f"  P&L:")
        print(f"    TV: ${tv['pnl']:.2f}")
        print(f"    Py: ${py['pnl']:.2f}")
        pnl_diff = abs(tv['pnl'] - py['pnl'])
        print(f"    Diff: ${pnl_diff:.2f} {'✅' if pnl_diff < 10.0 else '❌'}")

    # Summary statistics
    print(f"\n📊 Summary Statistics:")
    print("-" * 70)

    tv_final = tv_trades.iloc[-1]['cumulative_pnl'] if len(tv_trades) > 0 else 0
    py_final = sum(t['pnl'] for t in py_trades if 'pnl' in t)

    print(f"  Final Cumulative P&L:")
    print(f"    TradingView: ${tv_final:.2f}")
    print(f"    Python: ${py_final:.2f}")
    print(f"    Difference: ${abs(tv_final - py_final):.2f}")

    tv_return = tv_trades.iloc[-1]['cumulative_pct'] if len(tv_trades) > 0 else 0
    py_return = (py_final / 798.12) * 100

    print(f"  Total Return:")
    print(f"    TradingView: {tv_return:.2f}%")
    print(f"    Python: {py_return:.2f}%")
    print(f"    Difference: {abs(tv_return - py_return):.2f}%")

    print("="*70)


def main():
    print("="*70)
    print("🔬 STRATEGY VALIDATION")
    print("="*70)

    # Load TradingView results
    print("\n📂 Loading TradingView results...")
    tv_csv = Path(__file__).parent / "tests" / "GOLD Current Running Data Feb 4 2026.csv"
    tv_trades = load_tradingview_results(str(tv_csv))
    print(f"   Loaded {len(tv_trades)} TradingView trades")
    print(f"   Date range: {tv_trades['entry_time'].min()} to {tv_trades['exit_time'].max()}")
    print(f"   Final P&L: ${tv_trades.iloc[-1]['cumulative_pnl']:.2f} ({tv_trades.iloc[-1]['cumulative_pct']:.2f}%)")

    # Load market data
    print("\n📂 Loading market data...")

    # Try to find parquet file
    import glob
    parquet_files = glob.glob(str(Path(__file__).parent / "data" / "xauusd_1min_*.parquet"))

    if not parquet_files:
        print("❌ No parquet data files found!")
        print("   Looking for: xauusd_1min_*.parquet")
        return

    parquet_file = parquet_files[0]
    print(f"   Loading from: {Path(parquet_file).name}")

    df = pl.read_parquet(parquet_file)
    print(f"   Loaded {len(df):,} candles")

    # Ensure timestamp column is datetime
    if df['timestamp'].dtype != pl.Datetime:
        df = df.with_columns([
            pl.col('timestamp').cast(pl.Datetime)
        ])

    # Run Python backtest
    print("\n🐍 Running Python backtest...")
    strategy = Strategy45s(
        initial_capital=798.12,
        leverage=20.0,
        commission=0.25
    )

    # Use the same start date as first TradingView trade
    start_date = tv_trades['entry_time'].min().strftime('%Y-%m-%d')
    equity_curve, py_trades = strategy.run_backtest(df, start_date=start_date)

    # Print results
    completed_trades = strategy.print_results(equity_curve, py_trades)

    # Compare with TradingView
    compare_trades(tv_trades, completed_trades)


if __name__ == "__main__":
    main()
