#!/usr/bin/env python3
"""
Validation script for 3 ST Trailing strategy.

This script compares backtest results with TradingView exported trades
for a specific date range (Jan 19 - Feb 6, 2026) to validate the
implementation matches the PineScript version.

For running backtests across all data, use: scripts/run_3st_trailing.py
"""

from datetime import datetime

import polars as pl

from capital_backtesting import (
    BacktestConfig,
    BacktestEngine,
    calculate_metrics,
    print_metrics,
)
from capital_backtesting.data import DataLoader
from capital_backtesting.strategies import Strategy3STTrailing


def load_tradingview_trades(csv_path: str) -> pl.DataFrame:
    """Load TradingView exported trades."""
    df = pl.read_csv(csv_path)
    print(f"\n📊 TradingView trades: {len(df) // 2} trades")
    return df


def compare_trades(backtest_trades, tv_trades_df):
    """Compare backtest trades with TradingView trades."""
    print("\n🔍 Comparing trades...")

    # Convert to dict for easier access
    tv_trades = tv_trades_df.to_dicts()

    # Parse TradingView trades (they come in pairs: entry/exit)
    tv_trade_pairs = []
    for i in range(0, len(tv_trades), 2):
        if i + 1 < len(tv_trades):
            entry_row = tv_trades[i + 1]  # Entry comes second in the CSV
            exit_row = tv_trades[i]  # Exit comes first

            tv_trade_pairs.append({
                "entry_time": entry_row["Date and time"],
                "entry_price": float(entry_row["Price USD"]),
                "exit_time": exit_row["Date and time"],
                "exit_price": float(exit_row["Price USD"]),
                "pnl": float(exit_row["Net P&L USD"]),
            })

    print(f"TradingView: {len(tv_trade_pairs)} trades")
    print(f"Backtest: {len(backtest_trades)} trades")

    # Calculate statistics
    entry_price_diffs = []
    exit_price_diffs = []
    pnl_diffs = []
    pnl_pct_diffs = []

    for i in range(min(len(tv_trade_pairs), len(backtest_trades))):
        tv = tv_trade_pairs[i]
        bt = backtest_trades[i]

        entry_diff = abs(tv['entry_price'] - bt.entry_price)
        exit_diff = abs(tv['exit_price'] - bt.exit_price)
        pnl_diff = abs(tv['pnl'] - bt.pnl)
        pnl_pct_diff = (pnl_diff / abs(tv['pnl'])) * 100 if tv['pnl'] != 0 else 0

        entry_price_diffs.append(entry_diff)
        exit_price_diffs.append(exit_diff)
        pnl_diffs.append(pnl_diff)
        pnl_pct_diffs.append(pnl_pct_diff)

    # Print summary statistics
    print("\n📊 Accuracy Statistics:")
    print("=" * 60)
    print(f"Trades matched: {len(backtest_trades)}/{len(tv_trade_pairs)} ({len(backtest_trades)/len(tv_trade_pairs)*100:.1f}%)")
    print("\nEntry Price Accuracy:")
    print(f"  Avg difference: ${sum(entry_price_diffs)/len(entry_price_diffs):.2f}")
    print(f"  Max difference: ${max(entry_price_diffs):.2f}")
    print("\nExit Price Accuracy:")
    print(f"  Avg difference: ${sum(exit_price_diffs)/len(exit_price_diffs):.2f}")
    print(f"  Max difference: ${max(exit_price_diffs):.2f}")
    print("\nP&L Accuracy:")
    print(f"  Avg difference: ${sum(pnl_diffs)/len(pnl_diffs):.2f}")
    print(f"  Max difference: ${max(pnl_diffs):.2f}")
    print(f"  Avg % difference: {sum(pnl_pct_diffs)/len(pnl_pct_diffs):.2f}%")
    print(f"  Max % difference: {max(pnl_pct_diffs):.2f}%")
    print("=" * 60)

    # Show missing trades
    if len(tv_trade_pairs) > len(backtest_trades):
        print(f"\n⚠️  Missing {len(tv_trade_pairs) - len(backtest_trades)} trades:")
        for i in range(len(backtest_trades), len(tv_trade_pairs)):
            tv = tv_trade_pairs[i]
            print(f"  Trade {i + 1}: {tv['entry_time']} @ {tv['entry_price']:.2f}")

    # Optionally show detailed comparison
    show_detailed = False
    if show_detailed:
        print("\n📋 Detailed Trade Comparison:")
        for i in range(min(len(tv_trade_pairs), len(backtest_trades))):
            tv = tv_trade_pairs[i]
            bt = backtest_trades[i]

            print(f"\n--- Trade {i + 1} ---")
            print(f"TV Entry:  {tv['entry_time']} @ {tv['entry_price']:.2f}")
            print(f"BT Entry:  {bt.entry_time} @ {bt.entry_price:.2f}")
            print(f"TV Exit:   {tv['exit_time']} @ {tv['exit_price']:.2f}")
            print(f"BT Exit:   {bt.exit_time} @ {bt.exit_price:.2f}")
            print(f"TV P&L:    {tv['pnl']:.2f}")
            print(f"BT P&L:    {bt.pnl:.2f}")


def main():
    """Run backtest and compare with TradingView results."""
    # Load data
    print("📦 Loading data...")
    loader = DataLoader(data_dir="data")
    df = loader.load_parquet(pattern="xauusd_1min_*.parquet")

    # Filter to match TradingView date range
    # First trade starts 2026-01-19, last trade ends 2026-02-06
    df = df.filter(
        (pl.col("timestamp") >= datetime(2026, 1, 19)) &
        (pl.col("timestamp") <= datetime(2026, 2, 7))
    )
    print(f"Data range: {df['timestamp'].min()} to {df['timestamp'].max()}")
    print(f"Data rows: {len(df)}")

    # Configure backtest (match PineScript settings)
    config = BacktestConfig(
        initial_capital=798.12,
        leverage=20.0,  # Match PineScript leverage
        commission=0.25,
        start_date="2026-01-19",
    )

    # Create strategy with PineScript parameters
    print("\n🎯 Initializing 3 ST Trailing strategy...")
    strategy = Strategy3STTrailing(
        config,
        sma_length=200,
        st1_period=10,
        st1_factor=5.0,
        st2_period=20,
        st2_factor=10.0,
        st3_period=30,
        st3_factor=15.0,
        trail_atr_period=24,
        trail_atr_mult=12.0,
    )

    # Run backtest
    print("\n🚀 Running backtest...")
    engine = BacktestEngine(strategy)
    result = engine.run(df)

    # Calculate and print metrics
    print("\n📊 Calculating metrics...")
    metrics = calculate_metrics(result)

    if metrics:
        print_metrics(metrics, config)
    else:
        print("⚠️  No completed trades found")

    print(f"\n✅ Backtest complete! {len(result.completed_trades)} trades executed.")

    # Load and compare TradingView trades
    tv_trades = load_tradingview_trades("tests/GOLD Trailing Capitalcom Feb 2026.csv")
    compare_trades(result.completed_trades, tv_trades)


if __name__ == "__main__":
    main()
