#!/usr/bin/env python3
"""
Simple backtest example using the refactored modular package.

This demonstrates the clean new API for running backtests with the
capital_backtesting package.
"""

from capital_backtesting import (
    BacktestConfig,
    BacktestEngine,
    calculate_metrics,
    plot_equity_curve,
    plot_trade_distribution,
    print_metrics,
)
from capital_backtesting.data import DataLoader
from capital_backtesting.strategies import Strategy45sV2


def main():
    """Run a simple backtest."""
    # Load data
    print("📦 Loading data...")
    loader = DataLoader(data_dir="data")
    df = loader.load_parquet(pattern="xauusd_1min_*.parquet")

    # Configure backtest
    config = BacktestConfig(
        initial_capital=800.12,
        leverage=1.0,
        commission=0.25,
        start_date="2026-01-19",
    )

    # Create strategy
    print("\n🎯 Initializing strategy...")
    strategy = Strategy45sV2(config, sma_length=200, trail_atr_period=24, trail_atr_mult=12, use_break_even=True)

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

    # Plot results
    if result.completed_trades:
        print("\n📊 Generating plots...")
        plot_equity_curve(result, title="45s Supertrend Strategy - Equity Curve")
        plot_trade_distribution(result)


if __name__ == "__main__":
    main()
