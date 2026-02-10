#!/usr/bin/env python3
"""
Analyze 3 ST Trailing strategy performance across different time periods.

This script runs the backtest on different time windows to show that
the strategy generates trades consistently across all periods.
"""

from datetime import datetime

import polars as pl

from capital_backtesting import BacktestConfig, BacktestEngine, calculate_metrics, print_metrics
from capital_backtesting.data import DataLoader
from capital_backtesting.strategies import Strategy3STTrailing


def run_period_analysis(df: pl.DataFrame, period_name: str, start_date: str, end_date: str):
    """Run backtest for a specific period."""
    print(f"\n{'='*80}")
    print(f"📅 Period: {period_name} ({start_date} to {end_date})")
    print("=" * 80)

    # Filter data
    df_period = df.filter(
        (pl.col("timestamp") >= datetime.fromisoformat(start_date))
        & (pl.col("timestamp") <= datetime.fromisoformat(end_date))
    )

    print(f"Data: {len(df_period):,} candles")

    # Configure backtest
    config = BacktestConfig(
        initial_capital=1000.0,
        leverage=20.0,
        commission=0.25,
    )

    # Run backtest
    strategy = Strategy3STTrailing(config)
    engine = BacktestEngine(strategy)
    result = engine.run(df_period)

    # Calculate metrics
    metrics = calculate_metrics(result)

    if metrics:
        print(f"\n📊 Results:")
        print(f"  Trades: {len(result.completed_trades)}")
        print(f"  Final Equity: ${metrics.final_equity:.2f}")
        print(f"  Total Return: {metrics.total_return_pct:.2f}%")
        print(f"  Win Rate: {metrics.win_rate:.1f}%")
        print(f"  Profit Factor: {metrics.profit_factor:.2f}")
        print(f"  Max Drawdown: {metrics.max_drawdown_pct:.2f}%")
        print(f"  Sharpe Ratio: {metrics.sharpe_ratio:.2f}")
    else:
        print("  No trades executed in this period")

    return len(result.completed_trades), metrics


def main():
    """Analyze strategy across different periods."""
    print("📦 Loading full dataset...")
    loader = DataLoader(data_dir="data")
    df = loader.load_parquet(pattern="xauusd_1min_*.parquet")

    print(f"Full dataset: {len(df):,} candles")
    print(f"Date range: {df['timestamp'].min()} to {df['timestamp'].max()}")

    # Define periods to test
    periods = [
        ("Q3 2024", "2024-07-01", "2024-09-30"),
        ("Q4 2024", "2024-10-01", "2024-12-31"),
        ("Q1 2025", "2025-01-01", "2025-03-31"),
        ("Q2 2025", "2025-04-01", "2025-06-30"),
        ("Q3 2025", "2025-07-01", "2025-09-30"),
        ("Q4 2025", "2025-10-01", "2025-12-31"),
        ("Jan 2026", "2026-01-01", "2026-01-31"),
        ("Full Dataset", "2024-06-25", "2026-02-04"),
    ]

    # Run analysis for each period
    results = []
    for period_name, start_date, end_date in periods:
        try:
            trade_count, metrics = run_period_analysis(df, period_name, start_date, end_date)
            if metrics:
                results.append(
                    {
                        "period": period_name,
                        "trades": trade_count,
                        "return": metrics.total_return_pct,
                        "win_rate": metrics.win_rate,
                        "profit_factor": metrics.profit_factor,
                    }
                )
        except Exception as e:
            print(f"  Error: {e}")

    # Summary table
    print(f"\n{'='*80}")
    print("📊 SUMMARY ACROSS ALL PERIODS")
    print("=" * 80)
    print(f"{'Period':<15} {'Trades':>8} {'Return':>10} {'Win Rate':>10} {'PF':>6}")
    print("-" * 80)
    for r in results:
        print(
            f"{r['period']:<15} {r['trades']:>8} {r['return']:>9.1f}% {r['win_rate']:>9.1f}% {r['profit_factor']:>6.2f}"
        )
    print("=" * 80)

    # Overall statistics
    total_trades = sum(r["trades"] for r in results[:-1])  # Exclude full dataset
    avg_return = sum(r["return"] for r in results[:-1]) / len(results[:-1])
    avg_win_rate = sum(r["win_rate"] for r in results[:-1]) / len(results[:-1])

    print(f"\nQuarterly Averages (excluding full dataset):")
    print(f"  Avg trades per period: {total_trades / len(results[:-1]):.0f}")
    print(f"  Avg return: {avg_return:.1f}%")
    print(f"  Avg win rate: {avg_win_rate:.1f}%")


if __name__ == "__main__":
    main()
