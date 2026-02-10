#!/usr/bin/env python3
"""
Walk-forward optimization for 3 ST Trailing strategy.

This approach tests robustness by:
1. Splitting data into multiple windows
2. Training on each window
3. Testing on the next window
4. Only keeping parameters that work consistently across ALL windows
"""

import click
import polars as pl
from datetime import timedelta
from pathlib import Path

from capital_backtesting import BacktestConfig, BacktestEngine, calculate_metrics
from capital_backtesting.data import DataLoader
from capital_backtesting.optimization import OptunaConfig, ParameterRange, StrategyOptimizer
from capital_backtesting.strategies import Strategy3STTrailing


def maximize_sharpe(metrics):
    """Simple objective: maximize Sharpe ratio."""
    from capital_backtesting.optimization.config import PerformanceMetrics
    if metrics.total_trades < 30:
        return float('-inf')
    return metrics.sharpe_ratio


@click.command()
@click.option("--n-windows", default=4, help="Number of walk-forward windows")
@click.option("--n-trials", default=500, help="Trials per window")
@click.option("--train-ratio", default=0.7, help="Train/test ratio per window")
def main(n_windows: int, n_trials: int, train_ratio: float):
    """Run walk-forward optimization."""
    print("📦 Loading data...")
    loader = DataLoader(data_dir="data")
    df = loader.load_parquet(pattern="xauusd_1min_*.parquet")
    print(f"   Loaded {len(df):,} candles")

    min_date = df['timestamp'].min()
    max_date = df['timestamp'].max()
    total_days = (max_date - min_date).days

    print(f"\n📊 Walk-Forward Setup:")
    print(f"   Total period: {min_date.date()} to {max_date.date()} ({total_days} days)")
    print(f"   Windows: {n_windows}")
    print(f"   Train/Test ratio per window: {train_ratio:.0%}/{1-train_ratio:.0%}")

    # Calculate window size
    window_days = total_days // n_windows
    train_days_per_window = int(window_days * train_ratio)
    test_days_per_window = window_days - train_days_per_window

    print(f"   Window size: {window_days} days ({train_days_per_window} train / {test_days_per_window} test)")

    backtest_config = BacktestConfig(
        initial_capital=1000.0,
        leverage=20.0,
        commission=0.25,
    )

    # Same parameter ranges as optimize_3st_trailing.py
    parameters = [
        # SMA length
        ParameterRange(name="sma_length", min_value=20, max_value=300, param_type="int", step=10),
        # Supertrend 1
        ParameterRange(name="st1_period", min_value=1, max_value=10, param_type="int"),
        ParameterRange(name="st1_factor", min_value=1, max_value=20, param_type="float", step=0.5),
        # Supertrend 2
        ParameterRange(name="st2_period", min_value=1, max_value=20, param_type="int"),
        ParameterRange(name="st2_factor", min_value=1, max_value=30, param_type="float", step=0.5),
        # Supertrend 3
        ParameterRange(name="st3_period", min_value=1, max_value=35, param_type="int"),
        ParameterRange(name="st3_factor", min_value=1, max_value=30, param_type="float", step=0.5),
        # Trailing stop
        ParameterRange(name="trail_atr_period", min_value=5, max_value=45, param_type="int"),
        ParameterRange(name="trail_atr_mult", min_value=2.0, max_value=30, param_type="float", step=0.5),
    ]

    window_results = []

    # Walk forward through windows
    for window_idx in range(n_windows):
        print(f"\n{'='*80}")
        print(f"🔄 WINDOW {window_idx + 1}/{n_windows}")
        print(f"{'='*80}")

        # Calculate dates for this window
        window_start = min_date + timedelta(days=window_idx * window_days)
        window_end = min_date + timedelta(days=(window_idx + 1) * window_days)
        if window_idx == n_windows - 1:
            window_end = max_date

        train_start = window_start
        train_end = window_start + timedelta(days=train_days_per_window)
        test_start = train_end
        test_end = window_end

        print(f"\n📅 Window dates:")
        print(f"   Train: {train_start.date()} to {train_end.date()}")
        print(f"   Test:  {test_start.date()} to {test_end.date()}")

        # Optimize on this window
        optuna_config = OptunaConfig(
            n_trials=n_trials,
            train_start_date=str(train_start.date()),
            train_end_date=str(train_end.date()),
            test_start_date=str(test_start.date()),
            test_end_date=str(test_end.date()),
            objective_metric=maximize_sharpe,
            use_time_series_cv=True,
            cv_n_splits=3,
            sampler="tpe",
            n_jobs=1,
            study_name=f"3st_wf_window{window_idx}",
        )

        optimizer = StrategyOptimizer(
            strategy_class=Strategy3STTrailing,
            parameters=parameters,
            backtest_config=backtest_config,
        )

        result = optimizer.optimize(df, optuna_config)

        print(f"\n📈 Window {window_idx + 1} Results:")
        print(f"   Train Return: {result.train_metrics.total_return_pct:>8.2f}%")
        print(f"   Test Return:  {result.test_metrics.total_return_pct:>8.2f}%")
        print(f"   Train Sharpe: {result.train_metrics.sharpe_ratio:>8.2f}")
        print(f"   Test Sharpe:  {result.test_metrics.sharpe_ratio:>8.2f}")

        window_results.append({
            'window': window_idx + 1,
            'params': result.best_params,
            'train_return': result.train_metrics.total_return_pct,
            'test_return': result.test_metrics.total_return_pct,
            'train_sharpe': result.train_metrics.sharpe_ratio,
            'test_sharpe': result.test_metrics.sharpe_ratio,
            'test_trades': result.test_metrics.total_trades,
        })

    # Analyze consistency across windows
    print(f"\n{'='*80}")
    print("📊 WALK-FORWARD ANALYSIS SUMMARY")
    print(f"{'='*80}\n")

    print("Window | Train Return | Test Return | Test Sharpe | Test Trades")
    print("-" * 65)
    for r in window_results:
        print(f"  {r['window']:2}   | {r['train_return']:>11.1f}% | {r['test_return']:>10.1f}% | {r['test_sharpe']:>10.2f} | {r['test_trades']:>10}")

    # Calculate consistency metrics
    test_returns = [r['test_return'] for r in window_results]
    test_sharpes = [r['test_sharpe'] for r in window_results]

    avg_test_return = sum(test_returns) / len(test_returns)
    avg_test_sharpe = sum(test_sharpes) / len(test_sharpes)

    # Standard deviation (consistency measure)
    import statistics
    std_return = statistics.stdev(test_returns) if len(test_returns) > 1 else 0
    std_sharpe = statistics.stdev(test_sharpes) if len(test_sharpes) > 1 else 0

    print(f"\n📊 Consistency Analysis:")
    print(f"   Avg Test Return:     {avg_test_return:>8.2f}% (±{std_return:.2f}%)")
    print(f"   Avg Test Sharpe:     {avg_test_sharpe:>8.2f} (±{std_sharpe:.2f})")
    print(f"   Return Consistency:  {'✅ Good' if std_return < avg_test_return * 0.5 else '⚠️  High variance'}")
    print(f"   Sharpe Consistency:  {'✅ Good' if std_sharpe < avg_test_sharpe * 0.5 else '⚠️  High variance'}")

    # Check if all windows were profitable
    positive_windows = sum(1 for r in test_returns if r > 0)
    print(f"\n   Positive windows: {positive_windows}/{n_windows}")

    if positive_windows == n_windows:
        print("   ✅ Strategy profitable in ALL windows!")
    elif positive_windows >= n_windows * 0.75:
        print(f"   ⚠️  Strategy profitable in {positive_windows}/{n_windows} windows")
    else:
        print(f"   ❌ Strategy profitable in only {positive_windows}/{n_windows} windows")

    # Find most stable parameter values across windows
    print(f"\n📋 Parameter Stability:")
    param_names = list(window_results[0]['params'].keys())

    for param in param_names:
        values = [r['params'][param] for r in window_results]
        avg_val = sum(values) / len(values)
        if isinstance(values[0], int):
            std_val = statistics.stdev(values) if len(values) > 1 else 0
            print(f"   {param:20} = {avg_val:>7.1f} (±{std_val:>5.1f})")
        else:
            std_val = statistics.stdev(values) if len(values) > 1 else 0
            print(f"   {param:20} = {avg_val:>7.2f} (±{std_val:>5.2f})")

    print(f"\n{'='*80}")
    print("\n💡 Interpretation:")
    print("   - Low parameter variance = robust parameters across regimes")
    print("   - High variance = strategy highly sensitive to market conditions")
    print("   - All positive windows = good generalization")
    print("\n📝 Recommendation:")
    if positive_windows == n_windows and std_return < avg_test_return * 0.5:
        print("   ✅ Strategy shows good robustness. Consider using average parameters.")
    elif positive_windows >= n_windows * 0.75:
        print("   ⚠️  Moderate robustness. Consider ensemble or regime detection.")
    else:
        print("   ❌ Poor robustness. Strategy likely overfit. Simplify or reconsider.")


if __name__ == "__main__":
    main()
