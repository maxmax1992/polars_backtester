#!/usr/bin/env python3
"""
Optimize 3 ST Trailing strategy parameters using Optuna.

This script performs hyperparameter optimization on the strategy
using a train/test split to avoid overfitting.
"""

import optuna

from capital_backtesting import BacktestConfig
from capital_backtesting.data import DataLoader
from capital_backtesting.optimization import OptunaConfig, ParameterRange, StrategyOptimizer
from capital_backtesting.optimization.config import maximize_return, minimize_drawdown, maximize_profit_factor, maximize_sharpe
from capital_backtesting.strategies import Strategy3STTrailing
from capital_backtesting.utils import save_optimization_result


def main():
    """Run optimization."""
    # Load data
    print("📦 Loading data...")
    loader = DataLoader(data_dir="data")
    df = loader.load_parquet(pattern="xauusd_1min_*.parquet")
    print(f"   Loaded {len(df):,} candles")

    # Calculate 80/20 split on full dataset
    from datetime import timedelta
    min_date = df['timestamp'].min()
    max_date = df['timestamp'].max()
    total_days = (max_date - min_date).days
    train_days = int(total_days * 0.8)
    train_end_date = min_date + timedelta(days=train_days)

    print(f"   Date range: {min_date.date()} to {max_date.date()} ({total_days} days)")
    print(f"   80/20 split: Train={train_days}d, Test={total_days-train_days}d")

    # Backtest configuration (fixed across all trials)
    backtest_config = BacktestConfig(
        initial_capital=1000.0,
        leverage=20.0,
        commission=0.25,
    )

    # Define parameter ranges to optimize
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

    # Optimization configuration
    # Note: 3-fold time-series CV is enabled by default
    # Uses 80% of data for training (with CV), 20% for held-out test
    optuna_config = OptunaConfig(
        n_trials=5000,  # Reduced from 1200 to prevent overfitting
        train_start_date=str(min_date.date()),
        train_end_date=str(train_end_date.date()),
        test_start_date=str(train_end_date.date()),
        test_end_date=str(max_date.date()),
        # Multi-objective: maximize return AND minimize drawdown
        objective_metrics=[
            # maximize_return,      # Objective 1: Maximize return %
            # minimize_drawdown,    # Objective 2: Minimize max drawdown (returns 1 - DD%)
            maximize_profit_factor,
            maximize_sharpe
        ],
        sampler="tpe",  # Tree-structured Parzen Estimator
        n_jobs=1,  # Sequential execution for stability
        study_name="3st_trailing_multi_objective",
    )

    # Create optimizer
    optimizer = StrategyOptimizer(
        strategy_class=Strategy3STTrailing,
        parameters=parameters,
        backtest_config=backtest_config,
    )

    # Print configuration
    optimizer.print_parameter_ranges()

    # Run optimization
    result = optimizer.optimize(df, optuna_config)

    # Print results
    print("\n" + "=" * 80)
    print("📊 OPTIMIZATION RESULTS (MULTI-OBJECTIVE)")
    print("=" * 80)

    # Show Pareto front if multi-objective
    if optuna_config.is_multi_objective():
        pareto_trials = [t for t in result.study.best_trials]
        print(f"\n🎯 Found {len(pareto_trials)} Pareto-optimal solutions:")
        print("\n   Trial | Return %  | Drawdown % | Score")
        print("   " + "-" * 46)
        for trial in pareto_trials[:10]:  # Show top 10
            obj1 = trial.values[0]  # Return %
            obj2 = trial.values[1]  # 1 - DD% (so original DD = 1 - obj2)
            dd_pct = (1 - obj2) * 100
            print(f"   {trial.number:5} | {obj1:8.2f}% | {dd_pct:9.2f}% | {trial.number}")
        print()

    print("\n🏆 Best Parameters (Selected Solution):")
    for param, value in result.best_params.items():
        print(f"   {param:20} = {value}")

    print("\n📈 Training Performance:")
    print(f"   Return:        {result.train_metrics.total_return_pct:>8.2f}%")
    print(f"   Trades:        {result.train_metrics.total_trades:>8}")
    print(f"   Win Rate:      {result.train_metrics.win_rate:>8.1f}%")
    print(f"   Profit Factor: {result.train_metrics.profit_factor:>8.2f}")
    print(f"   Sharpe Ratio:  {result.train_metrics.sharpe_ratio:>8.2f}")
    print(f"   Max Drawdown:  {result.train_metrics.max_drawdown_pct:>8.2f}%")

    if result.test_metrics:
        print("\n📊 Test Performance (Out-of-Sample):")
        print(f"   Return:        {result.test_metrics.total_return_pct:>8.2f}%")
        print(f"   Trades:        {result.test_metrics.total_trades:>8}")
        print(f"   Win Rate:      {result.test_metrics.win_rate:>8.1f}%")
        print(f"   Profit Factor: {result.test_metrics.profit_factor:>8.2f}")
        print(f"   Sharpe Ratio:  {result.test_metrics.sharpe_ratio:>8.2f}")
        print(f"   Max Drawdown:  {result.test_metrics.max_drawdown_pct:>8.2f}%")

        # Check for overfitting
        train_return = result.train_metrics.total_return_pct
        test_return = result.test_metrics.total_return_pct
        degradation = ((train_return - test_return) / train_return * 100) if train_return != 0 else 0

        print("\n⚠️  Overfitting Check:")
        print(f"   Performance degradation: {degradation:.1f}%")
        if degradation > 50:
            print("   ❌ WARNING: Significant overfitting detected!")
        elif degradation > 25:
            print("   ⚠️  Moderate overfitting detected")
        else:
            print("   ✅ Generalization looks good")

    print("\n" + "=" * 80)

    # Show study statistics
    print("\n📊 Study Statistics:")
    print(f"   Total trials: {len(result.study.trials)}")
    print(f"   Complete:     {len([t for t in result.study.trials if t.state == optuna.trial.TrialState.COMPLETE])}")
    print(f"   Pruned:       {len([t for t in result.study.trials if t.state == optuna.trial.TrialState.PRUNED])}")
    print(f"   Failed:       {len([t for t in result.study.trials if t.state == optuna.trial.TrialState.FAIL])}")

    # Save best parameters with timestamp
    timestamped_file, latest_file = save_optimization_result(
        best_params=result.best_params,
        train_metrics=result.train_metrics,
        test_metrics=result.test_metrics,
        n_trials=optuna_config.n_trials,
        cv_folds=optuna_config.cv_n_splits,
    )

    print("\n💾 Results saved:")
    print(f"   Timestamped: {timestamped_file}")
    print(f"   Latest:      {latest_file}")
    print("   Use these in run_3st_trailing.py for visualization")


if __name__ == "__main__":
    main()
