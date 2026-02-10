#!/usr/bin/env python3
"""
Test time-series cross-validation optimization.
"""

from capital_backtesting import BacktestConfig, OptunaConfig, ParameterRange, StrategyOptimizer
from capital_backtesting.data import DataLoader
from capital_backtesting.optimization.config import maximize_return
from capital_backtesting.strategies import Strategy3STTrailing


def main():
    """Test CV optimization with 2 trials."""
    print("🧪 Testing Time-Series CV Optimization\n")

    # Load data
    loader = DataLoader(data_dir="data")
    df = loader.load_parquet(pattern="xauusd_1min_*.parquet")

    # Backtest config
    backtest_config = BacktestConfig(
        initial_capital=1000.0,
        leverage=20.0,
        commission=0.25,
    )

    # Test with just 2 parameters
    parameters = [
        ParameterRange("sma_length", 150, 250, "int"),
        ParameterRange("trail_atr_mult", 10.0, 15.0, "float", step=0.5),
    ]

    # CV optimization config
    optuna_config = OptunaConfig(
        n_trials=2,
        train_start_date="2025-04-01",
        train_end_date="2025-09-30",  # 6 months
        test_start_date="2025-10-01",
        test_end_date="2025-12-31",
        objective_metric=maximize_return,
        use_time_series_cv=True,  # Enable CV
        cv_n_splits=3,  # 3 folds
        cv_test_size_days=30,  # 30 days per fold
        cv_aggregation="mean",  # Average across folds
        sampler="random",
        study_name="test_cv",
    )

    # Create and run optimizer
    optimizer = StrategyOptimizer(
        strategy_class=Strategy3STTrailing,
        parameters=parameters,
        backtest_config=backtest_config,
    )

    optimizer.print_parameter_ranges()
    result = optimizer.optimize(df, optuna_config)

    # Print results
    print("\n" + "=" * 80)
    print("📊 CV OPTIMIZATION RESULTS")
    print("=" * 80)
    print(f"\n✅ Test successful!")
    print(f"   Best params: {result.best_params}")
    print(f"   Best CV score: {result.best_score:.4f}")

    if result.cv_scores:
        print(f"\n📊 CV Fold Scores:")
        for i, score in enumerate(result.cv_scores, 1):
            print(f"   Fold {i}: {score:.4f}")
        print(f"   Mean: {sum(result.cv_scores) / len(result.cv_scores):.4f}")
        print(f"   Std:  {(sum((x - sum(result.cv_scores) / len(result.cv_scores)) ** 2 for x in result.cv_scores) / len(result.cv_scores)) ** 0.5:.4f}")

    print(f"\n📈 Full Training Period:")
    print(f"   Return: {result.train_metrics.total_return_pct:.2f}%")
    print(f"   Trades: {result.train_metrics.total_trades}")

    if result.test_metrics:
        print(f"\n📊 Hold-Out Test Period:")
        print(f"   Return: {result.test_metrics.total_return_pct:.2f}%")
        print(f"   Trades: {result.test_metrics.total_trades}")

    print("\n" + "=" * 80)


if __name__ == "__main__":
    main()
