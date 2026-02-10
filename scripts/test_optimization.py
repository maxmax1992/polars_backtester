#!/usr/bin/env python3
"""
Quick test of optimization system with minimal trials.
"""

from capital_backtesting import BacktestConfig
from capital_backtesting.data import DataLoader
from capital_backtesting.optimization import OptunaConfig, ParameterRange, StrategyOptimizer
from capital_backtesting.optimization.config import maximize_return
from capital_backtesting.strategies import Strategy3STTrailing


def main():
    """Test optimization with 2 trials."""
    print("🧪 Testing optimization system with 2 trials...\n")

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
        ParameterRange(name="sma_length", min_value=150, max_value=250, param_type="int"),
        ParameterRange(name="trail_atr_mult", min_value=10.0, max_value=15.0, param_type="float", step=0.5),
    ]

    # Short optimization
    optuna_config = OptunaConfig(
        n_trials=2,
        train_start_date="2025-06-01",
        train_end_date="2025-06-30",
        test_start_date="2025-07-01",
        test_end_date="2025-07-31",
        objective_metric=maximize_return,
        sampler="random",
        n_jobs=1,
        study_name="test_optimization",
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
    print("\n✅ Test successful!")
    print(f"   Best params: {result.best_params}")
    print(f"   Best score: {result.best_score:.2f}")
    print(f"   Train return: {result.train_metrics.total_return_pct:.2f}%")
    test_return_str = f"{result.test_metrics.total_return_pct:.2f}%" if result.test_metrics else "N/A"
    print(f"   Test return: {test_return_str}")


if __name__ == "__main__":
    main()
