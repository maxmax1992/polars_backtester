#!/usr/bin/env python3
"""
Multi-objective optimization: Maximize return AND minimize drawdown.

This demonstrates Optuna's multi-objective optimization to find parameter sets
that offer a good trade-off between return and risk (drawdown).
"""

from capital_backtesting import BacktestConfig, OptunaConfig, ParameterRange, StrategyOptimizer
from capital_backtesting.data import DataLoader
from capital_backtesting.optimization.config import maximize_return, minimize_drawdown
from capital_backtesting.strategies import Strategy3STTrailing


def main():
    """Run multi-objective optimization."""
    print("🎯 Multi-Objective Optimization")
    print("   Objective 1: Maximize Return")
    print("   Objective 2: Minimize Drawdown\n")

    # Load data
    print("📦 Loading data...")
    loader = DataLoader(data_dir="data")
    df = loader.load_parquet(pattern="xauusd_1min_*.parquet")

    # Backtest configuration
    backtest_config = BacktestConfig(
        initial_capital=1000.0,
        leverage=20.0,
        commission=0.25,
    )

    # Define parameter ranges (simplified for faster testing)
    parameters = [
        ParameterRange("sma_length", 150, 250, "int"),
        ParameterRange("st1_factor", 3.0, 8.0, "float", step=1.0),
        ParameterRange("trail_atr_mult", 8.0, 16.0, "float", step=2.0),
    ]

    # Multi-objective optimization configuration
    # Note: 3-fold time-series CV is enabled by default
    optuna_config = OptunaConfig(
        n_trials=10,  # Start with 10 trials
        train_start_date="2025-04-01",
        train_end_date="2025-09-30",
        test_start_date="2025-10-01",
        test_end_date="2025-12-31",
        # Multi-objective: specify list of objectives
        objective_metrics=[
            maximize_return,      # Objective 1: Maximize total return %
            minimize_drawdown,    # Objective 2: Minimize max drawdown
        ],
        sampler="tpe",
        n_jobs=1,
        study_name="multi_objective_3st",
    )

    # Create optimizer
    optimizer = StrategyOptimizer(
        strategy_class=Strategy3STTrailing,
        parameters=parameters,
        backtest_config=backtest_config,
    )

    optimizer.print_parameter_ranges()

    # Run optimization
    result = optimizer.optimize(df, optuna_config)

    # Print results
    print("\n" + "=" * 80)
    print("📊 MULTI-OBJECTIVE OPTIMIZATION RESULTS")
    print("=" * 80)

    print("\n🏆 Selected Solution (from Pareto front):")
    for param, value in result.best_params.items():
        print(f"   {param:20} = {value}")

    print("\n📈 Full Training Period Performance:")
    print(f"   Return:        {result.train_metrics.total_return_pct:>8.2f}%")
    print(f"   Max Drawdown:  {result.train_metrics.max_drawdown_pct:>8.2f}%")
    print(f"   Trades:        {result.train_metrics.total_trades:>8}")
    print(f"   Win Rate:      {result.train_metrics.win_rate:>8.1f}%")
    print(f"   Profit Factor: {result.train_metrics.profit_factor:>8.2f}")
    print(f"   Sharpe Ratio:  {result.train_metrics.sharpe_ratio:>8.2f}")

    if result.test_metrics:
        print("\n📊 Hold-Out Test Period Performance:")
        print(f"   Return:        {result.test_metrics.total_return_pct:>8.2f}%")
        print(f"   Max Drawdown:  {result.test_metrics.max_drawdown_pct:>8.2f}%")
        print(f"   Trades:        {result.test_metrics.total_trades:>8}")
        print(f"   Win Rate:      {result.test_metrics.win_rate:>8.1f}%")
        print(f"   Profit Factor: {result.test_metrics.profit_factor:>8.2f}")
        print(f"   Sharpe Ratio:  {result.test_metrics.sharpe_ratio:>8.2f}")

    # Show Pareto front
    print("\n📊 Pareto Front (Non-Dominated Solutions):")
    print("-" * 80)
    print(f"{'Trial':>6} {'Return %':>10} {'1-DD':>10} {'Params'}")
    print("-" * 80)

    pareto_trials = result.study.best_trials
    for trial in pareto_trials[:10]:  # Show top 10
        return_val = trial.values[0]
        dd_val = trial.values[1]
        params_str = f"sma={trial.params.get('sma_length', '?')}, factor={trial.params.get('st1_factor', '?'):.1f}, mult={trial.params.get('trail_atr_mult', '?'):.1f}"
        print(f"{trial.number:>6} {return_val:>10.2f} {dd_val:>10.4f} {params_str}")

    print("-" * 80)
    print(f"Total Pareto solutions: {len(pareto_trials)}")

    print("\n💡 Interpretation:")
    print("   - Each row is a non-dominated solution")
    print("   - Higher 'Return %' = better returns")
    print("   - Higher '1-DD' = lower drawdown (1.0 = 0% DD, 0.0 = 100% DD)")
    print("   - Trade-offs: Higher return often comes with higher drawdown")

    print("\n" + "=" * 80)


if __name__ == "__main__":
    main()
