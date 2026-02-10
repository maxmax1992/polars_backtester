#!/usr/bin/env python3
"""
Run backtest for 3 ST Trailing strategy.

This strategy uses:
- 3 Supertrend indicators for trend confirmation
- SMA 200 for trend filter
- ATR-based trailing stop from highest high
"""

import click

from capital_backtesting import (
    BacktestConfig,
    BacktestEngine,
    calculate_metrics,
    plot_equity_curve,
    plot_trade_distribution,
    print_metrics,
)
from capital_backtesting.data import DataLoader
from capital_backtesting.strategies import Strategy3STTrailing
from capital_backtesting.utils import load_optimization_result, list_optimization_runs


@click.command()
@click.option(
    "--params-file",
    type=str,
    default=None,
    help="Path to params file or timestamp (MM_HH_DD_YYYY). If not provided, uses latest.",
)
@click.option(
    "--leverage",
    type=float,
    default=20.0,
    help="Leverage to use for backtest (default: 20.0)",
)
@click.option(
    "--capital",
    type=float,
    default=1000.0,
    help="Initial capital (default: 1000.0)",
)
@click.option(
    "--list-runs",
    is_flag=True,
    help="List available optimization runs and exit",
)
@click.option(
    "--no-plot",
    is_flag=True,
    help="Skip plotting results",
)
@click.option(
    "--plot-logscale",
    is_flag=True,
    help="Use logarithmic scale for equity curve (better for exponential growth)",
)
def main(
    params_file: str | None,
    leverage: float,
    capital: float,
    list_runs: bool,
    no_plot: bool,
    plot_logscale: bool,
) -> None:
    """Run backtest for 3 ST Trailing strategy with optimized parameters."""
    if list_runs:
        runs = list_optimization_runs()
        if not runs:
            click.echo("No optimization runs found in optimization_runs/")
            return

        click.echo("Available optimization runs:\n")
        for run_file in runs:
            timestamp = run_file.stem.replace("best_params_3st_", "")
            try:
                data = load_optimization_result(run_file)
                train_ret = data.get("train_metrics", {}).get("return_pct", "N/A")
                test_ret = data.get("test_metrics", {}).get("return_pct", "N/A")
                click.echo(
                    f"  {timestamp:20} | Train: {train_ret:>8}% | Test: {test_ret:>8}%"
                )
            except Exception:
                click.echo(f"  {timestamp:20} | (error loading)")
        return

    click.echo("📦 Loading data...")
    loader = DataLoader(data_dir="data")
    df = loader.load_parquet(pattern="xauusd_1min_*.parquet")

    config = BacktestConfig(
        initial_capital=capital,
        leverage=leverage,
        commission=0.25,
    )

    try:
        if params_file:
            click.echo(f"\n📂 Loading parameters from: {params_file}")
        else:
            click.echo("\n📂 Loading latest optimized parameters...")

        result_data = load_optimization_result(params_file)
        params = result_data.get("best_params", result_data)

        if "timestamp" in result_data:
            click.echo(f"   Run timestamp: {result_data['timestamp']}")
            click.echo(f"   Trials: {result_data.get('n_trials', 'N/A')}")

        click.echo("   Using parameters:")
        for k, v in params.items():
            click.echo(f"      {k} = {v}")

    except FileNotFoundError as e:
        click.echo(f"\n⚠️  {e}")
        click.echo("   Using PineScript defaults instead")
        params = {
            "sma_length": 200,
            "st1_period": 10,
            "st1_factor": 5.0,
            "st2_period": 20,
            "st2_factor": 10.0,
            "st3_period": 30,
            "st3_factor": 15.0,
            "trail_atr_period": 24,
            "trail_atr_mult": 12.0,
        }

    click.echo("\n🎯 Initializing 3 ST Trailing strategy...")
    strategy = Strategy3STTrailing(config, **params)

    click.echo("\n🚀 Running backtest...")
    engine = BacktestEngine(strategy)
    result = engine.run(df)

    click.echo("\n📊 Calculating metrics...")
    metrics = calculate_metrics(result)

    if metrics:
        print_metrics(metrics, config)
    else:
        click.echo("⚠️  No completed trades found")

    click.echo(f"\n✅ Backtest complete! {len(result.completed_trades)} trades executed.")

    if result.completed_trades and not no_plot:
        click.echo("\n📊 Generating plots...")
        plot_equity_curve(
            result,
            title="3 ST Trailing Strategy - Equity Curve",
            logscale=plot_logscale,
        )
        plot_trade_distribution(result)


if __name__ == "__main__":
    main()
