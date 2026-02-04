#!/usr/bin/env python3
"""
Run full year backtest on all available data.

This script tests the strategy on the complete dataset, accounting for:
- SMA 900 warmup period (900 bars = 15 hours)
- Full year of trades
- Comprehensive metrics comparison
"""

import polars as pl
import numpy as np
from pathlib import Path
from datetime import datetime, timedelta
from strategy_45s import Strategy45s
from export_results import export_to_csv
import glob


def calculate_metrics(equity_curve: list, trades: list, initial_capital: float) -> dict:
    """Calculate comprehensive performance metrics."""
    completed = [t for t in trades if 'pnl' in t]

    if not completed:
        return {}

    # Basic P&L
    total_pnl = sum(t['pnl'] for t in completed)
    final_equity = equity_curve[-1]
    total_return = (final_equity / initial_capital - 1) * 100

    # Win/Loss stats
    wins = [t for t in completed if t['pnl'] > 0]
    losses = [t for t in completed if t['pnl'] <= 0]
    win_rate = len(wins) / len(completed) * 100 if completed else 0

    # Average wins/losses
    avg_win = np.mean([t['pnl'] for t in wins]) if wins else 0
    avg_loss = np.mean([t['pnl'] for t in losses]) if losses else 0

    # Max win/loss
    max_win = max([t['pnl'] for t in wins]) if wins else 0
    max_loss = min([t['pnl'] for t in losses]) if losses else 0

    # Profit factor
    gross_profit = sum(t['pnl'] for t in wins) if wins else 0
    gross_loss = abs(sum(t['pnl'] for t in losses)) if losses else 0
    profit_factor = gross_profit / gross_loss if gross_loss > 0 else float('inf')

    # Risk/Reward ratio
    rr_ratio = abs(avg_win / avg_loss) if avg_loss != 0 else float('inf')

    # Drawdown calculation
    peak = equity_curve[0]
    max_dd = 0
    max_dd_pct = 0
    drawdowns = []

    for eq in equity_curve:
        if eq > peak:
            peak = eq
        dd = peak - eq
        dd_pct = (dd / peak * 100) if peak > 0 else 0
        drawdowns.append(dd_pct)

        if dd > max_dd:
            max_dd = dd
        if dd_pct > max_dd_pct:
            max_dd_pct = dd_pct

    avg_dd = np.mean(drawdowns) if drawdowns else 0

    # Expectancy
    expectancy = total_pnl / len(completed) if completed else 0

    # Trade duration
    durations = []
    for t in completed:
        if 'entry_time' in t and 'exit_time' in t:
            duration = (t['exit_time'] - t['entry_time'])
            duration_hours = duration.total_seconds() / 3600 if hasattr(duration, 'total_seconds') else 0
            durations.append(duration_hours)

    avg_trade_duration = np.mean(durations) if durations else 0

    # Sharpe-like ratio
    if len(completed) > 1:
        returns = [t['return_pct'] for t in completed if 'return_pct' in t]
        if returns:
            sharpe = np.mean(returns) / np.std(returns) if np.std(returns) > 0 else 0
        else:
            sharpe = 0
    else:
        sharpe = 0

    return {
        'total_pnl': total_pnl,
        'total_return_pct': total_return,
        'final_equity': final_equity,
        'total_trades': len(completed),
        'winning_trades': len(wins),
        'losing_trades': len(losses),
        'win_rate': win_rate,
        'avg_win': avg_win,
        'avg_loss': avg_loss,
        'max_win': max_win,
        'max_loss': max_loss,
        'gross_profit': gross_profit,
        'gross_loss': gross_loss,
        'profit_factor': profit_factor,
        'rr_ratio': rr_ratio,
        'expectancy': expectancy,
        'max_drawdown': max_dd,
        'max_drawdown_pct': max_dd_pct,
        'avg_drawdown_pct': avg_dd,
        'sharpe_ratio': sharpe,
        'avg_trade_duration_hours': avg_trade_duration,
    }


def print_comparison_report(full_metrics: dict, partial_metrics: dict,
                           initial_capital: float, leverage: float):
    """Print comparison between full year and partial period."""
    print("\n" + "="*100)
    print("📊 FULL YEAR vs VALIDATION PERIOD COMPARISON")
    print("="*100)

    # Performance comparison
    print("\n💰 PERFORMANCE COMPARISON")
    print("-" * 100)
    print(f"{'Metric':<30} {'Full Year':<25} {'Jan 12 - Feb 4':<25} {'Difference':<20}")
    print("-" * 100)

    print(f"{'Initial Capital':<30} ${initial_capital:>22,.2f} ${initial_capital:>22,.2f} {'N/A':<20}")
    print(f"{'Final Equity':<30} ${full_metrics['final_equity']:>22,.2f} ${partial_metrics['final_equity']:>22,.2f} ${full_metrics['final_equity'] - partial_metrics['final_equity']:>17,.2f}")
    print(f"{'Total P&L':<30} ${full_metrics['total_pnl']:>22,.2f} ${partial_metrics['total_pnl']:>22,.2f} ${full_metrics['total_pnl'] - partial_metrics['total_pnl']:>17,.2f}")
    print(f"{'Total Return':<30} {full_metrics['total_return_pct']:>21.2f}% {partial_metrics['total_return_pct']:>21.2f}% {full_metrics['total_return_pct'] - partial_metrics['total_return_pct']:>16.2f}%")

    # Trade statistics
    print("\n📈 TRADE STATISTICS")
    print("-" * 100)
    print(f"{'Metric':<30} {'Full Year':<25} {'Jan 12 - Feb 4':<25} {'Difference':<20}")
    print("-" * 100)

    print(f"{'Total Trades':<30} {full_metrics['total_trades']:>24} {partial_metrics['total_trades']:>24} {full_metrics['total_trades'] - partial_metrics['total_trades']:>19}")
    print(f"{'Winning Trades':<30} {full_metrics['winning_trades']:>24} {partial_metrics['winning_trades']:>24} {full_metrics['winning_trades'] - partial_metrics['winning_trades']:>19}")
    print(f"{'Losing Trades':<30} {full_metrics['losing_trades']:>24} {partial_metrics['losing_trades']:>24} {full_metrics['losing_trades'] - partial_metrics['losing_trades']:>19}")
    print(f"{'Win Rate':<30} {full_metrics['win_rate']:>21.1f}% {partial_metrics['win_rate']:>21.1f}% {full_metrics['win_rate'] - partial_metrics['win_rate']:>16.1f}%")

    # Performance ratios
    print("\n📊 PERFORMANCE RATIOS")
    print("-" * 100)
    print(f"{'Metric':<30} {'Full Year':<25} {'Jan 12 - Feb 4':<25}")
    print("-" * 100)

    pf_full = f"{full_metrics['profit_factor']:.2f}" if full_metrics['profit_factor'] != float('inf') else "∞"
    pf_partial = f"{partial_metrics['profit_factor']:.2f}" if partial_metrics['profit_factor'] != float('inf') else "∞"
    print(f"{'Profit Factor':<30} {pf_full:>24} {pf_partial:>24}")

    rr_full = f"{full_metrics['rr_ratio']:.2f}" if full_metrics['rr_ratio'] != float('inf') else "∞"
    rr_partial = f"{partial_metrics['rr_ratio']:.2f}" if partial_metrics['rr_ratio'] != float('inf') else "∞"
    print(f"{'Risk/Reward Ratio':<30} {rr_full:>24} {rr_partial:>24}")

    print(f"{'Expectancy':<30} ${full_metrics['expectancy']:>22.2f} ${partial_metrics['expectancy']:>22.2f}")
    print(f"{'Sharpe Ratio':<30} {full_metrics['sharpe_ratio']:>23.2f} {partial_metrics['sharpe_ratio']:>23.2f}")

    # Risk metrics
    print("\n⚠️  RISK METRICS")
    print("-" * 100)
    print(f"{'Metric':<30} {'Full Year':<25} {'Jan 12 - Feb 4':<25}")
    print("-" * 100)

    print(f"{'Max Drawdown (USD)':<30} ${full_metrics['max_drawdown']:>22,.2f} ${partial_metrics['max_drawdown']:>22,.2f}")
    print(f"{'Max Drawdown (%)':<30} {full_metrics['max_drawdown_pct']:>21.2f}% {partial_metrics['max_drawdown_pct']:>21.2f}%")
    print(f"{'Avg Drawdown (%)':<30} {full_metrics['avg_drawdown_pct']:>21.2f}% {partial_metrics['avg_drawdown_pct']:>21.2f}%")

    print("\n" + "="*100)


def main():
    """Main execution function."""
    print("="*100)
    print("🚀 FULL YEAR STRATEGY BACKTEST")
    print("="*100)

    # Load market data
    print("\n📂 Loading market data...")
    data_dir = Path(__file__).parent / "data"
    parquet_files = glob.glob(str(data_dir / "xauusd_1min_*.parquet"))

    if not parquet_files:
        print("❌ No data files found!")
        return

    parquet_file = parquet_files[0]
    print(f"   Loading from: {Path(parquet_file).name}")

    df = pl.read_parquet(parquet_file)

    # Ensure timestamp column is datetime
    if df['timestamp'].dtype != pl.Datetime:
        df = df.with_columns([
            pl.col('timestamp').cast(pl.Datetime)
        ])

    print(f"   Loaded {len(df):,} candles")
    print(f"   Date range: {df['timestamp'].min()} to {df['timestamp'].max()}")

    # Calculate warmup requirements
    sma_period = 900
    warmup_hours = sma_period / 60  # 1-minute bars

    min_date = df['timestamp'].min()
    warmup_complete = min_date + timedelta(hours=warmup_hours)

    print(f"\n⏰ SMA-900 Warmup Period:")
    print(f"   Warmup bars needed: {sma_period} bars (15 hours)")
    print(f"   Data starts: {min_date}")
    print(f"   Warmup complete at: {warmup_complete}")
    print(f"   First trade possible after: {warmup_complete}")

    # Initialize strategy
    print("\n⚙️  Initializing strategy...")
    initial_capital = 798.12
    leverage = 20.0
    commission = 0.25

    strategy = Strategy45s(
        initial_capital=initial_capital,
        leverage=leverage,
        commission=commission
    )

    # Run FULL YEAR backtest (no start date filter)
    print("\n" + "="*100)
    print("📊 RUNNING FULL YEAR BACKTEST (No date filter)")
    print("="*100)

    equity_curve_full, trades_full = strategy.run_backtest(df, start_date=None)
    metrics_full = calculate_metrics(equity_curve_full, trades_full, initial_capital)

    # Export full year results to CSV
    print("\n📁 Exporting full year results...")
    timestamps_full = df['timestamp'].to_list()
    equity_csv_full, trades_csv_full = export_to_csv(
        equity_curve_full, trades_full, timestamps_full, output_prefix="full_year"
    )

    # Run VALIDATION PERIOD backtest (Jan 12 - Feb 4, 2026)
    print("\n" + "="*100)
    print("📊 RUNNING VALIDATION PERIOD BACKTEST (Jan 12 - Feb 4, 2026)")
    print("="*100)

    df_partial = df.filter(pl.col('timestamp') >= datetime.fromisoformat('2026-01-12'))
    equity_curve_partial, trades_partial = strategy.run_backtest(df, start_date='2026-01-12')
    metrics_partial = calculate_metrics(equity_curve_partial, trades_partial, initial_capital)

    # Export validation period results to CSV
    print("\n📁 Exporting validation period results...")
    timestamps_partial = df_partial['timestamp'].to_list()
    equity_csv_partial, trades_csv_partial = export_to_csv(
        equity_curve_partial, trades_partial, timestamps_partial, output_prefix="validation"
    )

    # Print comparison
    print_comparison_report(metrics_full, metrics_partial, initial_capital, leverage)

    # Print detailed full year results
    print("\n" + "="*100)
    print("📊 FULL YEAR DETAILED RESULTS")
    print("="*100)

    print("\n💰 PERFORMANCE OVERVIEW")
    print("-" * 100)
    print(f"  Initial Capital:        ${initial_capital:,.2f}")
    print(f"  Final Equity:           ${metrics_full['final_equity']:,.2f}")
    print(f"  Total P&L:              ${metrics_full['total_pnl']:,.2f}")
    print(f"  Total Return:           {metrics_full['total_return_pct']:.2f}%")
    print(f"  Leverage:               {leverage}x")

    print("\n📈 TRADE STATISTICS")
    print("-" * 100)
    print(f"  Total Trades:           {metrics_full['total_trades']}")
    print(f"  Winning Trades:         {metrics_full['winning_trades']} ({metrics_full['win_rate']:.1f}%)")
    print(f"  Losing Trades:          {metrics_full['losing_trades']} ({100 - metrics_full['win_rate']:.1f}%)")
    print(f"  Avg Trade Duration:     {metrics_full['avg_trade_duration_hours']:.1f} hours")

    print("\n💵 WIN/LOSS ANALYSIS")
    print("-" * 100)
    print(f"  Average Win:            ${metrics_full['avg_win']:,.2f}")
    print(f"  Average Loss:           ${metrics_full['avg_loss']:,.2f}")
    print(f"  Max Win:                ${metrics_full['max_win']:,.2f}")
    print(f"  Max Loss:               ${metrics_full['max_loss']:,.2f}")
    print(f"  Gross Profit:           ${metrics_full['gross_profit']:,.2f}")
    print(f"  Gross Loss:             ${metrics_full['gross_loss']:,.2f}")

    print("\n📊 PERFORMANCE RATIOS")
    print("-" * 100)
    pf_display = f"{metrics_full['profit_factor']:.2f}" if metrics_full['profit_factor'] != float('inf') else "∞"
    rr_display = f"{metrics_full['rr_ratio']:.2f}" if metrics_full['rr_ratio'] != float('inf') else "∞"
    print(f"  Profit Factor:          {pf_display}")
    print(f"  Risk/Reward Ratio:      {rr_display}")
    print(f"  Expectancy:             ${metrics_full['expectancy']:.2f} per trade")
    print(f"  Sharpe Ratio:           {metrics_full['sharpe_ratio']:.2f}")

    print("\n⚠️  RISK METRICS")
    print("-" * 100)
    print(f"  Max Drawdown:           ${metrics_full['max_drawdown']:,.2f} ({metrics_full['max_drawdown_pct']:.2f}%)")
    print(f"  Avg Drawdown:           {metrics_full['avg_drawdown_pct']:.2f}%")

    # Show first and last trades
    completed_full = [t for t in trades_full if 'pnl' in t]
    if completed_full:
        print("\n📝 FIRST 5 TRADES (Full Year)")
        print("-" * 100)
        for i, trade in enumerate(completed_full[:5], 1):
            entry_time = trade['entry_time'].strftime('%Y-%m-%d %H:%M') if hasattr(trade['entry_time'], 'strftime') else str(trade['entry_time'])
            exit_time = trade['exit_time'].strftime('%Y-%m-%d %H:%M') if hasattr(trade['exit_time'], 'strftime') else str(trade['exit_time'])
            print(f"  #{i}: {entry_time} → {exit_time}")
            print(f"      Entry: ${trade['entry_price']:.2f}, Exit: ${trade['exit_price']:.2f}")
            print(f"      P&L: ${trade['pnl']:.2f} ({trade['return_pct']:.2f}%)")

        print("\n📝 LAST 5 TRADES (Full Year)")
        print("-" * 100)
        for i, trade in enumerate(completed_full[-5:], len(completed_full) - 4):
            entry_time = trade['entry_time'].strftime('%Y-%m-%d %H:%M') if hasattr(trade['entry_time'], 'strftime') else str(trade['entry_time'])
            exit_time = trade['exit_time'].strftime('%Y-%m-%d %H:%M') if hasattr(trade['exit_time'], 'strftime') else str(trade['exit_time'])
            print(f"  #{i}: {entry_time} → {exit_time}")
            print(f"      Entry: ${trade['entry_price']:.2f}, Exit: ${trade['exit_price']:.2f}")
            print(f"      P&L: ${trade['pnl']:.2f} ({trade['return_pct']:.2f}%)")

    print("\n" + "="*100)
    print("✅ Full year backtest complete!")
    print("="*100)


if __name__ == "__main__":
    main()
