#!/usr/bin/env python3
"""
Visualize backtest results from CSV files.

Usage:
    python visualize_results.py results/full_year_equity_TIMESTAMP.csv results/full_year_trades_TIMESTAMP.csv
    python visualize_results.py --latest  # Use most recent files
"""

import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from pathlib import Path
import sys
import glob
import numpy as np


def load_latest_results(prefix="full_year"):
    """Load the most recent equity and trades CSV files."""
    results_dir = Path(__file__).parent / "results"

    # Find latest equity file
    equity_files = sorted(results_dir.glob(f"{prefix}_equity_*.csv"), reverse=True)
    if not equity_files:
        print(f"❌ No equity CSV files found for prefix '{prefix}'")
        return None, None

    equity_path = equity_files[0]
    print(f"📊 Loading equity curve: {equity_path.name}")

    # Find corresponding trades file - extract timestamp from filename
    # Format: prefix_equity_YYYYMMDD_HHMMSS.csv
    parts = equity_path.stem.split('_')
    # Get last two parts (date and time)
    timestamp = '_'.join(parts[-2:])
    trades_path = results_dir / f"{prefix}_trades_{timestamp}.csv"

    if not trades_path.exists():
        print(f"⚠️  No trades file found: {trades_path.name}")
        trades_path = None
    else:
        print(f"📊 Loading trades: {trades_path.name}")

    return str(equity_path), str(trades_path) if trades_path else None


def plot_results(equity_csv: str, trades_csv: str = None):
    """
    Create comprehensive visualization of backtest results.

    Args:
        equity_csv: Path to equity curve CSV
        trades_csv: Path to trades CSV (optional)
    """
    # Load equity curve
    equity_df = pd.read_csv(equity_csv)
    equity_df['timestamp'] = pd.to_datetime(equity_df['timestamp'])

    # Load trades if available
    trades_df = None
    if trades_csv:
        trades_df = pd.read_csv(trades_csv)
        trades_df['entry_time'] = pd.to_datetime(trades_df['entry_time'])
        trades_df['exit_time'] = pd.to_datetime(trades_df['exit_time'])

    # Calculate metrics
    initial_capital = equity_df['equity'].iloc[0]
    final_capital = equity_df['equity'].iloc[-1]
    total_return = (final_capital / initial_capital - 1) * 100

    # Calculate drawdown
    equity_df['peak'] = equity_df['equity'].expanding().max()
    equity_df['drawdown'] = (equity_df['peak'] - equity_df['equity']) / equity_df['peak'] * 100

    # Create figure with subplots
    if trades_df is not None:
        fig = plt.figure(figsize=(20, 12))
        gs = fig.add_gridspec(3, 2, hspace=0.3, wspace=0.3)
    else:
        fig = plt.figure(figsize=(20, 8))
        gs = fig.add_gridspec(2, 1, hspace=0.3)

    # 1. Equity Curve
    ax1 = fig.add_subplot(gs[0, :])
    ax1.plot(equity_df['timestamp'], equity_df['equity'], linewidth=2, color='#2ecc71')
    ax1.fill_between(equity_df['timestamp'], initial_capital, equity_df['equity'],
                     alpha=0.3, color='#2ecc71')

    # Mark trades on equity curve if available
    if trades_df is not None:
        wins = trades_df[trades_df['pnl'] > 0]
        losses = trades_df[trades_df['pnl'] <= 0]

        ax1.scatter(wins['exit_time'], wins['equity_after'],
                   color='green', s=50, alpha=0.6, label='Wins', zorder=5)
        ax1.scatter(losses['exit_time'], losses['equity_after'],
                   color='red', s=50, alpha=0.6, label='Losses', zorder=5)

    ax1.axhline(y=initial_capital, color='gray', linestyle='--', alpha=0.5, label='Initial Capital')
    ax1.set_xlabel('Date', fontsize=12)
    ax1.set_ylabel('Equity ($)', fontsize=12)
    ax1.set_title(f'Equity Curve | Total Return: {total_return:.2f}% | '
                 f'Initial: ${initial_capital:,.2f} → Final: ${final_capital:,.2f}',
                 fontsize=14, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc='upper left')
    ax1.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
    ax1.xaxis.set_major_locator(mdates.MonthLocator())
    plt.setp(ax1.xaxis.get_majorticklabels(), rotation=45, ha='right')

    # 2. Drawdown
    ax2 = fig.add_subplot(gs[1, :])
    ax2.fill_between(equity_df['timestamp'], 0, -equity_df['drawdown'],
                     color='#e74c3c', alpha=0.6)
    ax2.plot(equity_df['timestamp'], -equity_df['drawdown'],
            color='#c0392b', linewidth=2)

    max_dd = equity_df['drawdown'].max()
    ax2.set_xlabel('Date', fontsize=12)
    ax2.set_ylabel('Drawdown (%)', fontsize=12)
    ax2.set_title(f'Drawdown Over Time | Max Drawdown: {max_dd:.2f}%',
                 fontsize=14, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    ax2.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
    ax2.xaxis.set_major_locator(mdates.MonthLocator())
    plt.setp(ax2.xaxis.get_majorticklabels(), rotation=45, ha='right')

    if trades_df is not None:
        # 3. P&L Distribution
        ax3 = fig.add_subplot(gs[2, 0])

        wins = trades_df[trades_df['pnl'] > 0]['pnl']
        losses = trades_df[trades_df['pnl'] <= 0]['pnl']

        bins = 30
        ax3.hist(losses, bins=bins, color='#e74c3c', alpha=0.7, label=f'Losses ({len(losses)})')
        ax3.hist(wins, bins=bins, color='#2ecc71', alpha=0.7, label=f'Wins ({len(wins)})')

        ax3.axvline(x=0, color='gray', linestyle='--', linewidth=2, alpha=0.5)
        ax3.set_xlabel('P&L ($)', fontsize=12)
        ax3.set_ylabel('Frequency', fontsize=12)
        ax3.set_title('P&L Distribution', fontsize=14, fontweight='bold')
        ax3.legend()
        ax3.grid(True, alpha=0.3, axis='y')

        # 4. Trade Timeline
        ax4 = fig.add_subplot(gs[2, 1])

        # Create color array for wins (green) and losses (red)
        colors = ['#2ecc71' if pnl > 0 else '#e74c3c' for pnl in trades_df['pnl']]

        # Plot bars
        ax4.bar(range(len(trades_df)), trades_df['pnl'], color=colors, alpha=0.7)
        ax4.axhline(y=0, color='gray', linestyle='-', linewidth=1, alpha=0.5)

        ax4.set_xlabel('Trade Number', fontsize=12)
        ax4.set_ylabel('P&L ($)', fontsize=12)
        ax4.set_title(f'Trade P&L Sequence | Win Rate: {len(wins)/(len(wins)+len(losses))*100:.1f}%',
                     fontsize=14, fontweight='bold')
        ax4.grid(True, alpha=0.3, axis='y')

        # Statistics box
        stats_text = f"""
Total Trades: {len(trades_df)}
Wins: {len(wins)} ({len(wins)/len(trades_df)*100:.1f}%)
Losses: {len(losses)} ({len(losses)/len(trades_df)*100:.1f}%)

Avg Win: ${wins.mean():,.2f}
Avg Loss: ${losses.mean():,.2f}
Max Win: ${wins.max():,.2f}
Max Loss: ${losses.min():,.2f}

Profit Factor: {wins.sum() / abs(losses.sum()):.2f}
Expectancy: ${trades_df['pnl'].mean():,.2f}
        """

        # Add text box with statistics
        props = dict(boxstyle='round', facecolor='wheat', alpha=0.8)
        ax4.text(0.02, 0.98, stats_text.strip(), transform=ax4.transAxes,
                fontsize=9, verticalalignment='top', bbox=props, family='monospace')

    plt.suptitle('45s Supertrend Strategy - Backtest Results',
                fontsize=16, fontweight='bold', y=0.995)

    # Save figure
    output_path = Path(equity_csv).parent / f"{Path(equity_csv).stem}_visualization.png"
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"\n💾 Visualization saved: {output_path}")
    plt.close()


def print_summary(equity_csv: str, trades_csv: str = None):
    """Print summary statistics."""
    equity_df = pd.read_csv(equity_csv)
    initial = equity_df['equity'].iloc[0]
    final = equity_df['equity'].iloc[-1]
    total_return = (final / initial - 1) * 100

    # Calculate drawdown
    equity_df['peak'] = equity_df['equity'].expanding().max()
    equity_df['drawdown'] = (equity_df['peak'] - equity_df['equity']) / equity_df['peak'] * 100
    max_dd = equity_df['drawdown'].max()

    print("\n" + "="*80)
    print("📊 SUMMARY STATISTICS")
    print("="*80)
    print(f"\n💰 Capital:")
    print(f"   Initial:     ${initial:,.2f}")
    print(f"   Final:       ${final:,.2f}")
    print(f"   Total P&L:   ${final - initial:,.2f}")
    print(f"   Return:      {total_return:.2f}%")

    print(f"\n⚠️  Risk:")
    print(f"   Max Drawdown: {max_dd:.2f}%")

    if trades_csv:
        trades_df = pd.read_csv(trades_csv)
        wins = trades_df[trades_df['pnl'] > 0]
        losses = trades_df[trades_df['pnl'] <= 0]

        print(f"\n📈 Trades:")
        print(f"   Total:       {len(trades_df)}")
        print(f"   Wins:        {len(wins)} ({len(wins)/len(trades_df)*100:.1f}%)")
        print(f"   Losses:      {len(losses)} ({len(losses)/len(trades_df)*100:.1f}%)")

        print(f"\n💵 P&L:")
        print(f"   Avg Win:     ${wins['pnl'].mean():,.2f}")
        print(f"   Avg Loss:    ${losses['pnl'].mean():,.2f}")
        print(f"   Max Win:     ${wins['pnl'].max():,.2f}")
        print(f"   Max Loss:    ${losses['pnl'].min():,.2f}")

        pf = wins['pnl'].sum() / abs(losses['pnl'].sum())
        print(f"\n📊 Ratios:")
        print(f"   Profit Factor: {pf:.2f}")
        print(f"   Expectancy:    ${trades_df['pnl'].mean():,.2f}")

    print("="*80)


def main():
    """Main execution function."""
    if len(sys.argv) < 2:
        print("Usage:")
        print("  python visualize_results.py results/equity.csv results/trades.csv")
        print("  python visualize_results.py --latest [prefix]")
        print("\nExamples:")
        print("  python visualize_results.py --latest")
        print("  python visualize_results.py --latest full_year")
        print("  python visualize_results.py --latest validation")
        return

    if sys.argv[1] == "--latest":
        prefix = sys.argv[2] if len(sys.argv) > 2 else "full_year"
        equity_csv, trades_csv = load_latest_results(prefix)

        if not equity_csv:
            return
    else:
        equity_csv = sys.argv[1]
        trades_csv = sys.argv[2] if len(sys.argv) > 2 else None

        if not Path(equity_csv).exists():
            print(f"❌ Equity CSV not found: {equity_csv}")
            return

        if trades_csv and not Path(trades_csv).exists():
            print(f"⚠️  Trades CSV not found: {trades_csv}")
            trades_csv = None

    # Print summary
    print_summary(equity_csv, trades_csv)

    # Create visualization
    print("\n📈 Creating visualizations...")
    plot_results(equity_csv, trades_csv)


if __name__ == "__main__":
    main()
