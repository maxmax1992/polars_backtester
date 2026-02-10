"""Plotting utilities for backtest results."""

import matplotlib.pyplot as plt
import numpy as np

from capital_backtesting.core.config import BacktestResult


def plot_equity_curve(result: BacktestResult, title: str = "Equity Curve",
                      save_path: str | None = None, show: bool = True,
                      logscale: bool = False) -> None:
    """
    Plot equity curve from backtest results.

    Args:
        result: BacktestResult from backtest
        title: Plot title
        save_path: Optional path to save plot
        show: Whether to display plot
        logscale: Use logarithmic scale for y-axis (better for exponential growth)
    """
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8), height_ratios=[3, 1])

    # Equity curve
    equity = result.equity_curve
    ax1.plot(equity, linewidth=1.5, color='#2E86AB', label='Equity')
    ax1.axhline(y=result.config.initial_capital, color='gray', linestyle='--',
                linewidth=1, alpha=0.7, label='Initial Capital')

    # Mark trades
    completed_trades = result.completed_trades
    if completed_trades:
        # Get indices for entry/exit points
        # Approximate based on equity changes
        for i, trade in enumerate(completed_trades):
            if trade.pnl and trade.pnl > 0:
                color = 'green'
                marker = '^'
            else:
                color = 'red'
                marker = 'v'

            # Find approximate position in equity curve
            # This is simplified - in production you'd track exact indices
            trade_idx = int((i + 1) * len(equity) / (len(completed_trades) + 1))
            if trade_idx < len(equity):
                ax1.scatter(trade_idx, equity[trade_idx], color=color,
                           marker=marker, s=30, alpha=0.6, zorder=5)

    ax1.set_title(title, fontsize=14, fontweight='bold')
    ax1.set_ylabel('Equity ($)', fontsize=11)
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc='upper left')

    # Set log scale if requested
    if logscale:
        ax1.set_yscale('log')
        ax1.set_ylabel('Equity ($) [log scale]', fontsize=11)

    # Format y-axis
    ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x:,.0f}'))

    # Drawdown
    equity_arr = np.array(equity)
    peak_arr = np.maximum.accumulate(equity_arr)
    drawdown = (equity_arr - peak_arr) / peak_arr * 100

    ax2.fill_between(range(len(drawdown)), drawdown, 0, alpha=0.3, color='red')
    ax2.plot(drawdown, linewidth=1, color='red')
    ax2.set_xlabel('Time (bars)', fontsize=11)
    ax2.set_ylabel('Drawdown (%)', fontsize=11)
    ax2.grid(True, alpha=0.3)
    ax2.axhline(y=0, color='gray', linestyle='-', linewidth=0.5)

    # Add stats box
    stats_text = (
        f"Final Equity: ${result.final_equity:,.2f}\n"
        f"Return: {result.total_return_pct:.1f}%\n"
        f"Trades: {len(completed_trades)}\n"
        f"Max DD: {abs(drawdown.min()):.1f}%"
    )
    ax1.text(0.02, 0.98, stats_text, transform=ax1.transAxes,
             fontsize=10, verticalalignment='top',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"📊 Plot saved to: {save_path}")

    if show:
        plt.show()
    else:
        plt.close()


def plot_trade_distribution(result: BacktestResult, save_path: str | None = None,
                            show: bool = True) -> None:
    """
    Plot trade P&L distribution.

    Args:
        result: BacktestResult from backtest
        save_path: Optional path to save plot
        show: Whether to display plot
    """
    completed = result.completed_trades
    if not completed:
        print("No completed trades to plot")
        return

    pnls = [t.pnl for t in completed if t.pnl is not None]
    wins = [p for p in pnls if p > 0]
    losses = [p for p in pnls if p <= 0]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # P&L Distribution
    ax1.hist(wins, bins=30, alpha=0.7, color='green', label=f'Wins ({len(wins)})')
    ax1.hist(losses, bins=30, alpha=0.7, color='red', label=f'Losses ({len(losses)})')
    ax1.set_xlabel('P&L ($)', fontsize=11)
    ax1.set_ylabel('Frequency', fontsize=11)
    ax1.set_title('Trade P&L Distribution', fontsize=12, fontweight='bold')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.axvline(x=0, color='black', linestyle='--', linewidth=1)

    # Cumulative P&L
    cumulative_pnl = np.cumsum(pnls)
    ax2.plot(cumulative_pnl, linewidth=2, color='#2E86AB')
    ax2.fill_between(range(len(cumulative_pnl)), cumulative_pnl, 0, alpha=0.3, color='#2E86AB')
    ax2.set_xlabel('Trade Number', fontsize=11)
    ax2.set_ylabel('Cumulative P&L ($)', fontsize=11)
    ax2.set_title('Cumulative P&L', fontsize=12, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    ax2.axhline(y=0, color='gray', linestyle='--', linewidth=1)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"📊 Plot saved to: {save_path}")

    if show:
        plt.show()
    else:
        plt.close()
