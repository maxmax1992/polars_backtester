"""Performance metrics calculation for backtests."""

from dataclasses import dataclass

import numpy as np

from capital_backtesting.core.config import BacktestResult


@dataclass
class PerformanceMetrics:
    """Performance metrics for a backtest."""

    # Returns
    total_pnl: float
    total_return_pct: float
    final_equity: float

    # Trade statistics
    total_trades: int
    winning_trades: int
    losing_trades: int
    win_rate: float

    # Profit/Loss
    avg_win: float
    avg_loss: float
    max_win: float
    max_loss: float
    gross_profit: float
    gross_loss: float

    # Performance ratios
    profit_factor: float
    rr_ratio: float
    expectancy: float

    # Risk metrics
    max_drawdown: float
    max_drawdown_pct: float
    avg_drawdown_pct: float
    sharpe_ratio: float

    # Other
    avg_trade_duration_hours: float


def calculate_metrics(result: BacktestResult) -> PerformanceMetrics | None:
    """
    Calculate comprehensive performance metrics.

    Args:
        result: BacktestResult from backtest

    Returns:
        PerformanceMetrics or None if no completed trades
    """
    completed = result.completed_trades

    if not completed:
        return None

    # Basic P&L
    total_pnl = sum(t.pnl for t in completed if t.pnl is not None)
    final_equity = result.final_equity
    total_return = result.total_return_pct

    # Win/Loss stats
    wins = [t for t in completed if t.pnl is not None and t.pnl > 0]
    losses = [t for t in completed if t.pnl is not None and t.pnl <= 0]
    win_rate = len(wins) / len(completed) * 100

    # Average wins/losses
    avg_win = float(np.mean([t.pnl for t in wins])) if wins else 0.0
    avg_loss = float(np.mean([t.pnl for t in losses])) if losses else 0.0

    # Max win/loss
    max_win = float(max(t.pnl for t in wins)) if wins else 0.0
    max_loss = float(min(t.pnl for t in losses)) if losses else 0.0

    # Profit factor
    gross_profit = float(sum(t.pnl for t in wins)) if wins else 0.0
    gross_loss = float(abs(sum(t.pnl for t in losses))) if losses else 0.0
    profit_factor = gross_profit / gross_loss if gross_loss > 0 else float("inf")

    # Risk/Reward ratio
    rr_ratio = abs(avg_win / avg_loss) if avg_loss != 0 else float("inf")

    # Expectancy
    expectancy = total_pnl / len(completed)

    # Drawdown calculation
    equity_curve = result.equity_curve
    peak = equity_curve[0]
    max_dd = 0.0
    max_dd_pct = 0.0
    drawdowns = []

    for eq in equity_curve:
        if eq > peak:
            peak = eq
        dd = peak - eq
        dd_pct = (dd / peak * 100) if peak > 0 else 0.0
        drawdowns.append(dd_pct)

        if dd > max_dd:
            max_dd = dd
        if dd_pct > max_dd_pct:
            max_dd_pct = dd_pct

    avg_dd = float(np.mean(drawdowns)) if drawdowns else 0.0

    # Trade duration
    durations: list[float] = []
    for t in completed:
        if t.entry_time is not None and t.exit_time is not None:
            try:
                duration = t.exit_time - t.entry_time  # type: ignore
                duration_hours = (
                    duration.total_seconds() / 3600 if hasattr(duration, "total_seconds") else 0.0
                )
                durations.append(duration_hours)
            except (TypeError, AttributeError):
                pass

    avg_trade_duration = float(np.mean(durations)) if durations else 0.0

    # Sharpe-like ratio
    if len(completed) > 1:
        returns = [t.return_pct for t in completed if t.return_pct is not None]
        sharpe = (
            float(np.mean(returns) / np.std(returns)) if returns and np.std(returns) > 0 else 0.0
        )
    else:
        sharpe = 0.0

    return PerformanceMetrics(
        total_pnl=total_pnl,
        total_return_pct=total_return,
        final_equity=final_equity,
        total_trades=len(completed),
        winning_trades=len(wins),
        losing_trades=len(losses),
        win_rate=win_rate,
        avg_win=avg_win,
        avg_loss=avg_loss,
        max_win=max_win,
        max_loss=max_loss,
        gross_profit=gross_profit,
        gross_loss=gross_loss,
        profit_factor=profit_factor,
        rr_ratio=rr_ratio,
        expectancy=expectancy,
        max_drawdown=max_dd,
        max_drawdown_pct=max_dd_pct,
        avg_drawdown_pct=avg_dd,
        sharpe_ratio=sharpe,
        avg_trade_duration_hours=avg_trade_duration,
    )


def print_metrics(metrics: PerformanceMetrics, config) -> None:
    """Print comprehensive metrics report."""
    print("\n" + "=" * 80)
    print("📊 COMPREHENSIVE BACKTEST REPORT")
    print("=" * 80)

    # Overview
    print("\n💰 PERFORMANCE OVERVIEW")
    print("-" * 80)
    print(f"  Initial Capital:        ${config.initial_capital:,.2f}")
    print(f"  Final Equity:           ${metrics.final_equity:,.2f}")
    print(f"  Total P&L:              ${metrics.total_pnl:,.2f}")
    print(f"  Total Return:           {metrics.total_return_pct:.2f}%")
    print(f"  Leverage:               {config.leverage}x")

    # Trade Statistics
    print("\n📈 TRADE STATISTICS")
    print("-" * 80)
    print(f"  Total Trades:           {metrics.total_trades}")
    print(f"  Winning Trades:         {metrics.winning_trades} ({metrics.win_rate:.1f}%)")
    print(f"  Losing Trades:          {metrics.losing_trades} ({100 - metrics.win_rate:.1f}%)")
    print(f"  Avg Trade Duration:     {metrics.avg_trade_duration_hours:.1f} hours")

    # Win/Loss Analysis
    print("\n💵 WIN/LOSS ANALYSIS")
    print("-" * 80)
    print(f"  Average Win:            ${metrics.avg_win:,.2f}")
    print(f"  Average Loss:           ${metrics.avg_loss:,.2f}")
    print(f"  Max Win:                ${metrics.max_win:,.2f}")
    print(f"  Max Loss:               ${metrics.max_loss:,.2f}")
    print(f"  Gross Profit:           ${metrics.gross_profit:,.2f}")
    print(f"  Gross Loss:             ${metrics.gross_loss:,.2f}")

    # Performance Ratios
    print("\n📊 PERFORMANCE RATIOS")
    print("-" * 80)
    pf_display = f"{metrics.profit_factor:.2f}" if metrics.profit_factor != float("inf") else "∞"
    rr_display = f"{metrics.rr_ratio:.2f}" if metrics.rr_ratio != float("inf") else "∞"
    print(f"  Profit Factor:          {pf_display}")
    print(f"  Risk/Reward Ratio:      {rr_display}")
    print(f"  Expectancy:             ${metrics.expectancy:.2f} per trade")
    print(f"  Sharpe Ratio:           {metrics.sharpe_ratio:.2f}")

    # Risk Metrics
    print("\n⚠️  RISK METRICS")
    print("-" * 80)
    print(
        f"  Max Drawdown:           ${metrics.max_drawdown:,.2f} ({metrics.max_drawdown_pct:.2f}%)"
    )
    print(f"  Avg Drawdown:           {metrics.avg_drawdown_pct:.2f}%")

    print("\n" + "=" * 80)
