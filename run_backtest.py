#!/usr/bin/env python3
"""
Run backtest and generate comprehensive performance report.

This script runs the 45s Supertrend strategy and outputs detailed metrics including:
- Total P&L and returns
- Win rate and trade statistics
- Risk metrics (drawdown, Sharpe ratio, etc.)
- Profit factor and risk/reward ratio
- Equity curve visualization
"""

import polars as pl
import numpy as np
from pathlib import Path
from datetime import datetime
from strategy_45s import Strategy45s
import glob


def calculate_metrics(equity_curve: list, trades: list, initial_capital: float) -> dict:
    """
    Calculate comprehensive performance metrics.

    Args:
        equity_curve: List of equity values over time
        trades: List of completed trades
        initial_capital: Starting capital

    Returns:
        Dictionary of performance metrics
    """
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

    # Risk/Reward ratio (average win / average loss)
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

    # Average drawdown
    avg_dd = np.mean(drawdowns) if drawdowns else 0

    # Expectancy (average profit per trade)
    expectancy = total_pnl / len(completed) if completed else 0

    # Trade duration (if available)
    durations = []
    for t in completed:
        if 'entry_time' in t and 'exit_time' in t:
            duration = (t['exit_time'] - t['entry_time'])
            # Convert to hours
            duration_hours = duration.total_seconds() / 3600 if hasattr(duration, 'total_seconds') else 0
            durations.append(duration_hours)

    avg_trade_duration = np.mean(durations) if durations else 0

    # Sharpe-like ratio (simplified - using trade returns)
    if len(completed) > 1:
        returns = [t['return_pct'] for t in completed if 'return_pct' in t]
        if returns:
            sharpe = np.mean(returns) / np.std(returns) if np.std(returns) > 0 else 0
        else:
            sharpe = 0
    else:
        sharpe = 0

    return {
        # Returns
        'total_pnl': total_pnl,
        'total_return_pct': total_return,
        'final_equity': final_equity,

        # Trade statistics
        'total_trades': len(completed),
        'winning_trades': len(wins),
        'losing_trades': len(losses),
        'win_rate': win_rate,

        # Profit/Loss
        'avg_win': avg_win,
        'avg_loss': avg_loss,
        'max_win': max_win,
        'max_loss': max_loss,
        'gross_profit': gross_profit,
        'gross_loss': gross_loss,

        # Performance ratios
        'profit_factor': profit_factor,
        'rr_ratio': rr_ratio,
        'expectancy': expectancy,

        # Risk metrics
        'max_drawdown': max_dd,
        'max_drawdown_pct': max_dd_pct,
        'avg_drawdown_pct': avg_dd,
        'sharpe_ratio': sharpe,

        # Other
        'avg_trade_duration_hours': avg_trade_duration,
    }


def print_report(metrics: dict, initial_capital: float, leverage: float):
    """Print comprehensive backtest report."""
    print("\n" + "="*80)
    print("📊 COMPREHENSIVE BACKTEST REPORT")
    print("="*80)

    # Overview
    print("\n💰 PERFORMANCE OVERVIEW")
    print("-" * 80)
    print(f"  Initial Capital:        ${initial_capital:,.2f}")
    print(f"  Final Equity:           ${metrics['final_equity']:,.2f}")
    print(f"  Total P&L:              ${metrics['total_pnl']:,.2f}")
    print(f"  Total Return:           {metrics['total_return_pct']:.2f}%")
    print(f"  Leverage:               {leverage}x")

    # Trade Statistics
    print("\n📈 TRADE STATISTICS")
    print("-" * 80)
    print(f"  Total Trades:           {metrics['total_trades']}")
    print(f"  Winning Trades:         {metrics['winning_trades']} ({metrics['win_rate']:.1f}%)")
    print(f"  Losing Trades:          {metrics['losing_trades']} ({100 - metrics['win_rate']:.1f}%)")
    print(f"  Avg Trade Duration:     {metrics['avg_trade_duration_hours']:.1f} hours")

    # Win/Loss Analysis
    print("\n💵 WIN/LOSS ANALYSIS")
    print("-" * 80)
    print(f"  Average Win:            ${metrics['avg_win']:,.2f}")
    print(f"  Average Loss:           ${metrics['avg_loss']:,.2f}")
    print(f"  Max Win:                ${metrics['max_win']:,.2f}")
    print(f"  Max Loss:               ${metrics['max_loss']:,.2f}")
    print(f"  Gross Profit:           ${metrics['gross_profit']:,.2f}")
    print(f"  Gross Loss:             ${metrics['gross_loss']:,.2f}")

    # Performance Ratios
    print("\n📊 PERFORMANCE RATIOS")
    print("-" * 80)
    pf_display = f"{metrics['profit_factor']:.2f}" if metrics['profit_factor'] != float('inf') else "∞"
    rr_display = f"{metrics['rr_ratio']:.2f}" if metrics['rr_ratio'] != float('inf') else "∞"
    print(f"  Profit Factor:          {pf_display}")
    print(f"  Risk/Reward Ratio:      {rr_display}")
    print(f"  Expectancy:             ${metrics['expectancy']:.2f} per trade")
    print(f"  Sharpe Ratio:           {metrics['sharpe_ratio']:.2f}")

    # Risk Metrics
    print("\n⚠️  RISK METRICS")
    print("-" * 80)
    print(f"  Max Drawdown:           ${metrics['max_drawdown']:,.2f} ({metrics['max_drawdown_pct']:.2f}%)")
    print(f"  Avg Drawdown:           {metrics['avg_drawdown_pct']:.2f}%")

    # Rating
    print("\n🎯 STRATEGY RATING")
    print("-" * 80)

    # Calculate overall score
    score = 0
    comments = []

    # Profit Factor (Good > 2.0, Excellent > 3.0)
    if metrics['profit_factor'] >= 3.0:
        score += 25
        comments.append("✅ Excellent profit factor (>3.0)")
    elif metrics['profit_factor'] >= 2.0:
        score += 20
        comments.append("✅ Good profit factor (>2.0)")
    elif metrics['profit_factor'] >= 1.5:
        score += 15
        comments.append("⚠️  Acceptable profit factor (>1.5)")
    else:
        comments.append("❌ Low profit factor (<1.5)")

    # Win Rate (Good > 50%, Excellent > 60%)
    if metrics['win_rate'] >= 60:
        score += 25
        comments.append("✅ Excellent win rate (>60%)")
    elif metrics['win_rate'] >= 50:
        score += 20
        comments.append("✅ Good win rate (>50%)")
    elif metrics['win_rate'] >= 40:
        score += 15
        comments.append("⚠️  Acceptable win rate (>40%)")
    else:
        comments.append("❌ Low win rate (<40%)")

    # Risk/Reward (Good > 1.5, Excellent > 2.0)
    if metrics['rr_ratio'] != float('inf'):
        if metrics['rr_ratio'] >= 2.0:
            score += 25
            comments.append("✅ Excellent risk/reward ratio (>2.0)")
        elif metrics['rr_ratio'] >= 1.5:
            score += 20
            comments.append("✅ Good risk/reward ratio (>1.5)")
        elif metrics['rr_ratio'] >= 1.0:
            score += 15
            comments.append("⚠️  Acceptable risk/reward ratio (>1.0)")
        else:
            comments.append("❌ Poor risk/reward ratio (<1.0)")

    # Max Drawdown (Good < 20%, Excellent < 10%)
    if metrics['max_drawdown_pct'] < 10:
        score += 25
        comments.append("✅ Excellent drawdown control (<10%)")
    elif metrics['max_drawdown_pct'] < 20:
        score += 20
        comments.append("✅ Good drawdown control (<20%)")
    elif metrics['max_drawdown_pct'] < 30:
        score += 15
        comments.append("⚠️  Acceptable drawdown (<30%)")
    else:
        comments.append("❌ High drawdown (>30%)")

    print(f"  Overall Score:          {score}/100")
    print()
    for comment in comments:
        print(f"  {comment}")

    print("\n" + "="*80)


def main():
    """Main execution function."""
    print("="*80)
    print("🚀 45s SUPERTREND STRATEGY BACKTEST")
    print("="*80)

    # Load market data
    print("\n📂 Loading market data...")
    data_dir = Path(__file__).parent / "data"
    parquet_files = glob.glob(str(data_dir / "xauusd_1min_*.parquet"))

    if not parquet_files:
        print("❌ No data files found in data/ directory!")
        print("   Please ensure data file exists: data/xauusd_1min_*.parquet")
        return

    parquet_file = parquet_files[0]
    print(f"   Loading from: {Path(parquet_file).name}")

    df = pl.read_parquet(parquet_file)
    print(f"   Loaded {len(df):,} candles")

    # Ensure timestamp column is datetime
    if df['timestamp'].dtype != pl.Datetime:
        df = df.with_columns([
            pl.col('timestamp').cast(pl.Datetime)
        ])

    print(f"   Date range: {df['timestamp'].min()} to {df['timestamp'].max()}")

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

    print(f"   Initial Capital: ${initial_capital:.2f}")
    print(f"   Leverage: {leverage}x")
    print(f"   Commission: ${commission} per contract (entry + exit)")

    # Run backtest
    print("\n🔄 Running backtest...")
    start_date = '2026-01-12'  # Match TradingView test period
    equity_curve, trades = strategy.run_backtest(df, start_date=start_date)

    # Calculate metrics
    print("\n📊 Calculating performance metrics...")
    metrics = calculate_metrics(equity_curve, trades, initial_capital)

    # Print detailed report
    print_report(metrics, initial_capital, leverage)

    # Show first few trades
    completed = [t for t in trades if 'pnl' in t]
    if completed:
        print("\n📝 FIRST 5 TRADES")
        print("-" * 80)
        for i, trade in enumerate(completed[:5], 1):
            entry_time = trade['entry_time'].strftime('%Y-%m-%d %H:%M') if hasattr(trade['entry_time'], 'strftime') else str(trade['entry_time'])
            exit_time = trade['exit_time'].strftime('%Y-%m-%d %H:%M') if hasattr(trade['exit_time'], 'strftime') else str(trade['exit_time'])
            print(f"  #{i}: {entry_time} → {exit_time}")
            print(f"      Entry: ${trade['entry_price']:.2f}, Exit: ${trade['exit_price']:.2f}")
            print(f"      P&L: ${trade['pnl']:.2f} ({trade['return_pct']:.2f}%)")

    print("\n" + "="*80)
    print("✅ Backtest complete!")
    print("="*80)


if __name__ == "__main__":
    main()
