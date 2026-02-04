#!/usr/bin/env python3
"""
Export backtest results to CSV files for analysis and visualization.
"""

import pandas as pd
from pathlib import Path
from datetime import datetime
from typing import List, Dict


def export_to_csv(equity_curve: List[float],
                  trades: List[Dict],
                  timestamps: List,
                  output_prefix: str = "backtest") -> tuple[str, str]:
    """
    Export equity curve and trades to CSV files.

    Args:
        equity_curve: List of equity values over time
        trades: List of trade dictionaries
        timestamps: List of timestamps corresponding to equity curve
        output_prefix: Prefix for output filenames

    Returns:
        Tuple of (equity_csv_path, trades_csv_path)
    """
    results_dir = Path(__file__).parent / "results"
    results_dir.mkdir(exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # Export equity curve
    equity_df = pd.DataFrame({
        'timestamp': timestamps[:len(equity_curve)],
        'equity': equity_curve
    })

    equity_path = results_dir / f"{output_prefix}_equity_{timestamp}.csv"
    equity_df.to_csv(equity_path, index=False)
    print(f"   💾 Equity curve saved: {equity_path.name}")

    # Export trades
    completed_trades = [t for t in trades if 'pnl' in t]

    if completed_trades:
        trades_df = pd.DataFrame(completed_trades)

        # Ensure datetime columns are properly formatted
        if 'entry_time' in trades_df.columns:
            trades_df['entry_time'] = pd.to_datetime(trades_df['entry_time'])
        if 'exit_time' in trades_df.columns:
            trades_df['exit_time'] = pd.to_datetime(trades_df['exit_time'])

        # Calculate additional metrics
        trades_df['duration_hours'] = (
            (trades_df['exit_time'] - trades_df['entry_time']).dt.total_seconds() / 3600
        )
        trades_df['cumulative_pnl'] = trades_df['pnl'].cumsum()

        # Reorder columns for better readability
        column_order = [
            'trade_num', 'entry_time', 'exit_time', 'duration_hours',
            'entry_price', 'exit_price', 'position_size', 'position_value',
            'pnl', 'return_pct', 'cumulative_pnl', 'equity_before', 'equity_after'
        ]

        # Only include columns that exist
        column_order = [col for col in column_order if col in trades_df.columns]
        trades_df = trades_df[column_order]

        trades_path = results_dir / f"{output_prefix}_trades_{timestamp}.csv"
        trades_df.to_csv(trades_path, index=False)
        print(f"   💾 Trades saved: {trades_path.name}")
    else:
        trades_path = None
        print("   ⚠️  No completed trades to save")

    return str(equity_path), str(trades_path) if trades_path else None
