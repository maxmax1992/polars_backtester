"""
Base utilities and helpers for Polars-based technical indicators.

This module provides common functions used across different indicator types.
"""

import polars as pl


def rma(series: pl.Expr, period: int) -> pl.Expr:
    """
    Calculate RMA (Rolling Moving Average) - Wilder's smoothing method.

    This is equivalent to exponential moving average with alpha = 1/period.
    Used in Pine Script for ATR, ADX, and other indicators.

    Args:
        series: Polars expression for the data series
        period: Smoothing period

    Returns:
        Polars expression for RMA values
    """
    alpha = 1.0 / period
    return series.ewm_mean(alpha=alpha, adjust=False, ignore_nulls=False)


def true_range(high: pl.Expr, low: pl.Expr, close: pl.Expr) -> pl.Expr:
    """
    Calculate True Range for a given bar.

    True Range is the maximum of:
    - Current high - current low
    - Abs(current high - previous close)
    - Abs(current low - previous close)

    Args:
        high: High prices expression
        low: Low prices expression
        close: Close prices expression

    Returns:
        Polars expression for True Range
    """
    prev_close = close.shift(1)

    high_low = high - low
    high_prev_close = (high - prev_close).abs()
    low_prev_close = (low - prev_close).abs()

    # True Range is the maximum of the three components
    tr = pl.max_horizontal(high_low, high_prev_close, low_prev_close)

    # Fill first value with high-low (no previous close)
    return tr.fill_null(high_low)


def hl2(high: pl.Expr, low: pl.Expr) -> pl.Expr:
    """
    Calculate HL2 - average of high and low.

    Args:
        high: High prices expression
        low: Low prices expression

    Returns:
        Polars expression for HL2
    """
    return (high + low) / 2
