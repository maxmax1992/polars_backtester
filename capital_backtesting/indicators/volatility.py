"""
Volatility-based technical indicators using Polars expressions.

Includes ATR and related volatility measures.
"""

import polars as pl

from .base import rma, true_range


def atr(high: pl.Expr, low: pl.Expr, close: pl.Expr, period: int = 14) -> pl.Expr:
    """
    Calculate Average True Range (ATR) using Wilder's smoothing method.

    ATR measures market volatility by calculating the average of true ranges
    over a specified period using RMA (exponential moving average with alpha=1/period).

    This matches TradingView's ta.atr() implementation exactly.

    Args:
        high: High prices expression
        low: Low prices expression
        close: Close prices expression
        period: ATR period (default: 14)

    Returns:
        Polars expression for ATR values

    Example:
        ```python
        df = df.with_columns(
            atr(pl.col("high"), pl.col("low"), pl.col("close"), 14).alias("atr_14")
        )
        ```
    """
    tr = true_range(high, low, close)
    return rma(tr, period)


def atr_bands(
    high: pl.Expr,
    low: pl.Expr,
    close: pl.Expr,
    period: int = 14,
    multiplier: float = 2.0,
    basis: str = "hl2",
) -> tuple[pl.Expr, pl.Expr]:
    """
    Calculate ATR-based bands (used in indicators like Supertrend).

    Args:
        high: High prices expression
        low: Low prices expression
        close: Close prices expression
        period: ATR period (default: 14)
        multiplier: ATR multiplier for bands (default: 2.0)
        basis: Basis for bands - "hl2", "close", "sma" (default: "hl2")

    Returns:
        Tuple of (upper_band, lower_band) as Polars expressions

    Example:
        ```python
        upper, lower = atr_bands(
            pl.col("high"), pl.col("low"), pl.col("close"), 14, 2.0
        )
        df = df.with_columns(upper.alias("upper"), lower.alias("lower"))
        ```
    """
    atr_value = atr(high, low, close, period)

    if basis == "hl2":
        basis_line = (high + low) / 2
    elif basis == "close":
        basis_line = close
    elif basis == "sma":
        basis_line = close.rolling_mean(period)
    else:
        raise ValueError(f"Invalid basis: {basis}. Use 'hl2', 'close', or 'sma'")

    upper_band = basis_line + (multiplier * atr_value)
    lower_band = basis_line - (multiplier * atr_value)

    return upper_band, lower_band
