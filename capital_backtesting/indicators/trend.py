"""
Trend-following technical indicators using Polars expressions.

Includes SMA, Supertrend, and related trend indicators.
"""

import polars as pl

from .volatility import atr


def sma(data: pl.Expr, period: int) -> pl.Expr:
    """
    Calculate Simple Moving Average (SMA).

    Args:
        data: Data expression (typically close price)
        period: SMA period

    Returns:
        Polars expression for SMA values

    Example:
        ```python
        df = df.with_columns(
            sma(pl.col("close"), 900).alias("sma_900")
        )
        ```
    """
    return data.rolling_mean(window_size=period, min_periods=1)


def ema(data: pl.Expr, period: int) -> pl.Expr:
    """
    Calculate Exponential Moving Average (EMA).

    Args:
        data: Data expression (typically close price)
        period: EMA period

    Returns:
        Polars expression for EMA values

    Example:
        ```python
        df = df.with_columns(
            ema(pl.col("close"), 20).alias("ema_20")
        )
        ```
    """
    return data.ewm_mean(span=period, adjust=False)


def supertrend_calc(df: pl.DataFrame, factor: float, atr_period: int) -> pl.DataFrame:
    """
    Calculate Supertrend indicator matching TradingView's ta.supertrend().

    This is a helper function that operates on a DataFrame and returns columns
    for supertrend value and direction. It requires sequential processing for
    the state-dependent final bands.

    Args:
        df: DataFrame with 'high', 'low', 'close' columns
        factor: ATR multiplier
        atr_period: ATR calculation period

    Returns:
        DataFrame with added 'supertrend' and 'st_direction' columns
        st_direction: 1 = bearish (price below ST), -1 = bullish (price above ST)

    Example:
        ```python
        df = supertrend_calc(df, factor=2.0, atr_period=14)
        # df now has 'supertrend' and 'st_direction' columns
        ```
    """
    # Calculate ATR and basic bands using expressions
    df = df.with_columns(
        [
            atr(pl.col("high"), pl.col("low"), pl.col("close"), atr_period).alias("_atr"),
            ((pl.col("high") + pl.col("low")) / 2).alias("_hl2"),
        ]
    )

    df = df.with_columns(
        [
            (pl.col("_hl2") + (factor * pl.col("_atr"))).alias("_basic_ub"),
            (pl.col("_hl2") - (factor * pl.col("_atr"))).alias("_basic_lb"),
        ]
    )

    # Initialize arrays for stateful calculation
    n = len(df)
    basic_ub = df["_basic_ub"].to_numpy()
    basic_lb = df["_basic_lb"].to_numpy()
    close = df["close"].to_numpy()

    import numpy as np

    final_ub = np.zeros(n)
    final_lb = np.zeros(n)
    direction = np.ones(n, dtype=np.int8)
    supertrend_val = np.zeros(n)

    # Initialize first values
    final_ub[0] = basic_ub[0]
    final_lb[0] = basic_lb[0]

    # Sequential calculation for state-dependent bands
    for i in range(1, n):
        # Final upper band
        if basic_ub[i] < final_ub[i - 1] or close[i - 1] > final_ub[i - 1]:
            final_ub[i] = basic_ub[i]
        else:
            final_ub[i] = final_ub[i - 1]

        # Final lower band
        if basic_lb[i] > final_lb[i - 1] or close[i - 1] < final_lb[i - 1]:
            final_lb[i] = basic_lb[i]
        else:
            final_lb[i] = final_lb[i - 1]

        # Direction (Pine Script convention: 1 = bearish, -1 = bullish)
        if close[i] > final_ub[i]:
            direction[i] = -1  # Bullish
        elif close[i] < final_lb[i]:
            direction[i] = 1  # Bearish
        else:
            direction[i] = direction[i - 1]

        # Supertrend value
        if direction[i] == -1:
            supertrend_val[i] = final_lb[i]
        else:
            supertrend_val[i] = final_ub[i]

    # Add results to DataFrame
    df = df.with_columns(
        [
            pl.Series("supertrend", supertrend_val),
            pl.Series("st_direction", direction),
        ]
    )

    # Drop temporary columns
    df = df.drop(["_atr", "_hl2", "_basic_ub", "_basic_lb"])

    return df


def add_supertrend(
    df: pl.DataFrame | pl.LazyFrame,
    factor: float,
    atr_period: int,
    suffix: str = "",
) -> pl.DataFrame | pl.LazyFrame:
    """
    Add Supertrend indicator columns to a DataFrame or LazyFrame.

    Args:
        df: Input DataFrame or LazyFrame with OHLC data
        factor: ATR multiplier
        atr_period: ATR calculation period
        suffix: Optional suffix for column names (e.g., "_1", "_2")

    Returns:
        DataFrame/LazyFrame with added supertrend columns

    Example:
        ```python
        # Add multiple Supertrends
        df = add_supertrend(df, factor=2.0, atr_period=14, suffix="_1")
        df = add_supertrend(df, factor=4.0, atr_period=20, suffix="_2")
        ```
    """
    is_lazy = isinstance(df, pl.LazyFrame)

    if is_lazy:
        df = df.collect()

    df = supertrend_calc(df, factor, atr_period)

    # Rename columns with suffix if provided
    if suffix:
        df = df.rename(
            {
                "supertrend": f"supertrend{suffix}",
                "st_direction": f"st_direction{suffix}",
            }
        )

    if is_lazy:
        return df.lazy()

    return df
