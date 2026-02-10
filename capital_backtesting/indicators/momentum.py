"""
Momentum-based technical indicators using Polars expressions.

Includes DMI, ADX, and related momentum indicators.
"""

import polars as pl

from .base import rma
from .volatility import atr


def dmi_adx_calc(df: pl.DataFrame, period: int = 14) -> pl.DataFrame:
    """
    Calculate DMI (Directional Movement Index) and ADX indicators.

    Returns directional indicators (DI+, DI-) and the Average Directional Index (ADX).
    This matches TradingView's ta.dmi() implementation.

    Args:
        df: DataFrame with 'high', 'low', 'close' columns
        period: DMI/ADX period (default: 14)

    Returns:
        DataFrame with added 'di_plus', 'di_minus', and 'adx' columns

    Example:
        ```python
        df = dmi_adx_calc(df, period=28)
        # df now has 'di_plus', 'di_minus', and 'adx' columns
        ```
    """
    # Calculate directional movements
    df = df.with_columns(
        [
            (pl.col("high") - pl.col("high").shift(1)).alias("_up_move"),
            (pl.col("low").shift(1) - pl.col("low")).alias("_down_move"),
        ]
    )

    # Determine plus_dm and minus_dm
    df = df.with_columns(
        [
            pl.when((pl.col("_up_move") > pl.col("_down_move")) & (pl.col("_up_move") > 0))
            .then(pl.col("_up_move"))
            .otherwise(0)
            .alias("_plus_dm"),
            pl.when((pl.col("_down_move") > pl.col("_up_move")) & (pl.col("_down_move") > 0))
            .then(pl.col("_down_move"))
            .otherwise(0)
            .alias("_minus_dm"),
        ]
    )

    # Calculate ATR
    df = df.with_columns(atr(pl.col("high"), pl.col("low"), pl.col("close"), period).alias("_atr"))

    # Smooth directional movements using RMA
    df = df.with_columns(
        [
            rma(pl.col("_plus_dm"), period).alias("_plus_dm_smooth"),
            rma(pl.col("_minus_dm"), period).alias("_minus_dm_smooth"),
        ]
    )

    # Calculate Directional Indicators
    df = df.with_columns(
        [
            (100 * pl.col("_plus_dm_smooth") / pl.col("_atr")).alias("di_plus"),
            (100 * pl.col("_minus_dm_smooth") / pl.col("_atr")).alias("di_minus"),
        ]
    )

    # Calculate DX (Directional Index)
    df = df.with_columns(
        (
            100
            * (pl.col("di_plus") - pl.col("di_minus")).abs()
            / (pl.col("di_plus") + pl.col("di_minus") + 1e-10)
        ).alias("_dx")
    )

    # Calculate ADX (smoothed DX using RMA)
    df = df.with_columns(rma(pl.col("_dx"), period).alias("adx"))

    # Drop temporary columns
    df = df.drop(
        [
            "_up_move",
            "_down_move",
            "_plus_dm",
            "_minus_dm",
            "_atr",
            "_plus_dm_smooth",
            "_minus_dm_smooth",
            "_dx",
        ]
    )

    return df


def add_dmi(
    df: pl.DataFrame | pl.LazyFrame,
    period: int = 14,
    suffix: str = "",
) -> pl.DataFrame | pl.LazyFrame:
    """
    Add DMI/ADX indicator columns to a DataFrame or LazyFrame.

    Args:
        df: Input DataFrame or LazyFrame with OHLC data
        period: DMI/ADX period (default: 14)
        suffix: Optional suffix for column names

    Returns:
        DataFrame/LazyFrame with added DMI/ADX columns

    Example:
        ```python
        df = add_dmi(df, period=28)
        # Adds columns: di_plus, di_minus, adx
        ```
    """
    is_lazy = isinstance(df, pl.LazyFrame)

    if is_lazy:
        df = df.collect()

    df = dmi_adx_calc(df, period)

    # Rename columns with suffix if provided
    if suffix:
        df = df.rename(
            {
                "di_plus": f"di_plus{suffix}",
                "di_minus": f"di_minus{suffix}",
                "adx": f"adx{suffix}",
            }
        )

    if is_lazy:
        return df.lazy()

    return df


def rsi(data: pl.Expr, period: int = 14) -> pl.Expr:
    """
    Calculate Relative Strength Index (RSI).

    Args:
        data: Data expression (typically close price)
        period: RSI period (default: 14)

    Returns:
        Polars expression for RSI values (0-100)

    Example:
        ```python
        df = df.with_columns(
            rsi(pl.col("close"), 14).alias("rsi_14")
        )
        ```
    """
    delta = data.diff()

    gain = pl.when(delta > 0).then(delta).otherwise(0)
    loss = pl.when(delta < 0).then(-delta).otherwise(0)

    avg_gain = rma(gain, period)
    avg_loss = rma(loss, period)

    rs = avg_gain / (avg_loss + 1e-10)
    rsi_val = 100 - (100 / (1 + rs))

    return rsi_val
