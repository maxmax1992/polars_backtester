"""
Technical indicators for backtesting strategies.

This module provides two main approaches for calculating indicators:

1. **Polars-based indicators** (preferred for new code):
   - Fast, vectorized operations using Polars expressions
   - Clean, functional API
   - Modules: trend, momentum, volatility

2. **NumPy-based PineScript indicators** (for reverse-engineering TradingView strategies):
   - Matches TradingView PineScript implementations exactly
   - Use `TA` class or `ta` singleton from pinescript module

Usage Examples:
    ```python
    import polars as pl
    from capital_backtesting.indicators import ta, add_supertrend, add_dmi

    # Polars-based (preferred)
    df = df.with_columns([
        ta.sma(pl.col("close"), 900).alias("sma_900"),
        ta.atr(pl.col("high"), pl.col("low"), pl.col("close"), 14).alias("atr_14"),
    ])

    df = add_supertrend(df, factor=2.0, atr_period=14, suffix="_1")
    df = add_dmi(df, period=28)

    # NumPy-based PineScript (for reverse-engineering)
    from capital_backtesting.indicators.pinescript import TA

    atr_values = TA.atr(high_np, low_np, close_np, 14)
    st_values, st_dir = TA.supertrend(high_np, low_np, close_np, 2.0, 14)
    ```
"""

from capital_backtesting.indicators.base import hl2, rma, true_range
from capital_backtesting.indicators.momentum import add_dmi, dmi_adx_calc, rsi
from capital_backtesting.indicators.trend import add_supertrend, ema, sma, supertrend_calc
from capital_backtesting.indicators.volatility import atr, atr_bands

__all__ = [
    # Base utilities
    "rma",
    "true_range",
    "hl2",
    # Volatility
    "atr",
    "atr_bands",
    # Trend
    "sma",
    "ema",
    "supertrend_calc",
    "add_supertrend",
    # Momentum
    "dmi_adx_calc",
    "add_dmi",
    "rsi",
    # Convenience class
    "ta",
]


class TA:
    """
    Technical Analysis indicators class providing a convenient interface.

    This class provides static methods for all indicators, matching the
    original Pine Script-like API while using Polars expressions internally.

    All methods return Polars expressions that can be used in with_columns()
    or other Polars operations.

    Example:
        ```python
        from src.indicators import ta
        import polars as pl

        df = df.with_columns([
            ta.sma(pl.col("close"), 900).alias("sma_900"),
            ta.atr(pl.col("high"), pl.col("low"), pl.col("close"), 14).alias("atr"),
        ])
        ```
    """

    # Volatility indicators
    atr = staticmethod(atr)
    atr_bands = staticmethod(atr_bands)

    # Trend indicators
    sma = staticmethod(sma)
    ema = staticmethod(ema)

    # Momentum indicators
    rsi = staticmethod(rsi)

    # Helper functions for complex stateful indicators
    supertrend = staticmethod(add_supertrend)
    dmi = staticmethod(add_dmi)

    # Base utilities
    true_range = staticmethod(true_range)
    rma = staticmethod(rma)
    hl2 = staticmethod(hl2)


# Create singleton instance for convenient usage (backward compatibility)
ta = TA()
