# Technical Indicators Package

A sophisticated, high-performance technical analysis indicators library built with Polars expressions.

## Features

- **Polars-Native**: All indicators use Polars expressions for optimal performance
- **Lazy Evaluation**: Supports both DataFrame and LazyFrame workflows
- **Type-Safe**: Fully typed with proper type hints
- **Modular Design**: Organized by indicator category (trend, volatility, momentum)
- **TradingView Compatible**: Matches Pine Script ta.* implementations exactly

## Structure

```
src/indicators/
├── __init__.py       # Main API and convenience class
├── base.py           # Core utilities (RMA, true range, HL2)
├── volatility.py     # ATR and volatility-based indicators
├── trend.py          # SMA, EMA, Supertrend
└── momentum.py       # DMI, ADX, RSI
```

## Usage

### Quick Start

```python
import polars as pl
from src.indicators import ta, add_supertrend, add_dmi

# Load OHLCV data
df = pl.scan_parquet("data/*.parquet").collect()

# Add indicators using expressions
df = df.with_columns([
    ta.sma(pl.col("close"), 900).alias("sma_900"),
    ta.atr(pl.col("high"), pl.col("low"), pl.col("close"), 14).alias("atr_14"),
    ta.rsi(pl.col("close"), 14).alias("rsi_14"),
])

# Add complex indicators using helper functions
df = add_supertrend(df, factor=2.0, atr_period=14, suffix="_1")
df = add_dmi(df, period=28)

# Use in conditions
df = df.with_columns([
    (pl.col("close") > pl.col("sma_900")).alias("above_sma"),
    (pl.col("st_direction_1") == -1).alias("bullish_trend"),
    (pl.col("adx") >= 25).alias("not_consolidating"),
])
```

### Indicator Categories

#### Volatility (volatility.py)

**ATR - Average True Range**
```python
# Using expression
df = df.with_columns(
    ta.atr(pl.col("high"), pl.col("low"), pl.col("close"), 14).alias("atr_14")
)
```

**ATR Bands**
```python
upper, lower = ta.atr_bands(
    pl.col("high"), pl.col("low"), pl.col("close"),
    period=14, multiplier=2.0, basis="hl2"
)
df = df.with_columns([
    upper.alias("upper_band"),
    lower.alias("lower_band")
])
```

#### Trend (trend.py)

**SMA - Simple Moving Average**
```python
df = df.with_columns(
    ta.sma(pl.col("close"), 900).alias("sma_900")
)
```

**EMA - Exponential Moving Average**
```python
df = df.with_columns(
    ta.ema(pl.col("close"), 20).alias("ema_20")
)
```

**Supertrend**
```python
# Add multiple Supertrends with different parameters
df = add_supertrend(df, factor=2.0, atr_period=14, suffix="_1")
df = add_supertrend(df, factor=4.0, atr_period=20, suffix="_2")
df = add_supertrend(df, factor=7.0, atr_period=30, suffix="_3")

# Creates columns:
# - supertrend_1, st_direction_1
# - supertrend_2, st_direction_2
# - supertrend_3, st_direction_3

# Direction: -1 = bullish (price above), 1 = bearish (price below)
```

#### Momentum (momentum.py)

**DMI/ADX - Directional Movement Index**
```python
df = add_dmi(df, period=28)

# Creates columns: di_plus, di_minus, adx
# Use for trend strength and consolidation filtering
```

**RSI - Relative Strength Index**
```python
df = df.with_columns(
    ta.rsi(pl.col("close"), 14).alias("rsi_14")
)
```

### Base Utilities (base.py)

**RMA - Rolling Moving Average (Wilder's Smoothing)**
```python
# Used internally by ATR, ADX, etc.
from src.indicators import rma

df = df.with_columns(
    rma(pl.col("close"), 14).alias("rma_14")
)
```

**True Range**
```python
from src.indicators import true_range

df = df.with_columns(
    true_range(pl.col("high"), pl.col("low"), pl.col("close")).alias("tr")
)
```

## API Design Principles

### 1. Expression-First
Most indicators return Polars expressions that can be chained:

```python
df = df.with_columns([
    ta.sma(pl.col("close"), 20).alias("sma_20"),
    ta.ema(pl.col("close"), 20).alias("ema_20"),
    ta.atr(pl.col("high"), pl.col("low"), pl.col("close"), 14).alias("atr"),
])
```

### 2. Helper Functions for Stateful Indicators
Indicators requiring sequential state (Supertrend, DMI) use helper functions:

```python
# These modify the DataFrame in place
df = add_supertrend(df, factor=2.0, atr_period=14)
df = add_dmi(df, period=14)
```

### 3. Lazy-Frame Compatible
All helpers detect and preserve LazyFrame status:

```python
lf = pl.scan_parquet("data/*.parquet")
lf = add_supertrend(lf, factor=2.0, atr_period=14)
# lf remains a LazyFrame
```

### 4. Backward Compatible
Singleton `ta` instance provides familiar interface:

```python
from src.indicators import ta

# Works like old ta.* namespace
df = df.with_columns(
    ta.sma(pl.col("close"), 900).alias("sma_900")
)
```

## Performance Benefits

**Polars vs NumPy:**
- ✅ **Lazy evaluation**: Defers computation until needed
- ✅ **Query optimization**: Polars optimizes the full pipeline
- ✅ **Parallel execution**: Utilizes multiple cores automatically
- ✅ **Memory efficient**: Processes data in chunks when needed
- ✅ **Type safety**: Compile-time type checking

**Example:**
```python
# Old NumPy approach (eager, single-threaded)
close_np = df["close"].to_numpy()
sma_np = ta_old.sma(close_np, 900)

# New Polars approach (lazy, optimized, parallel)
df = df.with_columns(
    ta.sma(pl.col("close"), 900).alias("sma_900")
)
```

## Migration Guide

### From Old pinescript_indicators.py

**Before:**
```python
from src.pinescript_indicators import ta
import numpy as np

close = df["close"].to_numpy()
high = df["high"].to_numpy()
low = df["low"].to_numpy()

sma = ta.sma(close, 900)
atr_val = ta.atr(high, low, close, 14)
st, st_dir = ta.supertrend(high, low, close, 2.0, 14)
di_plus, di_minus, adx = ta.dmi(high, low, close, 28)
```

**After:**
```python
from src.indicators import ta, add_supertrend, add_dmi

# Keep data in Polars
df = df.with_columns([
    ta.sma(pl.col("close"), 900).alias("sma_900"),
    ta.atr(pl.col("high"), pl.col("low"), pl.col("close"), 14).alias("atr_14"),
])

df = add_supertrend(df, factor=2.0, atr_period=14)
df = add_dmi(df, period=28)

# Extract to NumPy only when needed
sma = df["sma_900"].to_numpy()
```

## Testing

The indicators have been validated to match TradingView's Pine Script implementations exactly:

```bash
# Run indicator tests
uv run python test_indicators.py
```

## Contributing

When adding new indicators:

1. Follow the modular structure (place in appropriate category file)
2. Use Polars expressions wherever possible
3. Add type hints
4. Include docstrings with examples
5. Match Pine Script behavior for compatibility
6. Add tests comparing to TradingView output
