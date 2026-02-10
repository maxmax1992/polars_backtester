# CV Performance Analysis - Why It's Slow

## Current CV Structure (Expanding Window Backtest)

```
Training Data: 471 days (2024-06-25 to 2025-10-09)

Fold 1: Backtest on 157 days  (155,255 candles)
Fold 2: Backtest on 314 days  (303,454 candles)
Fold 3: Backtest on 471 days  (458,572 candles)
```

## Performance Breakdown

### Per Trial Computation

Each trial runs 3 backtests:
- Fold 1: ~157 days = ~155K candles
- Fold 2: ~314 days = ~303K candles
- Fold 3: ~471 days = ~459K candles

**Total per trial**: 917K candles processed

### Time Estimates

Assuming ~1 second per 150K candles:
- Fold 1: ~1.0 seconds
- Fold 2: ~2.0 seconds
- Fold 3: ~3.0 seconds

**Per trial**: ~6 seconds
**10 trials**: ~60 seconds (1 minute)

But with indicator calculation overhead:
- **Per trial**: ~15-20 seconds
- **10 trials**: ~2.5-3 minutes

## Why It's Slower Than Expected

### 1. **Expanding Window = More Computation**

With expanding window, Fold 3 processes **full 471 days**:
- 458,572 candles
- Full indicator calculation
- All trade simulations

This is the same as running on the entire training set!

### 2. **Total Candles Processed**

For 10 trials:
```
10 trials × (155K + 303K + 459K) candles
= 10 trials × 917K candles
= 9.17 million candles processed
```

### 3. **Indicator Overhead**

For each fold, we calculate:
- SMA (varying length)
- 3× Supertrend indicators
- ATR for trailing stop

This adds significant overhead, especially on large datasets.

## Optimization Strategies

### Option 1: Reduce Number of Folds

Instead of 3 folds, use 2:
```
Fold 1: Backtest on 0-235 days (first half)
Fold 2: Backtest on 0-471 days (full period)
```

**Speedup**: ~33% faster (2 folds vs 3)

### Option 2: Use Smaller Segments

Instead of expanding window on FULL training data, use segments:
```
Fold 1: Backtest on days 0-157    (first 1/3)
Fold 2: Backtest on days 157-314  (middle 1/3)
Fold 3: Backtest on days 314-471  (last 1/3)
```

**Speedup**: ~50% faster (each fold only 157 days)

**Trade-off**: Loses the benefit of testing with increasing historical data

### Option 3: Reduce Data Size

Use only recent data for optimization:
```
Training: Last 6 months (180 days) instead of 471 days
Fold 1: 0-60 days
Fold 2: 0-120 days
Fold 3: 0-180 days
```

**Speedup**: ~60% faster

**Trade-off**: Less historical data for optimization

### Option 4: Increase n_jobs

Use parallel execution:
```python
optuna_config = OptunaConfig(
    n_trials=10,
    n_jobs=4,  # Run 4 trials in parallel
    ...
)
```

**Speedup**: ~4x faster (with 4 cores)

**Note**: Each trial still runs sequentially through its 3 folds

## Recommended Approach

For fast iteration during development:
```python
# Quick test (30 seconds)
optuna_config = OptunaConfig(
    n_trials=5,           # Fewer trials
    cv_n_splits=2,        # Only 2 folds
    n_jobs=2,            # Parallel
    train_start_date="2025-04-01",  # Recent 6 months only
    train_end_date="2025-10-09",
    ...
)
```

For production optimization:
```python
# Full optimization (3-5 minutes)
optuna_config = OptunaConfig(
    n_trials=50,          # More trials
    cv_n_splits=3,        # 3 folds (default)
    n_jobs=4,            # Parallel
    # Use full training data
    ...
)
```

## Current Performance

With current settings (10 trials, 3 folds, 471 days):
- **Expected time**: 2-3 minutes
- **Per trial**: ~15-20 seconds
- **Total candles**: 9.17 million

This is **reasonable** for hyperparameter optimization with CV!

## Alternative: Use Test Set Size to Limit Fold Size

We could modify `cv_test_size_days` to limit each fold:
```python
cv_test_size_days=90  # Limit each fold to max 90 days
```

But this defeats the purpose of **expanding window** testing!
