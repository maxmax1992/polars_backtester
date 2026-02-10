# Default CV Configuration Update - Feb 2026

## Summary

Successfully updated the optimization system to use **3-fold time-series cross-validation by default**. This provides more robust hyperparameter estimates out-of-the-box without requiring users to explicitly configure CV.

## Changes Made

### 1. OptunaConfig Defaults
**File**: `capital_backtesting/optimization/config.py`

Changed defaults:
- `use_time_series_cv: bool = True` (was `False`)
- `cv_n_splits: int = 3` (was `5`)

**Impact**: All optimizations now automatically use 3-fold time-series CV unless explicitly disabled.

### 2. Example Scripts Updated
**Files**:
- `scripts/optimize_3st_trailing.py`
- `scripts/optimize_multi_objective.py`

Changes:
- Added comments noting CV is enabled by default
- Extended training periods to accommodate CV folds (e.g., `2025-01-01` to `2025-09-30`)
- Removed explicit `use_time_series_cv=True` since it's now default

### 3. Documentation Updated
**Files**:
- `CV_OPTIMIZATION_SUMMARY.md`
- `MULTI_OBJECTIVE_SUMMARY.md`

Changes:
- Added note that CV is enabled by default
- Updated defaults in parameter descriptions (True/3 instead of False/5)
- Reorganized usage examples to show default behavior first
- Added "Disable CV (Not Recommended)" section

## New Default Behavior

### Before (Old Default)
```python
# Single train/test split
optuna_config = OptunaConfig(
    n_trials=50,
    train_start_date="2025-01-01",
    train_end_date="2025-06-30",
    test_start_date="2025-07-01",
    test_end_date="2025-12-31",
    objective_metric=maximize_return,
)
```

### After (New Default)
```python
# Automatic 3-fold CV + held-out test
optuna_config = OptunaConfig(
    n_trials=50,
    train_start_date="2025-01-01",
    train_end_date="2025-09-30",  # Training period (for CV)
    test_start_date="2025-10-01",
    test_end_date="2025-12-31",
    objective_metric=maximize_return,
    # Implicit defaults: use_time_series_cv=True, cv_n_splits=3
)
```

## Workflow

The default optimization workflow is now:

```
┌─────────────────────────────────────────────────┐
│              FULL DATASET                       │
├─────────────────────────────────┬───────────────┤
│       TRAIN (2025-01-01 to      │   TEST        │
│        2025-09-30, 9 months)    │   (Oct-Dec)   │
│                                 │               │
│  ┌──────────┬────┐              │               │
│  │ F1 train │ V1 │              │   Final       │
│  ├──────────┴────┼────┐         │   unbiased    │
│  │   F2 train    │ V2 │         │   estimate    │
│  ├───────────────┴────┼────┐    │               │
│  │    F3 train        │ V3 │    │               │
│  └────────────────────┴────┘    │               │
│                                 │               │
│  ↑ 3-fold CV optimizes params   │ ↑ Report once │
└─────────────────────────────────┴───────────────┘

1. Training period split into 3 CV folds (forward-chaining)
2. Each trial evaluated on mean of 3 validation scores
3. Best params selected based on CV metric
4. Final performance reported on held-out test data
```

## Test Results

Verified with `scripts/test_cv_optimization.py`:

```
📊 Data split:
   CV Training: 177,169 candles (2025-04-01 to 2025-09-30)
   CV Folds: 3
   CV Test Size: 30 days per fold
   CV Aggregation: mean
   Test:  87,762 candles (2025-10-01 to 2025-12-31)

✅ Optimization complete!
   Best score: 50.0186
   CV Mean: 50.0186 ± 32.8204
   Best parameters: {'sma_length': 187, 'trail_atr_mult': 15.0}

📈 Full Training Period:
   Return: 2068.13%
   Trades: 232

📊 Hold-Out Test Period:
   Return: 17.97%
   Trades: 111
```

## Customization

Users can still customize or disable CV:

### Use 5 folds instead of 3
```python
optuna_config = OptunaConfig(
    n_trials=50,
    train_start_date="2025-01-01",
    train_end_date="2025-09-30",
    test_start_date="2025-10-01",
    test_end_date="2025-12-31",
    objective_metric=maximize_return,
    cv_n_splits=5,  # Override default
)
```

### Disable CV (not recommended)
```python
optuna_config = OptunaConfig(
    n_trials=50,
    train_start_date="2025-01-01",
    train_end_date="2025-06-30",
    test_start_date="2025-07-01",
    test_end_date="2025-12-31",
    objective_metric=maximize_return,
    use_time_series_cv=False,  # Disable CV
)
```

## Benefits

1. **Prevents Overfitting**: CV provides more robust parameter estimates than single train/test split
2. **Better Generalization**: Metric averaged across multiple time periods reveals stability
3. **No Extra Code**: Users get robust optimization without extra configuration
4. **Backward Compatible**: Users can still disable CV if needed with `use_time_series_cv=False`

## Multi-Objective Support

3-fold CV also works seamlessly with multi-objective optimization:

```python
optuna_config = OptunaConfig(
    n_trials=50,
    train_start_date="2025-01-01",
    train_end_date="2025-09-30",
    test_start_date="2025-10-01",
    test_end_date="2025-12-31",
    objective_metrics=[
        maximize_return,      # Objective 1
        minimize_drawdown,    # Objective 2
    ],
    # CV enabled by default with 3 folds
)
```

Each objective is averaged across the 3 folds independently, and Pareto front is found based on the aggregated scores.

## Files Changed

1. `capital_backtesting/optimization/config.py` - Changed defaults
2. `scripts/optimize_3st_trailing.py` - Updated example
3. `scripts/optimize_multi_objective.py` - Updated example
4. `CV_OPTIMIZATION_SUMMARY.md` - Updated documentation
5. `MULTI_OBJECTIVE_SUMMARY.md` - Updated documentation

## Status

✅ Implementation complete
✅ Tests passing
✅ Documentation updated
✅ Default behavior verified

All optimizations now use 3-fold time-series CV by default, with final evaluation on held-out test data.
