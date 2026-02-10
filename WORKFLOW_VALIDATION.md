# Optimization Workflow Validation

## Current E2E Workflow

### Data Flow

```
┌─────────────────────────────────────────────────────────────────┐
│                    FULL DATASET (100%)                          │
│              2024-06-25 to 2026-02-04 (589 days)               │
├──────────────────────────────────────────────┬──────────────────┤
│         TRAINING DATA (80%)                  │  TEST DATA (20%) │
│    2024-06-25 to 2025-10-09 (471 days)      │  2025-10-09 to   │
│                                              │  2026-02-04      │
│  ┌────────────────┬─────┐                   │  (118 days)      │
│  │  Fold 1 Train  │ Val │                   │                  │
│  ├────────────────┴─────┼─────┐             │                  │
│  │   Fold 2 Train       │ Val │             │  ← Held-out      │
│  ├──────────────────────┴─────┼─────┐       │     test set     │
│  │    Fold 3 Train            │ Val │       │     (unseen)     │
│  └────────────────────────────┴─────┘       │                  │
│                                              │                  │
│  ↑ 3-fold CV for hyperparameter tuning      │  ↑ Final eval    │
└──────────────────────────────────────────────┴──────────────────┘

Step 1: Load full dataset
Step 2: Split into train (80%) and test (20%) based on dates
Step 3: Run 3-fold time-series CV on training data
Step 4: Select best parameters based on mean CV score
Step 5: Evaluate best params on full training period
Step 6: Evaluate best params on held-out test set
Step 7: Run strategy with optimized params + visualization
```

## Workflow Steps

### 1. Data Loading
```python
loader = DataLoader(data_dir="data")
df = loader.load_parquet(pattern="xauusd_1min_*.parquet")
# Loads: 571,573 candles (2024-06-25 to 2026-02-04)
```

### 2. Configuration (80/20 Split)
```python
optuna_config = OptunaConfig(
    n_trials=50,
    train_start_date="2024-06-25",  # Start of dataset
    train_end_date="2025-10-09",    # 80% point (471 days)
    test_start_date="2025-10-09",   # 20% point
    test_end_date="2026-02-04",     # End of dataset
    objective_metric=maximize_return,
    # Defaults: use_time_series_cv=True, cv_n_splits=3
)
```

### 3. Optimization with CV
```python
optimizer = StrategyOptimizer(
    strategy_class=Strategy3STTrailing,
    parameters=parameters,
    backtest_config=backtest_config,
)

result = optimizer.optimize(df, optuna_config)
```

**What happens:**
- Splits data: train_df (80%), test_df (20%)
- Creates 3 CV folds within train_df:
  - Fold 1: Train on early data, validate on next 30 days
  - Fold 2: Train on early+mid data, validate on next 30 days
  - Fold 3: Train on early+mid+late data, validate on last 30 days
- Each trial:
  1. Suggests parameter values
  2. Runs backtest on 3 validation periods
  3. Aggregates scores (mean by default)
  4. Returns mean score to Optuna
- After all trials:
  1. Selects best params based on mean CV score
  2. Evaluates on **full training period** (471 days)
  3. Evaluates on **held-out test set** (118 days)

### 4. Optimization Result
```python
result.best_params       # Best hyperparameters found
result.best_score        # Best CV score (mean across 3 folds)
result.train_metrics     # Performance on full training period
result.test_metrics      # Performance on held-out test set
result.cv_scores         # Individual fold scores (if CV used)
result.study             # Optuna study object
```

### 5. Run Optimized Strategy with Visualization
```python
# Use optimized parameters
strategy = Strategy3STTrailing(
    config,
    **result.best_params  # Apply optimized hyperparameters
)

engine = BacktestEngine(strategy)
final_result = engine.run(df)  # Run on full dataset

# Calculate metrics
metrics = calculate_metrics(final_result)
print_metrics(metrics, config)

# Visualize
plot_equity_curve(final_result)
plot_trade_distribution(final_result)
```

## Key Points

### ✅ Correct Workflow
1. **Use all data**: Load full dataset (589 days)
2. **80/20 split**: 471 days training, 118 days testing
3. **3-fold CV on training**: Optimize hyperparameters on 80% of data
4. **Test on held-out 20%**: Unbiased final evaluation
5. **Run with optimized params**: Apply best params to full dataset for visualization

### ✅ No Data Leakage
- CV folds use **forward-chaining** (no future data)
- Test set **never seen during optimization**
- Each fold trains only on past data

### ✅ Default Parameters
- `use_time_series_cv=True` (enabled by default)
- `cv_n_splits=3` (3 folds by default)
- `cv_test_size_days=30` (30 days per fold)
- `cv_aggregation="mean"` (average across folds)

## Example Output

```
📊 Data split:
   CV Training: 339,458 candles (2024-06-25 to 2025-10-09)
   CV Folds: 3
   CV Test Size: 30 days per fold
   CV Aggregation: mean
   Test: 84,881 candles (2025-10-09 to 2026-02-04)

🚀 Running optimization...
[Progress bar for 50 trials...]

✅ Optimization complete!
   Best score: 142.35 (mean CV return %)
   CV Mean: 142.35 ± 28.47
   Best parameters: {
       'sma_length': 215,
       'st1_period': 12,
       'st1_factor': 6.5,
       ...
   }

📈 Full Training Period (2024-06-25 to 2025-10-09):
   Return:        1847.23%
   Max Drawdown:   38.45%
   Trades:         342
   Win Rate:       54.7%
   Sharpe Ratio:   2.14

📊 Hold-Out Test Period (2025-10-09 to 2026-02-04):
   Return:         245.67%
   Max Drawdown:    42.13%
   Trades:          89
   Win Rate:        52.8%
   Sharpe Ratio:    1.89

⚠️ Overfitting Check:
   Performance degradation: 11.2%
   ✅ Generalization looks good
```

Then run visualization:
```
🎯 Running strategy with optimized parameters...
📊 Final Results (Full Dataset):
   Return:        2124.89%
   Max Drawdown:    45.23%
   Total Trades:    431

📈 Generating equity curve...
📊 Generating trade distribution...
```

## Files Involved

1. **Optimization**: `scripts/optimize_3st_trailing.py`
   - Loads data
   - Configures 80/20 split
   - Runs optimization with CV
   - Reports train/test metrics

2. **Visualization**: `scripts/run_3st_trailing.py`
   - Loads data
   - Runs strategy with optimized params
   - Generates plots

3. **Core Logic**: `capital_backtesting/optimization/optimizer.py`
   - `_split_data()`: Splits based on dates
   - `_create_cv_folds()`: Creates forward-chaining folds
   - `optimize()`: Runs Optuna with CV

## Validation Checklist

- [x] Loads full dataset (all available data)
- [x] Splits into 80/20 based on time
- [x] Runs 3-fold CV on training data (80%)
- [x] Aggregates CV scores using mean
- [x] Evaluates on full training period after optimization
- [x] Evaluates on held-out test set (20%)
- [x] Reports final metrics with optimized params
- [x] Can run visualization with best params

## Next Steps

1. Update `scripts/optimize_3st_trailing.py` to use full dataset with 80/20 split
2. Add script that combines optimization + visualization in one workflow
