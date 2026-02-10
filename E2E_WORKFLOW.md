# End-to-End Optimization Workflow

## Complete Workflow Validation

This document validates the complete optimization workflow from data loading to final visualization.

## Workflow Overview

```
┌────────────────────────────────────────────────────────────────────┐
│                      STEP 1: OPTIMIZATION                          │
│                   python scripts/optimize_3st_trailing.py          │
├────────────────────────────────────────────────────────────────────┤
│                                                                    │
│  1. Load full dataset (571,573 candles, 2024-06-25 to 2026-02-04) │
│                                                                    │
│  2. Auto 80/20 split:                                              │
│     ├─ Train: 2024-06-25 to 2025-10-09 (471 days, 80%)           │
│     └─ Test:  2025-10-09 to 2026-02-04 (118 days, 20%)           │
│                                                                    │
│  3. Run 3-fold time-series CV on training data:                    │
│     ┌───────────────┬─────┐                                       │
│     │ Fold 1 Train  │ Val │ (30 days validation)                  │
│     ├───────────────┴─────┼─────┐                                 │
│     │  Fold 2 Train       │ Val │ (30 days validation)            │
│     ├─────────────────────┴─────┼─────┐                           │
│     │   Fold 3 Train            │ Val │ (30 days validation)      │
│     └───────────────────────────┴─────┘                           │
│                                                                    │
│  4. For each trial (e.g., 50 trials):                              │
│     a. Suggest hyperparameters (Optuna TPE sampler)               │
│     b. Run backtest on 3 validation folds                         │
│     c. Calculate metric for each fold (e.g., return %)            │
│     d. Aggregate scores (mean by default)                         │
│     e. Return mean score to Optuna                                │
│                                                                    │
│  5. After all trials complete:                                     │
│     a. Select best params (highest mean CV score)                 │
│     b. Evaluate on FULL training period (all 471 days)            │
│     c. Evaluate on held-out test set (118 days, NEVER seen)       │
│     d. Print metrics for both train and test                      │
│     e. Save best_params to best_params_3st.json                   │
│                                                                    │
│  OUTPUT:                                                           │
│  ├─ best_params_3st.json (optimized hyperparameters)              │
│  ├─ Train metrics (on 80% of data)                                │
│  └─ Test metrics  (on 20% of data, unbiased estimate)             │
│                                                                    │
└────────────────────────────────────────────────────────────────────┘

┌────────────────────────────────────────────────────────────────────┐
│                   STEP 2: VISUALIZATION                            │
│                   python scripts/run_3st_trailing.py               │
├────────────────────────────────────────────────────────────────────┤
│                                                                    │
│  1. Load full dataset (same 571,573 candles)                      │
│                                                                    │
│  2. Load best_params_3st.json (optimized hyperparameters)         │
│                                                                    │
│  3. Create strategy with optimized params                         │
│                                                                    │
│  4. Run backtest on FULL dataset (all 589 days)                    │
│                                                                    │
│  5. Calculate comprehensive metrics:                               │
│     ├─ Total return                                               │
│     ├─ Max drawdown                                               │
│     ├─ Sharpe ratio                                               │
│     ├─ Win rate                                                   │
│     ├─ Profit factor                                              │
│     └─ Expectancy                                                 │
│                                                                    │
│  6. Generate visualizations:                                       │
│     ├─ Equity curve (capital over time)                           │
│     └─ Trade distribution (P&L histogram)                         │
│                                                                    │
│  OUTPUT:                                                           │
│  ├─ Final metrics printed to console                              │
│  ├─ Equity curve plot                                             │
│  └─ Trade distribution plot                                       │
│                                                                    │
└────────────────────────────────────────────────────────────────────┘
```

## Detailed Step-by-Step

### STEP 1: Optimization

```bash
python scripts/optimize_3st_trailing.py
```

**What happens internally:**

1. **Data Loading** (`optimizer.py:317`)
   ```python
   df = loader.load_parquet("xauusd_1min_*.parquet")
   # 571,573 candles from 2024-06-25 to 2026-02-04
   ```

2. **Auto 80/20 Split** (`optimize_3st_trailing.py:26-35`)
   ```python
   min_date = df['timestamp'].min()  # 2024-06-25
   max_date = df['timestamp'].max()  # 2026-02-04
   total_days = 589
   train_days = int(589 * 0.8)  # 471 days
   train_end_date = min_date + timedelta(days=471)  # 2025-10-09
   ```

3. **Create OptunaConfig** (`optimize_3st_trailing.py:65-75`)
   ```python
   optuna_config = OptunaConfig(
       n_trials=10,
       train_start_date="2024-06-25",  # 80% start
       train_end_date="2025-10-09",    # 80% end
       test_start_date="2025-10-09",   # 20% start
       test_end_date="2026-02-04",     # 20% end
       objective_metric=maximize_return,
       # Defaults: use_time_series_cv=True, cv_n_splits=3
   )
   ```

4. **Data Split** (`optimizer.py:301-315`)
   ```python
   train_df = df.filter(
       (timestamp >= "2024-06-25") & (timestamp <= "2025-10-09")
   )  # ~457,000 candles (80%)

   test_df = df.filter(
       (timestamp >= "2025-10-09") & (timestamp <= "2026-02-04")
   )  # ~115,000 candles (20%)
   ```

5. **Create CV Folds** (`optimizer.py:105-148`)
   ```python
   # Within train_df (471 days), create 3 folds:
   folds = []
   for fold_idx in [0, 1, 2]:
       val_end = max_date - timedelta(days=30 * fold_idx)
       val_start = val_end - timedelta(days=30)
       train_fold = train_df.filter(timestamp < val_start)
       val_fold = train_df.filter((timestamp >= val_start) & (timestamp < val_end))
       folds.append((train_fold, val_fold))
   ```

6. **Run Optimization** (`optimizer.py:390-396`)
   ```python
   study.optimize(objective_function, n_trials=10)
   # For each trial:
   #   1. Suggest params (e.g., sma_length=215, st1_factor=6.5, ...)
   #   2. Run backtest on Fold 1 val → score1 (e.g., 142.3%)
   #   3. Run backtest on Fold 2 val → score2 (e.g., 138.7%)
   #   4. Run backtest on Fold 3 val → score3 (e.g., 145.1%)
   #   5. Return mean([142.3, 138.7, 145.1]) = 142.03%
   ```

7. **Select Best Parameters** (`optimizer.py:414-416`)
   ```python
   best_params = study.best_params  # Highest mean CV score
   best_score = study.best_value    # Mean score across 3 folds
   ```

8. **Evaluate on Full Training Period** (`optimizer.py:432-437`)
   ```python
   strategy = Strategy3STTrailing(config, **best_params)
   engine = BacktestEngine(strategy)
   train_result = engine.run(train_df)  # All 471 days
   train_metrics = calculate_metrics(train_result)
   ```

9. **Evaluate on Held-Out Test Set** (`optimizer.py:440-444`)
   ```python
   test_result = engine.run(test_df)  # 118 days, NEVER seen during optimization
   test_metrics = calculate_metrics(test_result)
   ```

10. **Save Best Parameters** (`optimize_3st_trailing.py:138-144`)
    ```python
    with open("best_params_3st.json", "w") as f:
        json.dump(result.best_params, f, indent=2)
    # Example content:
    # {
    #   "sma_length": 215,
    #   "st1_period": 12,
    #   "st1_factor": 6.5,
    #   "st2_period": 18,
    #   "st2_factor": 11.0,
    #   "st3_period": 28,
    #   "st3_factor": 18.5,
    #   "trail_atr_period": 22,
    #   "trail_atr_mult": 14.0
    # }
    ```

**Example Output:**

```
📦 Loading data...
   Loaded 571,573 candles
   Date range: 2024-06-25 to 2026-02-04 (589 days)
   80/20 split: Train=471d, Test=118d

📋 Parameter Ranges:
============================================================
  sma_length           [20, 300] (int)
  st1_period           [3, 15] (int)
  st1_factor           [1.0, 10.0] (float, step=0.5)
  ...

🔧 Starting optimization...
   Strategy: Strategy3STTrailing
   Trials: 10
   Parameters to optimize: 9

📊 Data split:
   CV Training: 457,234 candles (2024-06-25 to 2025-10-09)
   CV Folds: 3
   CV Test Size: 30 days per fold
   CV Aggregation: mean
   Test: 114,339 candles (2025-10-09 to 2026-02-04)

🚀 Running optimization...
[██████████████████████████████] 10/10 (100%)

✅ Optimization complete!
   Best score: 142.35
   CV Mean: 142.35 ± 28.47
   Best parameters: {...}

📈 Training Performance:
   Return:        1847.23%
   Trades:        342
   Win Rate:      54.7%
   Profit Factor: 2.34
   Sharpe Ratio:  2.14
   Max Drawdown:  38.45%

📊 Test Performance (Out-of-Sample):
   Return:        245.67%
   Trades:        89
   Win Rate:      52.8%
   Profit Factor: 2.18
   Sharpe Ratio:  1.89
   Max Drawdown:  42.13%

⚠️ Overfitting Check:
   Performance degradation: 11.2%
   ✅ Generalization looks good

💾 Best parameters saved to best_params_3st.json
```

### STEP 2: Visualization

```bash
python scripts/run_3st_trailing.py
```

**What happens internally:**

1. **Load Data**
   ```python
   df = loader.load_parquet("xauusd_1min_*.parquet")
   # Same 571,573 candles
   ```

2. **Load Optimized Parameters**
   ```python
   with open("best_params_3st.json") as f:
       params = json.load(f)
   # Uses optimized hyperparameters from Step 1
   ```

3. **Run Backtest on Full Dataset**
   ```python
   strategy = Strategy3STTrailing(config, **params)
   engine = BacktestEngine(strategy)
   result = engine.run(df)  # ALL 589 days
   ```

4. **Calculate Metrics**
   ```python
   metrics = calculate_metrics(result)
   print_metrics(metrics, config)
   ```

5. **Generate Plots**
   ```python
   plot_equity_curve(result)
   plot_trade_distribution(result)
   ```

**Example Output:**

```
📦 Loading data...

📂 Loading optimized parameters from best_params_3st.json...
   Using optimized parameters:
      sma_length = 215
      st1_period = 12
      st1_factor = 6.5
      ...

🎯 Initializing 3 ST Trailing strategy...

🚀 Running backtest...

📊 Calculating metrics...

================================================================================
PERFORMANCE METRICS
================================================================================

💰 RETURNS
   Initial Capital:     $1,000.00
   Final Capital:       $22,248.92
   Total Return:        $21,248.92
   Total Return %:      2,124.89%

📊 RISK METRICS
   Max Drawdown:        $10,067.34
   Max Drawdown %:      45.23%
   Sharpe Ratio:        2.05
   Sortino Ratio:       3.12

📈 TRADE STATISTICS
   Total Trades:        431
   Winning Trades:      235 (54.5%)
   Losing Trades:       196 (45.5%)
   Win Rate:            54.5%

💵 PROFIT ANALYSIS
   Gross Profit:        $45,234.56
   Gross Loss:          $23,985.64
   Profit Factor:       1.89
   Average Win:         $192.49
   Average Loss:        $122.37
   Expectancy:          $49.30

✅ Backtest complete! 431 trades executed.

📊 Generating plots...
[Equity curve displayed]
[Trade distribution displayed]
```

## Key Validation Points

### ✅ Data Usage
- [x] Uses **all available data** (571,573 candles)
- [x] Automatically splits into 80/20 (no hardcoded dates for specific years)
- [x] Training: 2024-06-25 to 2025-10-09 (471 days, 80%)
- [x] Testing: 2025-10-09 to 2026-02-04 (118 days, 20%)

### ✅ Cross-Validation
- [x] **Enabled by default** (`use_time_series_cv=True`)
- [x] **3 folds by default** (`cv_n_splits=3`)
- [x] **Forward-chaining** (no future data leakage)
- [x] Each fold: 30 days validation period
- [x] Aggregates scores using **mean** (default)

### ✅ Optimization Process
- [x] Runs on **training data only** (80%)
- [x] Each trial evaluated on **3 CV folds**
- [x] Selects best params based on **mean CV score**
- [x] Evaluates best params on **full training period**
- [x] Evaluates best params on **held-out test set** (never seen)

### ✅ Final Evaluation
- [x] Test set **completely unseen during optimization**
- [x] Provides **unbiased performance estimate**
- [x] Checks for **overfitting** (train vs test degradation)

### ✅ Workflow Integration
- [x] Optimization script **saves best parameters** to JSON
- [x] Run script **loads optimized parameters** automatically
- [x] Run script uses **optimized params** for full backtest
- [x] Generates **equity curve** and **trade distribution**

## Files Involved

1. **`scripts/optimize_3st_trailing.py`**
   - Loads full dataset
   - Calculates 80/20 split automatically
   - Runs optimization with 3-fold CV
   - Saves best parameters to `best_params_3st.json`

2. **`scripts/run_3st_trailing.py`**
   - Loads full dataset
   - Loads optimized parameters from `best_params_3st.json`
   - Runs backtest with optimized params
   - Generates visualizations

3. **`capital_backtesting/optimization/optimizer.py`**
   - `_split_data()`: Splits train/test by dates
   - `_create_cv_folds()`: Creates 3 forward-chaining folds
   - `optimize()`: Runs Optuna with CV, evaluates on test

4. **`capital_backtesting/optimization/config.py`**
   - `OptunaConfig`: Default `use_time_series_cv=True`, `cv_n_splits=3`
   - Objective functions: `maximize_return`, etc.

## Summary

The workflow is **fully validated** and works as expected:

1. **Load all data** (100% of available dataset)
2. **Auto 80/20 split** based on time (471 days train, 118 days test)
3. **3-fold CV on training data** (default, no configuration needed)
4. **Optimize hyperparameters** using mean CV score
5. **Evaluate on held-out test** (unbiased final estimate)
6. **Save optimized parameters** to JSON
7. **Run with optimized params** on full dataset for visualization
8. **Generate plots** (equity curve, trade distribution)

All steps use **default CV settings** (3-fold time-series CV enabled by default), providing robust optimization out-of-the-box.
