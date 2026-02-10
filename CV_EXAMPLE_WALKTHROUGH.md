# Complete CV Optimization Walkthrough with Actual Dates

## Step-by-Step Example with Real Data

Let's walk through exactly what happens when you run `python scripts/optimize_3st_trailing.py`

## 1. Data Loading

```python
loader = DataLoader(data_dir="data")
df = loader.load_parquet(pattern="xauusd_1min_*.parquet")
```

**Result:**
```
📦 Loading data...
   Loaded 571,573 candles
   Date range: 2024-06-25 to 2026-02-04 (589 days)
```

## 2. Auto 80/20 Split Calculation

```python
min_date = df['timestamp'].min()        # 2024-06-25
max_date = df['timestamp'].max()        # 2026-02-04
total_days = (max_date - min_date).days # 589 days

# Calculate 80% for training
train_days = int(total_days * 0.8)      # 471 days
train_end_date = min_date + timedelta(days=train_days)  # 2025-10-09
```

**Result:**
```
   80/20 split: Train=471d, Test=118d
```

**Data Split:**
```
┌─────────────────────────────────────────────────────────────┐
│                 FULL DATASET (589 days)                     │
│           2024-06-25 to 2026-02-04                         │
├────────────────────────────────────────┬────────────────────┤
│        TRAINING (80% = 471 days)       │  TEST (20% = 118d) │
│     2024-06-25 to 2025-10-09          │  2025-10-09 to     │
│                                        │  2026-02-04        │
└────────────────────────────────────────┴────────────────────┘
```

## 3. OptunaConfig Creation

```python
optuna_config = OptunaConfig(
    n_trials=10,
    train_start_date="2024-06-25",  # From step 2
    train_end_date="2025-10-09",    # From step 2
    test_start_date="2025-10-09",   # From step 2
    test_end_date="2026-02-04",     # From step 2
    objective_metric=maximize_return,
    # Defaults:
    # use_time_series_cv=True  (enabled by default)
    # cv_n_splits=3            (3 folds by default)
    # cv_test_size_days=30     (30 days per validation)
    # cv_aggregation="mean"    (average scores)
)
```

## 4. Data Split in Optimizer

```python
# optimizer.py line 301-315
train_df = df.filter(
    (timestamp >= "2024-06-25") & (timestamp <= "2025-10-09")
)  # 458,451 candles

test_df = df.filter(
    (timestamp >= "2025-10-09") & (timestamp <= "2026-02-04")
)  # 112,357 candles
```

**Output:**
```
📊 Data split:
   CV Training: 458,451 candles (2024-06-25 to 2025-10-09)
   CV Folds: 3
   CV Test Size: 30 days per fold
   CV Aggregation: mean
   Test: 112,357 candles (2025-10-09 to 2026-02-04)
```

## 5. CV Fold Creation (Expanding Window)

```python
# optimizer.py line 105-174
# Training data: 471 days (2024-06-25 to 2025-10-09)
# n_splits = 3
# segment_days = 471 // (3 + 1) = 117 days per segment

min_date = train_df["timestamp"].min()  # 2024-06-25
segment_days = 471 // 4 = 117 days

for fold_idx in [0, 1, 2]:
    # Training: ALWAYS starts from 2024-06-25
    train_start = min_date  # 2024-06-25 (SAME for all folds!)
    train_end = min_date + timedelta(days=117 * (fold_idx + 1))

    # Validation: next segment
    val_start = train_end
    val_end = min_date + timedelta(days=117 * (fold_idx + 2))
```

### Fold 1
```python
train_start = 2024-06-25
train_end = 2024-06-25 + 117 days = 2024-10-20
val_start = 2024-10-20
val_end = 2024-06-25 + 234 days = 2025-02-15
```

### Fold 2
```python
train_start = 2024-06-25  # SAME START
train_end = 2024-06-25 + 234 days = 2025-02-15
val_start = 2025-02-15
val_end = 2024-06-25 + 351 days = 2025-06-12
```

### Fold 3
```python
train_start = 2024-06-25  # SAME START
train_end = 2024-06-25 + 351 days = 2025-06-12
val_start = 2025-06-12
val_end = 2024-06-25 + 468 days = 2025-10-09
```

**Visual Representation:**
```
Training Period: 2024-06-25 to 2025-10-09 (471 days)
Divided into 4 segments of ~117 days each

┌────────────┬────────────┬────────────┬────────────┐
│  Segment 1 │  Segment 2 │  Segment 3 │  Segment 4 │
│   (117d)   │   (117d)   │   (117d)   │   (117d)   │
└────────────┴────────────┴────────────┴────────────┘
2024-06-25  2024-10-20  2025-02-15  2025-06-12  2025-10-09

Fold 1:
├────────────┤
│   Train    │ Validation
│   (117d)   │   (117d)
└────────────┴────────────┐
2024-06-25  2024-10-20  2025-02-15

Fold 2:
├────────────┬────────────┤
│        Train          │ Validation
│        (234d)         │   (117d)
└────────────┴────────────┴────────────┐
2024-06-25            2025-02-15      2025-06-12

Fold 3:
├────────────┬────────────┬────────────┤
│              Train                  │ Validation
│              (351d)                 │   (117d)
└────────────┴────────────┴────────────┴────────────┐
2024-06-25                          2025-06-12    2025-10-09
```

**Actual Fold Structure:**
```
Fold 1:
  Train: 2024-06-25 to 2024-10-18 (115 days, 115,295 candles)
  Val:   2024-10-21 to 2025-02-14 (116 days, 112,553 candles)

Fold 2:
  Train: 2024-06-25 to 2025-02-14 (233 days, 227,848 candles)
  Val:   2025-02-14 to 2025-06-11 (116 days, 112,686 candles)

Fold 3:
  Train: 2024-06-25 to 2025-06-11 (350 days, 340,534 candles)
  Val:   2025-06-11 to 2025-10-06 (116 days, 113,900 candles)
```

## 6. Trial Execution (Example: Trial 5)

### Trial 5 Parameters (Best Trial)
```python
params = {
    'sma_length': 206,
    'st1_period': 7,
    'st1_factor': 5.5,
    'st2_period': 18,
    'st2_factor': 3.5,
    'st3_period': 40,
    'st3_factor': 23.5,
    'trail_atr_period': 38,
    'trail_atr_mult': 18.5
}
```

### Run on Fold 1 Validation
```python
strategy = Strategy3STTrailing(backtest_config, **params)
engine = BacktestEngine(strategy)

# Run on Fold 1 validation data (2024-10-21 to 2025-02-14)
result_fold1 = engine.run(val_fold_1)
metrics_fold1 = calculate_metrics(result_fold1)
score_fold1 = objective_metric(metrics_fold1)  # e.g., 50.23% return
```

**Output:**
```
📊 Loaded 112,553 candles
   Date range: 2024-10-21 01:00:00 to 2025-02-14 02:59:00

⚙️  Calculating indicators on full dataset...
   - SMA 206...
   - Supertrend 1 (7, 5.5)...
   - Supertrend 2 (18, 3.5)...
   - Supertrend 3 (40, 23.5)...
   - ATR 38 for trailing stop...

🔄 Running simulation from index 206...
```

### Run on Fold 2 Validation
```python
# Run on Fold 2 validation data (2025-02-14 to 2025-06-11)
result_fold2 = engine.run(val_fold_2)
metrics_fold2 = calculate_metrics(result_fold2)
score_fold2 = objective_metric(metrics_fold2)  # e.g., 425.12% return
```

**Output:**
```
📊 Loaded 112,686 candles
   Date range: 2025-02-14 03:00:00 to 2025-06-11 02:59:00

⚙️  Calculating indicators on full dataset...
   - SMA 206...
   [same indicators...]
```

### Run on Fold 3 Validation
```python
# Run on Fold 3 validation data (2025-06-11 to 2025-10-06)
result_fold3 = engine.run(val_fold_3)
metrics_fold3 = calculate_metrics(result_fold3)
score_fold3 = objective_metric(metrics_fold3)  # e.g., 466.01% return
```

**Output:**
```
📊 Loaded 113,900 candles
   Date range: 2025-06-11 03:00:00 to 2025-10-06 02:59:00

⚙️  Calculating indicators on full dataset...
   - SMA 206...
   [same indicators...]
```

### Aggregate CV Score
```python
cv_scores = [50.23, 425.12, 466.01]  # From 3 folds

# Aggregate using mean (default)
if cv_aggregation == "mean":
    final_score = np.mean(cv_scores)  # (50.23 + 425.12 + 466.01) / 3 = 313.79%

trial.set_user_attr("cv_scores", cv_scores)
return final_score  # 313.79% returned to Optuna
```

**Output:**
```
[I 2026-02-09 01:16:31,405] Trial 5 finished with value: 313.78773333333373
and parameters: {'sma_length': 206, 'st1_period': 7, 'st1_factor': 5.5, ...}.
Best is trial 5 with value: 313.78773333333373.
```

## 7. After All Trials Complete

```python
# Select best trial (highest mean CV score)
best_params = study.best_params
# {'sma_length': 206, 'st1_period': 7, ...}

best_score = study.best_value
# 313.79%

# Calculate CV statistics
cv_scores = study.best_trial.user_attrs['cv_scores']
# [50.23, 425.12, 466.01]

cv_mean = np.mean(cv_scores)  # 313.79%
cv_std = np.std(cv_scores)    # 436.84%
```

**Output:**
```
✅ Optimization complete!
   Best score: 313.7877
   CV Mean: 313.7877 ± 436.8380
   Best parameters: {'sma_length': 206, ...}
```

## 8. Evaluate on Full Training Period

```python
# Run best params on FULL training data (all 471 days)
strategy = Strategy3STTrailing(backtest_config, **best_params)
engine = BacktestEngine(strategy)
train_result = engine.run(train_df)  # 2024-06-25 to 2025-10-09
train_metrics = calculate_metrics(train_result)
```

**Output:**
```
📊 Evaluating best parameters on full training period...
📊 Loaded 458,451 candles
   Date range: 2024-06-25 03:00:00 to 2025-10-08 23:58:00

📈 Training Performance:
   Return:          977.08%
   Trades:             493
   Win Rate:          36.9%
   Profit Factor:     1.28
   Sharpe Ratio:      0.09
   Max Drawdown:     92.98%
```

## 9. Evaluate on Held-Out Test Set

```python
# Run best params on HELD-OUT test data (never seen during optimization)
test_result = engine.run(test_df)  # 2025-10-09 to 2026-02-04
test_metrics = calculate_metrics(test_result)
```

**Output:**
```
📊 Evaluating best parameters on hold-out test data...
📊 Loaded 112,357 candles
   Date range: 2025-10-09 01:00:00 to 2026-02-03 22:42:00

📊 Test Performance (Out-of-Sample):
   Return:          653.94%
   Trades:             100
   Win Rate:          43.0%
   Profit Factor:     1.36
   Sharpe Ratio:      0.16
   Max Drawdown:     74.91%
```

## 10. Overfitting Check

```python
train_return = 977.08%
test_return = 653.94%
degradation = ((977.08 - 653.94) / 977.08) * 100 = 33.1%
```

**Output:**
```
⚠️  Overfitting Check:
   Performance degradation: 33.1%
   ⚠️  Moderate overfitting detected
```

## 11. Save Best Parameters

```python
with open("best_params_3st.json", "w") as f:
    json.dump(best_params, f, indent=2)
```

**File Created: `best_params_3st.json`**
```json
{
  "sma_length": 206,
  "st1_period": 7,
  "st1_factor": 5.5,
  "st2_period": 18,
  "st2_factor": 3.5,
  "st3_period": 40,
  "st3_factor": 23.5,
  "trail_atr_period": 38,
  "trail_atr_mult": 18.5
}
```

## Complete Timeline Summary

```
FULL DATASET: 2024-06-25 to 2026-02-04 (589 days, 571,573 candles)

┌────────────────────────────────────────────────────────────────────┐
│                   80% TRAINING (471 days)              │ 20% TEST  │
│               2024-06-25 to 2025-10-09                 │ (118 days)│
├────────────┬────────────┬────────────┬────────────┬────┼───────────┤
│  Segment 1 │  Segment 2 │  Segment 3 │  Segment 4 │    │ Held-Out  │
│   (117d)   │   (117d)   │   (117d)   │   (117d)   │    │ Test Set  │
├────────────┼────────────┼────────────┼────────────┤    │           │
│ Jun-Oct 24 │ Oct-Feb 25 │ Feb-Jun 25 │ Jun-Oct 25 │    │ Oct 25-   │
│            │            │            │            │    │ Feb 26    │
└────────────┴────────────┴────────────┴────────────┴────┴───────────┘

CV FOLDS (Expanding Window):

Fold 1: Train [Jun-Oct 24]                    → Val [Oct 24-Feb 25]
Fold 2: Train [Jun 24-Feb 25]                 → Val [Feb-Jun 25]
Fold 3: Train [Jun 24-Jun 25]                 → Val [Jun-Oct 25]

All folds START from Jun 25, 2024 (same start date)
Training window EXPANDS (117d → 234d → 351d)
Validation periods are DIFFERENT and SEQUENTIAL

HELD-OUT TEST: 2025-10-09 to 2026-02-04 (NEVER used in CV)
```

## Key Points

✅ **All CV folds start from same date**: 2024-06-25
✅ **Training window expands**: 117d → 234d → 351d
✅ **Validation periods are different**: Oct-Feb, Feb-Jun, Jun-Oct
✅ **No overlap between validation periods**
✅ **Held-out test completely unseen**: 2025-10-09 to 2026-02-04
✅ **Mean aggregation**: (50.23 + 425.12 + 466.01) / 3 = 313.79%
✅ **High variance indicates**: Strategy performs very differently across market conditions

This is the **correct** time-series cross-validation with expanding window!
