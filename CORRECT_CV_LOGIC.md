# Correct Time-Series CV Implementation - Expanding Window

## Final Correct Implementation

Time-series cross-validation uses an **expanding window** where:
- ✅ All folds start training from the **SAME start date**
- ✅ Each fold extends the training window further in time
- ✅ Each fold validates on the next unseen segment

## Visual Representation

### Expanding Window (Correct)

```
Training Data: 2024-06-25 to 2025-10-09 (471 days)
Divided into 4 segments of ~118 days each

├──────────┬──────────┬──────────┬──────────┐
│   Seg 1  │   Seg 2  │   Seg 3  │   Seg 4  │
│  (118d)  │  (118d)  │  (118d)  │  (118d)  │
└──────────┴──────────┴──────────┴──────────┘
 Jun 2024   Oct 2024   Feb 2025   Jun 2025   Oct 2025

Fold 1:
├──────────┤
│  Train   │ Val
└──────────┴──────────┐
 START     118d      236d

Fold 2:
├──────────┬──────────┤
│      Train         │ Val
└──────────┴──────────┴──────────┐
 START              236d        354d

Fold 3:
├──────────┬──────────┬──────────┤
│             Train              │ Val
└──────────┴──────────┴──────────┴──────────┐
 START                        354d        471d
```

**Key Points:**
- All folds **start from Jun 2024** (same start)
- Training window **expands** (118d → 236d → 354d)
- Validation segments are **different and sequential**

## Test Results

```
Created 3 folds (expanding window):

Fold 1:
  Train: 2024-06-25 to 2024-10-18 (115 days, 115,295 candles)
  Val:   2024-10-21 to 2025-02-14 (116 days, 112,553 candles)

Fold 2:
  Train: 2024-06-25 to 2025-02-14 (233 days, 227,848 candles)
  Val:   2025-02-14 to 2025-06-11 (116 days, 112,686 candles)

Fold 3:
  Train: 2024-06-25 to 2025-06-11 (350 days, 340,534 candles)
  Val:   2025-06-11 to 2025-10-06 (116 days, 113,900 candles)

Verification - All folds start training from same date:
  Fold 1: Train starts 2024-06-25  ✅
  Fold 2: Train starts 2024-06-25  ✅
  Fold 3: Train starts 2024-06-25  ✅
```

## Why Expanding Window?

### 1. Respects Time Dependency
- **Can't use future data to predict past**
- Each fold can only use data up to a certain point
- Simulates real-world scenario where we accumulate more data over time

### 2. Progressive Training
- Fold 1: Limited history (early stage)
- Fold 2: More history (mid stage)
- Fold 3: Full history (late stage)
- Tests if strategy works with varying amounts of historical data

### 3. No Data Leakage
- Validation always happens **after** training period
- No overlap between validation periods
- Each validation uses completely unseen data

## Implementation

```python
def _create_cv_folds(self, df, n_splits, test_days):
    min_date = df["timestamp"].min()
    segment_days = total_days // (n_splits + 1)

    folds = []
    for fold_idx in range(n_splits):
        # Training: ALWAYS start from min_date (same start!)
        train_start = min_date
        train_end = min_date + timedelta(days=segment_days * (fold_idx + 1))

        # Validation: next segment after training
        val_start = train_end
        val_end = min_date + timedelta(days=segment_days * (fold_idx + 2))

        train_fold = df.filter((timestamp >= train_start) & (timestamp < train_end))
        val_fold = df.filter((timestamp >= val_start) & (timestamp < val_end))

        folds.append((train_fold, val_fold))

    return folds
```

## Comparison with Other Approaches

### ❌ Sliding Window (Not Used)
```
Fold 1: Train [0-118d],    Val [118-236d]
Fold 2: Train [118-236d],  Val [236-354d]
Fold 3: Train [236-354d],  Val [354-471d]
```
**Problem**: Discards early data, each fold has same amount of training data

### ✅ Expanding Window (Used)
```
Fold 1: Train [START-118d],   Val [118-236d]
Fold 2: Train [START-236d],   Val [236-354d]
Fold 3: Train [START-354d],   Val [354-471d]
```
**Benefit**: Uses all available historical data, tests with increasing history

## Benefits

1. **Maximum Data Utilization**: Each fold uses all historical data up to that point
2. **Realistic**: Simulates how strategy would perform with growing dataset
3. **Robust**: Tests if parameters work with varying amounts of history
4. **No Future Leak**: Strict temporal ordering preserved

## Example with 471-Day Training Period

- **Total**: 471 days (2024-06-25 to 2025-10-09)
- **Segments**: 4 × 118 days
- **Folds**: 3 (last segment reserved for held-out test)

```
Fold 1: 118 days training  → validate on next 118 days
Fold 2: 236 days training  → validate on next 118 days
Fold 3: 354 days training  → validate on next 118 days
Test:   471 days training  → validate on final 118 days (held-out)
```

Each fold tests on **completely different market period** while using **progressively more historical data**.

## Summary

✅ **All folds start from same date** (2024-06-25)
✅ **Training window expands** over time
✅ **Validation periods are sequential** and non-overlapping
✅ **Simulates real-world accumulation** of historical data
✅ **Tests robustness** to varying amounts of history
✅ **No data leakage** - strict temporal ordering

This is the **correct** time-series CV implementation!
