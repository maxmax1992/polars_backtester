# Scripts Summary

Quick reference guide for all scripts in this repository.

## 📊 Backtesting Scripts

### `scripts/run_backtest_simple.py`
Basic backtest runner for any strategy.
- Load data, run backtest, show results
- Generic - works with any strategy class
- Good for quick testing

### `scripts/run_3st_trailing.py`
**Main script for running 3 ST Trailing strategy backtests**

```bash
# Run with latest optimized params
uv run scripts/run_3st_trailing.py

# Run with specific params file
uv run scripts/run_3st_trailing.py --params-file ./optimization_runs/best_params_3st_*.json

# List all available optimization runs
uv run scripts/run_3st_trailing.py --list-runs

# Use log scale for equity curve (better for exponential growth)
uv run scripts/run_3st_trailing.py --plot-logscale

# Skip plotting
uv run scripts/run_3st_trailing.py --no-plot
```

**What it does:**
1. Loads XAUUSD 1min data
2. Loads optimized parameters from JSON file
3. Runs backtest on FULL dataset (not just train/test split)
4. Prints comprehensive metrics
5. Generates plots (equity curve + trade distribution)

**When to use:** After optimization, to see full backtest results and visualize performance.

---

## 🎯 Optimization Scripts

### `scripts/optimize_3st_trailing.py`
**Original optimization script - aggressive search**

```bash
uv run scripts/optimize_3st_trailing.py
```

**What it does:**
1. Splits data 80/20 (train/test)
2. Runs 5000 trials using Optuna
3. Uses 3-fold time-series CV on train set
4. Wide parameter ranges (e.g., ST factor 1-50)
5. Multi-objective: maximize profit_factor + sharpe
6. Saves best params to `optimization_runs/best_params_3st_*.json`

**Pros:**
- Exhaustive search
- Found params with 112,486% return on full data

**Cons:**
- High overfitting risk (97% train/test degradation)
- 5000 trials can find noise patterns
- Wide ranges allow unrealistic parameters

**When to use:** Initial exploration, finding upper bounds of performance.

---

### `scripts/optimize_3st_robust.py`
**NEW: Conservative optimization focused on generalization**

```bash
uv run scripts/optimize_3st_robust.py
```

**What it does:**
1. Splits data 80/20 (train/test)
2. Runs 1000 trials (reduced from 5000)
3. Uses 5-fold time-series CV (increased from 3)
4. **Tighter parameter ranges:**
   - SMA: 50-200 (was 20-300)
   - ST factors: 2-10 (was 1-50)
5. **Custom robust scoring:**
   - Penalizes <100 trades (prevents overfitting to few events)
   - Balances return, drawdown, Sharpe, win rate
6. Uses median aggregation (vs mean - more outlier resistant)

**Changes from original:**
- ❌ Reduced trials: 5000 → 1000
- ✅ Increased CV folds: 3 → 5
- ✅ Tighter param ranges (50-75% narrower)
- ✅ Custom scoring with trade count penalty
- ✅ Median aggregation instead of mean

**When to use:** When you want more realistic, generalizable parameters.

**Expected outcome:** Lower absolute returns, but better train/test consistency.

---

### `scripts/optimize_3st_walkforward.py`
**NEW: Walk-forward analysis - most robust validation**

```bash
# Default: 4 windows, 500 trials per window
uv run scripts/optimize_3st_walkforward.py

# Custom configuration
uv run scripts/optimize_3st_walkforward.py --n-windows 6 --n-trials 300 --train-ratio 0.7
```

**What it does:**
1. **Splits data into N windows** (default: 4)
2. **For each window:**
   - Train on 70% of window
   - Test on 30% of window
   - Optimize parameters independently
3. **Analyzes consistency:**
   - Are all windows profitable?
   - Do parameters vary wildly between windows?
   - What's the average test performance?
4. **Reports parameter stability** (low variance = robust)

**Example with 4 windows:**
```
Window 1: Train [Jun-Oct 2024] → Test [Oct-Dec 2024]
Window 2: Train [Jun-Feb 2025] → Test [Feb-Apr 2025]
Window 3: Train [Jun-Jun 2025] → Test [Jun-Aug 2025]
Window 4: Train [Jun-Oct 2025] → Test [Oct-Feb 2026]
```

**Why this is better:**
- Tests across multiple market regimes
- Only keeps params that work consistently
- Shows if strategy depends on specific periods
- More rigorous than single train/test split

**When to use:**
- Before going live
- When you want highest confidence in robustness
- When train/test degradation is high

**Trade-offs:**
- Takes longer (N optimizations instead of 1)
- More conservative (may miss higher returns)

---

## 🧪 Testing Scripts

### `scripts/test_3st_trailing.py`
Unit tests for 3 ST Trailing strategy logic.

### `scripts/test_cv_optimization.py`
Tests for cross-validation optimization logic.

### `scripts/test_optimization.py`
General optimization framework tests.

---

## 📈 Analysis Scripts

### `scripts/analyze_3st_periods.py`
Analyzes strategy performance across different time periods.
- Breaks down results by month/quarter
- Identifies best/worst periods
- Helps understand market regime sensitivity

---

## 🎨 Visualization

### HTML Comparison
`strategy_comparison.html` (generated separately)
- Visual comparison of two strategy runs
- Shows parameters, metrics, key insights
- Open in browser for interactive view

---

## 📁 Data Storage

### `optimization_runs/`
Stores all optimization results as JSON files:

```
best_params_3st_TIMESTAMP.json          # Original optimization
best_params_3st_robust_TIMESTAMP.json   # Robust optimization
best_params_3st_legacy_*.json           # Previous runs
```

Each JSON contains:
```json
{
  "timestamp": "2026-02-10T18:22:27",
  "n_trials": 5000,
  "cv_folds": 3,
  "best_params": { ... },
  "train_metrics": { ... },
  "test_metrics": { ... }
}
```

---

## 🔄 Recommended Workflow

### For New Strategy Development:
1. **Explore:** `optimize_3st_trailing.py` (wide search)
2. **Refine:** `optimize_3st_robust.py` (constrained search)
3. **Validate:** `optimize_3st_walkforward.py` (robustness check)
4. **Backtest:** `run_3st_trailing.py --params-file <best_robust>`
5. **Analyze:** Compare results, check consistency

### For Strategy Updates:
1. Run `optimize_3st_robust.py` with new data
2. Compare new params with previous runs
3. If significantly different, investigate why
4. Run walk-forward to verify

### Before Going Live:
1. **Must run:** `optimize_3st_walkforward.py`
2. Check all windows are profitable
3. Verify parameter stability (low variance)
4. Run final backtest with `--plot-logscale` to inspect growth

---

## 🎯 Quick Decision Guide

**I want to...**

| Goal | Script | Time |
|------|--------|------|
| Test existing params | `run_3st_trailing.py` | 2 min |
| Find best possible returns | `optimize_3st_trailing.py` | 1-2 hrs |
| Find robust params | `optimize_3st_robust.py` | 30-60 min |
| Validate robustness | `optimize_3st_walkforward.py` | 2-4 hrs |
| Compare two strategies | Generate HTML comparison | 1 min |
| See all past runs | `run_3st_trailing.py --list-runs` | instant |

---

## 🔍 Key Differences: Optimization Scripts

| Feature | `optimize_3st_trailing.py` | `optimize_3st_robust.py` | `optimize_3st_walkforward.py` |
|---------|---------------------------|-------------------------|-------------------------------|
| **Trials** | 5000 | 1000 | 500 per window |
| **CV Folds** | 3 | 5 | 3 (per window) |
| **Windows** | 1 train/test split | 1 train/test split | 4+ rolling windows |
| **Param Ranges** | Wide (1-50) | Tight (2-10) | Tight (2-10) |
| **Objective** | Multi (PF + Sharpe) | Custom robust score | Sharpe + trade count |
| **Aggregation** | Mean | Median | Mean per window |
| **Trade Penalty** | No | Yes (<100 trades) | Yes (<30 trades) |
| **Best For** | Exploration | Production | Validation |
| **Risk** | High overfit | Medium overfit | Low overfit |
| **Time** | 1-2 hrs | 30-60 min | 2-4 hrs |

---

## 💡 Understanding Overfitting

**Your current situation:**
```
optimize_3st_trailing.py result:
├─ Train: 14,428% return
└─ Test:  380% return
   └─ Degradation: 97% ❌ (severe overfitting)

Full backtest (no split):
└─ 70,085% return (on same data used for training)
```

**What robust optimization should achieve:**
```
optimize_3st_robust.py expected:
├─ Train: ~2,000% return
└─ Test:  ~1,500% return
   └─ Degradation: 25% ✅ (acceptable)
```

**Walk-forward ideal:**
```
optimize_3st_walkforward.py expected:
├─ Window 1: 500% → 400%
├─ Window 2: 600% → 550%
├─ Window 3: 450% → 500%
└─ Window 4: 550% → 480%
   └─ All positive, low variance ✅
```

---

## 📝 Notes

- All scripts use same data: `data/xauusd_1min_*.parquet`
- All scripts save to: `optimization_runs/`
- Default config: $1000 capital, 20x leverage, 0.25% commission
- Strategy code: `capital_backtesting/strategies/strategy_3st_trailing.py`
