# Optimization Runs - Timestamped Results

## Changes Made

### 1. Timestamped Filenames
Results are now saved with timestamps in format: `MM_HH_DD_YYYY`

**Example**: `best_params_3st_02_19_09_2026.json`
- Month: 02 (February)
- Hour: 19 (7 PM)
- Day: 09
- Year: 2026

### 2. Dedicated Directory
All optimization results saved in: `optimization_runs/`

### 3. Enhanced Metadata
Each file contains:
```json
{
  "timestamp": "2026-02-09T19:13:44.123456",
  "n_trials": 50,
  "cv_folds": 3,
  "best_params": {
    "sma_length": 217,
    "st1_period": 6,
    ...
  },
  "train_metrics": {
    "return_pct": 850.5,
    "max_drawdown_pct": 45.2,
    "sharpe_ratio": 1.23,
    "total_trades": 342,
    "win_rate": 54.5
  },
  "test_metrics": {
    "return_pct": 620.3,
    "max_drawdown_pct": 38.7,
    ...
  }
}
```

### 4. Backward Compatibility
Still saves to `best_params_3st.json` in root directory for scripts that expect it.

## Usage

### Running Optimization
```bash
python scripts/optimize_3st_trailing.py
```

**Output**:
```
💾 Results saved:
   Timestamped: optimization_runs/best_params_3st_02_19_09_2026.json
   Latest:      best_params_3st.json
```

### Loading Results

**Latest run** (automatic):
```python
# run_3st_trailing.py automatically loads from best_params_3st.json
python scripts/run_3st_trailing.py
```

**Specific run** (by timestamp):
```python
import json
from pathlib import Path

# Load specific optimization run
timestamp = "02_19_09_2026"
file_path = Path(f"optimization_runs/best_params_3st_{timestamp}.json")

with open(file_path) as f:
    data = json.load(f)

params = data["best_params"]
train_metrics = data["train_metrics"]
test_metrics = data["test_metrics"]

print(f"Run from: {data['timestamp']}")
print(f"Trials: {data['n_trials']}")
print(f"Train return: {train_metrics['return_pct']}%")
print(f"Test return: {test_metrics['return_pct']}%")
```

## Benefits

### 1. Experiment Tracking
- Keep history of all optimization runs
- Compare different hyperparameter settings
- Track performance over time

### 2. Reproducibility
- Know exactly when each optimization ran
- Full metadata for each experiment
- Can reproduce results with same params

### 3. A/B Testing
- Run multiple optimizations with different settings
- Compare results side-by-side
- Choose best configuration

### 4. Audit Trail
- See all past experiments
- Understand what was tried
- Avoid repeating failed experiments

## Example Workflow

### 1. Run Multiple Experiments
```bash
# Experiment 1: 50 trials, multi-objective
python scripts/optimize_3st_trailing.py
# Saves: optimization_runs/best_params_3st_02_19_09_2026.json

# Experiment 2: Change to 100 trials
# (edit script, change n_trials=100)
python scripts/optimize_3st_trailing.py
# Saves: optimization_runs/best_params_3st_02_20_09_2026.json
```

### 2. Compare Results
```bash
ls -lt optimization_runs/
# Shows all runs sorted by time
```

### 3. Load Best Run
```bash
# Visualize latest
python scripts/run_3st_trailing.py

# Or manually select specific run
# (edit run script to load specific timestamp)
```

## Directory Structure

```
capital_xauusd_backtesting/
├── optimization_runs/           # Timestamped results
│   ├── README.md
│   ├── best_params_3st_02_19_09_2026.json
│   ├── best_params_3st_02_20_09_2026.json
│   └── ...
├── best_params_3st.json        # Latest (for backward compatibility)
└── scripts/
    ├── optimize_3st_trailing.py
    └── run_3st_trailing.py
```

## .gitignore

Results are gitignored to keep repository clean:
```
# Optimization results
best_params_*.json
!optimization_runs/README.md
```

Only the README is tracked, not the actual result files.

## Migration

Existing `best_params_3st.json` files are unaffected. New runs will:
1. Save timestamped version to `optimization_runs/`
2. Update `best_params_3st.json` for compatibility

## Summary

✅ Timestamped filenames (MM_HH_DD_YYYY)
✅ Dedicated directory (optimization_runs/)
✅ Full metadata saved (trials, CV folds, metrics)
✅ Backward compatible (still saves to root)
✅ Gitignored (except README)
✅ Easy experiment tracking and comparison
