# CLI Usage Guide

## Overview

The refactored scripts now use `click` for CLI argument parsing with utility functions for model I/O.

## New Structure

### Utility Functions
```python
# capital_backtesting/utils/model_io.py

save_optimization_result()  # Save with timestamp + metadata
load_optimization_result()  # Load by path or timestamp
list_optimization_runs()    # List all saved runs
```

### CLI Commands

#### 1. Run Backtest

```bash
# Use latest optimized parameters (default)
python scripts/run_3st_trailing.py

# Use specific timestamp
python scripts/run_3st_trailing.py --params-file 02_19_09_2026

# Use specific file path
python scripts/run_3st_trailing.py --params-file optimization_runs/best_params_3st_02_19_09_2026.json

# Customize backtest settings
python scripts/run_3st_trailing.py --leverage 10.0 --capital 5000.0

# Skip plotting (faster)
python scripts/run_3st_trailing.py --no-plot

# List available runs
python scripts/run_3st_trailing.py --list-runs
```

#### 2. List Optimization Runs

```bash
python scripts/run_3st_trailing.py --list-runs
```

**Output:**
```
Available optimization runs:

  02_19_09_2026        | Train:   850.5% | Test:   620.3%
  02_18_09_2026        | Train:   920.1% | Test:   450.2%
  02_17_09_2026        | Train:   780.3% | Test:   690.5%
```

## Usage Examples

### Example 1: Run Latest Optimization

```bash
# After running optimization
python scripts/optimize_3st_trailing.py

# Run backtest with those params
python scripts/run_3st_trailing.py
```

### Example 2: Compare Different Runs

```bash
# List all runs
python scripts/run_3st_trailing.py --list-runs

# Test specific run
python scripts/run_3st_trailing.py --params-file 02_19_09_2026

# Test another run
python scripts/run_3st_trailing.py --params-file 02_18_09_2026
```

### Example 3: Custom Settings

```bash
# Run with different leverage
python scripts/run_3st_trailing.py --leverage 30.0

# Run with larger capital
python scripts/run_3st_trailing.py --capital 10000.0

# Both
python scripts/run_3st_trailing.py --leverage 15.0 --capital 2000.0
```

### Example 4: Batch Testing

```bash
# Test all optimization runs (bash loop)
for timestamp in 02_17_09_2026 02_18_09_2026 02_19_09_2026; do
    echo "Testing $timestamp..."
    python scripts/run_3st_trailing.py --params-file $timestamp --no-plot
done
```

## Python API Usage

### Save Optimization Result

```python
from capital_backtesting.utils import save_optimization_result

timestamped_file, latest_file = save_optimization_result(
    best_params={"sma_length": 217, ...},
    train_metrics=train_metrics,
    test_metrics=test_metrics,
    n_trials=50,
    cv_folds=3,
)

print(f"Saved to: {timestamped_file}")
```

### Load Optimization Result

```python
from capital_backtesting.utils import load_optimization_result

# Load latest
data = load_optimization_result()
params = data["best_params"]

# Load by timestamp
data = load_optimization_result("02_19_09_2026")
params = data["best_params"]
train_return = data["train_metrics"]["return_pct"]

# Load by path
data = load_optimization_result("optimization_runs/best_params_3st_02_19_09_2026.json")
```

### List Runs

```python
from capital_backtesting.utils import list_optimization_runs

runs = list_optimization_runs()
for run_file in runs:
    print(f"Found: {run_file}")
```

## CLI Options Reference

### run_3st_trailing.py

| Option | Type | Default | Description |
|--------|------|---------|-------------|
| `--params-file` | str | None | Path or timestamp (MM_HH_DD_YYYY) |
| `--leverage` | float | 20.0 | Leverage multiplier |
| `--capital` | float | 1000.0 | Initial capital |
| `--list-runs` | flag | False | List available runs and exit |
| `--no-plot` | flag | False | Skip generating plots |

## File Structure

```
capital_xauusd_backtesting/
├── capital_backtesting/
│   └── utils/
│       ├── __init__.py
│       ├── model_io.py          # New: save/load utilities
│       └── plotting.py
├── optimization_runs/           # New: timestamped results
│   ├── README.md
│   ├── best_params_3st_02_19_09_2026.json
│   └── best_params_3st_02_18_09_2026.json
├── best_params_3st.json        # Latest (backward compat)
└── scripts/
    ├── optimize_3st_trailing.py  # Uses save_optimization_result()
    └── run_3st_trailing.py       # Uses click CLI + load_optimization_result()
```

## Benefits

### 1. Clean CLI Interface
- Standard `--help` documentation
- Typed arguments with defaults
- Flag-based options (--no-plot, --list-runs)

### 2. Flexible Parameter Loading
- Load latest: `python scripts/run_3st_trailing.py`
- Load by timestamp: `--params-file 02_19_09_2026`
- Load by path: `--params-file path/to/file.json`

### 3. Experiment Comparison
- List all runs with performance metrics
- Easily compare different optimizations
- Test specific historical runs

### 4. Customizable Backtests
- Override leverage and capital
- Skip plotting for faster runs
- Reusable utility functions

## Migration from Old Version

### Old Way
```python
# Hardcoded file path
with open("best_params_3st.json") as f:
    params = json.load(f)
```

### New Way
```python
# Via CLI
python scripts/run_3st_trailing.py --params-file 02_19_09_2026

# Via API
from capital_backtesting.utils import load_optimization_result
data = load_optimization_result("02_19_09_2026")
params = data["best_params"]
```

## Summary

✅ Clean CLI with `click`
✅ Utility functions in `utils/model_io.py`
✅ Timestamp-based parameter loading
✅ List and compare optimization runs
✅ Customizable backtest settings
✅ Backward compatible with existing scripts
