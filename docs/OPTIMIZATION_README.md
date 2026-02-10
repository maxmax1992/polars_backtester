# Strategy Optimization - Quick Reference

## Files Created

```
capital_backtesting/optimization/
├── __init__.py              # Module exports
├── config.py                # OptunaConfig, ParameterRange, objective functions
└── optimizer.py             # StrategyOptimizer, OptimizationResult

scripts/
├── test_optimization.py     # Quick test (2 trials, 2 params)
└── optimize_3st_trailing.py # Full optimization (10 trials, 9 params)

docs/
├── optimization_guide.md    # Complete guide
└── OPTIMIZATION_README.md   # This file
```

## Quick Start

### 1. Test the System (30 seconds)

```bash
python scripts/test_optimization.py
```

### 2. Run Small Optimization (2-3 minutes)

Edit `scripts/optimize_3st_trailing.py` and set `n_trials=10`

```bash
python scripts/optimize_3st_trailing.py
```

### 3. Full Optimization (longer)

Edit `scripts/optimize_3st_trailing.py` and set `n_trials=100`

```bash
python scripts/optimize_3st_trailing.py
```

## Code Template

```python
from capital_backtesting import (
    BacktestConfig,
    OptunaConfig,
    ParameterRange,
    StrategyOptimizer
)
from capital_backtesting.optimization.config import maximize_return
from capital_backtesting.data import DataLoader
from capital_backtesting.strategies import Strategy3STTrailing

# Load data
loader = DataLoader(data_dir="data")
df = loader.load_parquet(pattern="xauusd_1min_*.parquet")

# Backtest config (fixed)
config = BacktestConfig(
    initial_capital=1000.0,
    leverage=20.0,
    commission=0.25,
)

# Parameters to optimize
parameters = [
    ParameterRange("sma_length", 100, 300, "int"),
    ParameterRange("st1_factor", 1.0, 10.0, "float", step=0.5),
]

# Optimization config
optuna_config = OptunaConfig(
    n_trials=50,
    train_start_date="2025-01-01",
    train_end_date="2025-06-30",
    test_start_date="2025-07-01",
    test_end_date="2025-12-31",
    objective_metric=maximize_return,
)

# Run
optimizer = StrategyOptimizer(
    strategy_class=Strategy3STTrailing,
    parameters=parameters,
    backtest_config=config,
)

result = optimizer.optimize(df, optuna_config)

# Results
print(f"Best: {result.best_params}")
print(f"Train: {result.train_metrics.total_return_pct:.2f}%")
print(f"Test: {result.test_metrics.total_return_pct:.2f}%")
```

## Parameter Types

### Integer Parameters

```python
ParameterRange("period", 10, 30, "int")
```

### Float Parameters with Step

```python
ParameterRange("multiplier", 1.0, 10.0, "float", step=0.5)
# Possible values: 1.0, 1.5, 2.0, ..., 10.0
```

### Float Parameters (Continuous)

```python
ParameterRange("ratio", 0.0, 1.0, "float")
# Any value between 0.0 and 1.0
```

### Logarithmic Scale

```python
ParameterRange("learning_rate", 0.001, 1.0, "float", log=True)
# Better for large ranges
```

## Objective Functions

Built-in:
- `maximize_return` - Total return %
- `maximize_sharpe` - Sharpe ratio
- `maximize_profit_factor` - Profit factor
- `maximize_expectancy` - Expectancy per trade
- `maximize_return_over_drawdown` - Return / drawdown

Custom:
```python
def custom_objective(metrics):
    return metrics.total_return_pct - (metrics.max_drawdown_pct * 0.5)
```

## Configuration Options

### OptunaConfig

| Parameter | Description | Default |
|-----------|-------------|---------|
| `n_trials` | Number of trials | Required |
| `train_start_date` | Training start | Required |
| `train_end_date` | Training end | Required |
| `objective_metric` | Function to optimize | Required |
| `test_start_date` | Test start (optional) | None |
| `test_end_date` | Test end (optional) | None |
| `timeout` | Timeout in seconds | None |
| `n_jobs` | Parallel jobs | 1 |
| `sampler` | "tpe", "random", "grid" | "tpe" |
| `pruner` | "median", "none" | "median" |
| `study_name` | Study identifier | "strategy_optimization" |
| `storage` | Database URL | None |
| `load_if_exists` | Resume existing | True |

## Tips

### Start Small
```python
# First: Test with 2-5 trials
n_trials=5

# Then: Small optimization
n_trials=20

# Finally: Full optimization
n_trials=100
```

### Reduce Parameter Space
```python
# Bad: Too many combinations
ParameterRange("factor", 1.0, 10.0, "float", step=0.1)  # 91 values

# Good: Reasonable combinations
ParameterRange("factor", 1.0, 10.0, "float", step=0.5)  # 19 values
```

### Check Overfitting
```python
train_return = result.train_metrics.total_return_pct
test_return = result.test_metrics.total_return_pct
degradation = (train_return - test_return) / train_return * 100

if degradation > 50:
    print("⚠️ Significant overfitting!")
```

### Parallel Execution
```python
# Speed up optimization
optuna_config = OptunaConfig(
    n_trials=100,
    n_jobs=4,  # Run 4 trials in parallel
    ...
)
```

## For 3ST Trailing Strategy

All 9 parameters:

```python
parameters = [
    ParameterRange("sma_length", 100, 300, "int"),
    ParameterRange("st1_period", 5, 20, "int"),
    ParameterRange("st1_factor", 1.0, 10.0, "float", step=0.5),
    ParameterRange("st2_period", 10, 30, "int"),
    ParameterRange("st2_factor", 5.0, 15.0, "float", step=0.5),
    ParameterRange("st3_period", 20, 40, "int"),
    ParameterRange("st3_factor", 10.0, 20.0, "float", step=0.5),
    ParameterRange("trail_atr_period", 10, 30, "int"),
    ParameterRange("trail_atr_mult", 5.0, 20.0, "float", step=0.5),
]
```

Default values:
```python
sma_length=200
st1_period=10, st1_factor=5.0
st2_period=20, st2_factor=10.0
st3_period=30, st3_factor=15.0
trail_atr_period=24, trail_atr_mult=12.0
```

## See Also

- [Full Optimization Guide](./optimization_guide.md) - Complete documentation
- [Strategy Documentation](./3st_trailing_strategy.md) - Strategy details
