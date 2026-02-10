# Strategy Optimization Guide

## Overview

The optimization module provides a flexible framework for hyperparameter tuning using [Optuna](https://optuna.org/), a state-of-the-art optimization library.

## Key Features

- **Modular Parameter Configuration**: Define parameter ranges with type safety (int/float)
- **Train/Test Split**: Automatically split data to detect overfitting
- **Multiple Objective Functions**: Optimize for return, Sharpe ratio, profit factor, etc.
- **Parallel Execution**: Support for parallel trial execution
- **Progress Tracking**: Visual progress bars and trial statistics

## Quick Start

```python
from capital_backtesting import (
    BacktestConfig,
    OptunaConfig,
    ParameterRange,
    StrategyOptimizer
)
from capital_backtesting.optimization.config import maximize_return
from capital_backtesting.strategies import Strategy3STTrailing
from capital_backtesting.data import DataLoader

# Load data
loader = DataLoader(data_dir="data")
df = loader.load_parquet(pattern="xauusd_1min_*.parquet")

# Define backtest configuration (fixed across trials)
backtest_config = BacktestConfig(
    initial_capital=1000.0,
    leverage=20.0,
    commission=0.25,
)

# Define parameter ranges
parameters = [
    ParameterRange("sma_length", 100, 300, "int"),
    ParameterRange("st1_factor", 1.0, 10.0, "float", step=0.5),
    ParameterRange("trail_atr_mult", 5.0, 20.0, "float", step=0.5),
]

# Configure optimization
optuna_config = OptunaConfig(
    n_trials=50,
    train_start_date="2025-01-01",
    train_end_date="2025-06-30",
    test_start_date="2025-07-01",
    test_end_date="2025-12-31",
    objective_metric=maximize_return,
)

# Run optimization
optimizer = StrategyOptimizer(
    strategy_class=Strategy3STTrailing,
    parameters=parameters,
    backtest_config=backtest_config,
)

result = optimizer.optimize(df, optuna_config)

# Access results
print(f"Best parameters: {result.best_params}")
print(f"Train return: {result.train_metrics.total_return_pct}%")
print(f"Test return: {result.test_metrics.total_return_pct}%")
```

## Configuration Classes

### ParameterRange

Defines a parameter to optimize:

```python
ParameterRange(
    name="sma_length",        # Parameter name (must match strategy __init__)
    min_value=100,             # Minimum value
    max_value=300,             # Maximum value
    param_type="int",          # Type: "int" or "float"
    step=None,                 # Step size for discrete sampling (optional)
    log=False,                 # Use logarithmic scale (optional)
)
```

**Examples:**

```python
# Integer parameter (e.g., period)
ParameterRange("atr_period", 10, 30, "int")

# Float with step (e.g., multiplier)
ParameterRange("atr_mult", 5.0, 20.0, "float", step=0.5)

# Float with logarithmic sampling (good for large ranges)
ParameterRange("learning_rate", 0.001, 1.0, "float", log=True)
```

### OptunaConfig

Configures the optimization process:

```python
OptunaConfig(
    n_trials=100,                    # Number of trials to run
    train_start_date="2025-01-01",  # Training period start
    train_end_date="2025-06-30",    # Training period end
    objective_metric=maximize_return, # Metric to optimize

    # Optional parameters
    test_start_date="2025-07-01",   # Test period start (optional)
    test_end_date="2025-12-31",     # Test period end (optional)
    timeout=3600,                    # Timeout in seconds
    n_jobs=1,                        # Number of parallel jobs
    sampler="tpe",                   # Sampler: "tpe", "random", "grid"
    pruner="median",                 # Pruner: "median", "none"
    study_name="my_optimization",    # Study name
    storage=None,                    # Database URL for persistence
    load_if_exists=True,            # Load existing study if available
)
```

## Objective Functions

Built-in objective functions:

```python
from capital_backtesting.optimization.config import (
    maximize_return,              # Total return %
    maximize_sharpe,              # Sharpe ratio
    maximize_profit_factor,       # Profit factor
    maximize_expectancy,          # Expectancy per trade
    maximize_return_over_drawdown # Return / Max drawdown
)
```

**Custom objective:**

```python
def custom_objective(metrics: PerformanceMetrics) -> float:
    """Custom objective: return with drawdown penalty."""
    return metrics.total_return_pct - (metrics.max_drawdown_pct * 0.5)

optuna_config = OptunaConfig(
    objective_metric=custom_objective,
    # ... other params
)
```

## OptimizationResult

The result object contains:

```python
result.best_params        # Dict of best parameters found
result.best_score         # Best objective value achieved
result.train_metrics      # PerformanceMetrics on training data
result.test_metrics       # PerformanceMetrics on test data (if available)
result.study              # Optuna Study object for advanced analysis
```

## Advanced Usage

### Parallel Execution

Run multiple trials in parallel:

```python
optuna_config = OptunaConfig(
    n_trials=100,
    n_jobs=4,  # Run 4 trials in parallel
    # ...
)
```

### Persistent Storage

Save optimization history to a database:

```python
optuna_config = OptunaConfig(
    storage="sqlite:///optimization.db",  # SQLite database
    study_name="3st_trailing_v1",
    load_if_exists=True,  # Resume if study exists
    # ...
)
```

### Sampling Strategies

**TPE (Tree-structured Parzen Estimator)** - Default, best for most cases:
```python
sampler="tpe"
```

**Random Sampling** - Good for baseline:
```python
sampler="random"
```

**Grid Search** - Exhaustive search (slow):
```python
sampler="grid"
```

### Pruning Strategies

**Median Pruner** - Stop unpromising trials early:
```python
pruner="median"
```

**No Pruning** - Run all trials to completion:
```python
pruner="none"
```

## Best Practices

### 1. Train/Test Split

Always use a train/test split to detect overfitting:

```python
# Good: 70/30 split
train: 2025-01-01 to 2025-06-30
test:  2025-07-01 to 2025-12-31
```

### 2. Parameter Ranges

Start with wide ranges, then narrow based on results:

```python
# First pass: wide range
ParameterRange("sma_length", 50, 500, "int")

# Second pass: narrow around best value (e.g., 180)
ParameterRange("sma_length", 150, 210, "int")
```

### 3. Step Size for Floats

Use appropriate step sizes to reduce search space:

```python
# Too granular: 901 possible values
ParameterRange("factor", 1.0, 10.0, "float", step=0.01)

# Good: 19 possible values
ParameterRange("factor", 1.0, 10.0, "float", step=0.5)
```

### 4. Check for Overfitting

Compare train vs test performance:

```python
train_return = result.train_metrics.total_return_pct
test_return = result.test_metrics.total_return_pct
degradation = (train_return - test_return) / train_return * 100

if degradation > 50:
    print("WARNING: Significant overfitting!")
```

### 5. Multiple Objectives

For complex optimization, consider a composite score:

```python
def balanced_objective(metrics: PerformanceMetrics) -> float:
    """Balance return, Sharpe, and drawdown."""
    return (
        metrics.total_return_pct * 0.5 +
        metrics.sharpe_ratio * 20 +
        -metrics.max_drawdown_pct * 0.3
    )
```

## Example: Full Optimization Workflow

```python
# 1. Load data
loader = DataLoader(data_dir="data")
df = loader.load_parquet(pattern="xauusd_1min_*.parquet")

# 2. Configure backtest
backtest_config = BacktestConfig(
    initial_capital=1000.0,
    leverage=20.0,
    commission=0.25,
)

# 3. Define parameters (all 9 parameters for 3ST Trailing)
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

# 4. Configure optimization
optuna_config = OptunaConfig(
    n_trials=100,
    train_start_date="2025-01-01",
    train_end_date="2025-06-30",
    test_start_date="2025-07-01",
    test_end_date="2025-12-31",
    objective_metric=maximize_return,
    sampler="tpe",
    n_jobs=4,  # Parallel execution
)

# 5. Run optimization
optimizer = StrategyOptimizer(
    strategy_class=Strategy3STTrailing,
    parameters=parameters,
    backtest_config=backtest_config,
)

result = optimizer.optimize(df, optuna_config)

# 6. Analyze results
print(f"Best score: {result.best_score:.2f}")
print(f"Best parameters:")
for param, value in result.best_params.items():
    print(f"  {param} = {value}")

print(f"\nTrain: {result.train_metrics.total_return_pct:.2f}%")
print(f"Test:  {result.test_metrics.total_return_pct:.2f}%")

# 7. Check overfitting
degradation = (
    (result.train_metrics.total_return_pct - result.test_metrics.total_return_pct)
    / result.train_metrics.total_return_pct * 100
)
print(f"Performance degradation: {degradation:.1f}%")
```

## Troubleshooting

### No trades generated

If trials return `-inf`, the strategy produces no trades:
- Check parameter ranges are reasonable
- Ensure data period is sufficient
- Verify strategy logic with default parameters first

### Optimization is slow

- Reduce parameter ranges
- Use larger step sizes for floats
- Enable parallel execution (`n_jobs > 1`)
- Use pruning to stop bad trials early

### Results are overfitted

- Increase test set size
- Use simpler parameter ranges
- Optimize for robust metrics (Sharpe, profit factor)
- Add regularization to objective function

## Scripts

### Quick Test (2 trials)
```bash
python scripts/test_optimization.py
```

### Full Optimization (10 trials)
```bash
python scripts/optimize_3st_trailing.py
```

Modify `n_trials` in the script for longer optimization runs.
