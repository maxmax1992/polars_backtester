# Multi-Objective Optimization - Complete

## ✅ Implementation Summary

Successfully added **Multi-Objective Optimization** support using Optuna's Pareto front optimization. Now you can optimize for multiple competing objectives simultaneously (e.g., maximize return AND minimize drawdown).

**UPDATED (Feb 2026)**: 3-fold time-series CV is now **enabled by default** for both single-objective and multi-objective optimization.

## 🎯 What is Multi-Objective Optimization?

Instead of optimizing a single metric, multi-objective optimization finds parameter sets that offer the best **trade-offs** between multiple objectives.

### Example: Return vs Drawdown

- **High return** often comes with **high drawdown** (risk)
- **Low drawdown** often means **lower returns** (conservative)
- **Pareto front** = set of solutions where improving one objective worsens another

```
Return %
   ↑
   │     A (1730%, 57% DD) ← High return, high risk
   │   B (1648%, 54% DD)   ← Balanced
   │ C (1405%, 54% DD)     ← Lower return, similar risk
   │
   └────────────────────→ Drawdown %
```

## 🎨 Key Features

### 1. Multiple Objectives

Specify list of objectives instead of single objective:

```python
objective_metrics=[
    maximize_return,      # Objective 1
    minimize_drawdown,    # Objective 2
]
```

### 2. Pareto Front

Optuna finds all **non-dominated** solutions:
- Solution A dominates B if A is better in all objectives
- Pareto front = set of non-dominated solutions
- You choose which trade-off you prefer

### 3. Automatic Selection

System automatically selects "best" solution (highest first objective), but you can inspect all Pareto solutions.

## 💻 Usage

### Single-Objective (Default)

```python
# CV is enabled by default with 3 folds
optuna_config = OptunaConfig(
    n_trials=50,
    train_start_date="2025-01-01",
    train_end_date="2025-09-30",  # Training period for CV
    test_start_date="2025-10-01",
    test_end_date="2025-12-31",
    objective_metric=maximize_return,  # Single objective
)
```

### Multi-Objective

```python
# CV is enabled by default with 3 folds
optuna_config = OptunaConfig(
    n_trials=50,
    train_start_date="2025-01-01",
    train_end_date="2025-09-30",
    test_start_date="2025-10-01",
    test_end_date="2025-12-31",
    objective_metrics=[  # List of objectives
        maximize_return,
        minimize_drawdown,
    ],
)
```

## 📊 Test Results

Ran 10 trials with 3 parameters:

```
Pareto Front (3 Non-Dominated Solutions):
Trial   Return %    1-DD      Params
  0     1647.51    0.4598    sma=187, factor=8.0, mult=14.0
  3     1730.28    0.4283    sma=221, factor=3.0, mult=16.0  ← Selected
  6     1404.52    0.4632    sma=193, factor=4.0, mult=14.0
```

**Interpretation**:
- **Trial 3**: Highest return (1730%) but higher drawdown (57%)
- **Trial 6**: Lower return (1405%) but lowest drawdown (54%)
- **Trial 0**: Middle ground

## 🎨 Available Objective Functions

### Return-Based
```python
maximize_return               # Total return %
maximize_expectancy           # Expectancy per trade
maximize_return_over_drawdown # Return / drawdown ratio
```

### Risk-Based
```python
minimize_drawdown    # Minimize max drawdown (returns 1 - DD%)
maximize_stability   # Inverse of drawdown volatility
```

### Performance-Based
```python
maximize_sharpe          # Sharpe ratio
maximize_profit_factor   # Profit factor
```

### Custom
```python
def my_objective(metrics: PerformanceMetrics) -> float:
    """Custom objective function."""
    return metrics.total_return_pct / (1 + metrics.max_drawdown_pct)
```

## 📁 Files Modified/Created

### Modified

1. **`capital_backtesting/optimization/config.py`**
   - Added `objective_metrics` parameter (list)
   - Added `is_multi_objective()` method
   - Added `minimize_drawdown()` and `maximize_stability()` functions
   - Added validation in `__post_init__()`

2. **`capital_backtesting/optimization/optimizer.py`**
   - Added `_evaluate_metrics()` method
   - Modified `_create_objective()` to return tuple for multi-objective
   - Updated CV handling for multi-objective
   - Modified study creation for multi-objective
   - Updated result handling to show Pareto front

### Created

3. **`scripts/optimize_multi_objective.py`**
   - Example script demonstrating multi-objective optimization
   - Shows Pareto front display

## 🚀 Quick Start

### Test Multi-Objective (10 trials, ~15 seconds)

```bash
python scripts/optimize_multi_objective.py
```

### Customize Objectives

Edit `scripts/optimize_multi_objective.py`:

```python
objective_metrics=[
    maximize_return,          # Maximize return
    minimize_drawdown,        # Minimize drawdown
    maximize_sharpe,          # Maximize Sharpe
    # Add more objectives...
]
```

## 💡 Common Use Cases

### 1. Return vs Drawdown (Risk-Adjusted)

```python
objective_metrics=[
    maximize_return,
    minimize_drawdown,
]
```

**Use when**: Want to balance profits and risk

### 2. Return vs Sharpe (Quality)

```python
objective_metrics=[
    maximize_return,
    maximize_sharpe,
]
```

**Use when**: Want high returns with consistent performance

### 3. Return vs Trade Count (Frequency)

```python
def minimize_trades(metrics):
    return -metrics.total_trades  # Negative for maximization

objective_metrics=[
    maximize_return,
    minimize_trades,
]
```

**Use when**: Want profits with fewer trades (lower cost)

### 4. Three Objectives

```python
objective_metrics=[
    maximize_return,
    minimize_drawdown,
    maximize_profit_factor,
]
```

**Use when**: Want to optimize multiple aspects simultaneously

## 📊 Understanding the Pareto Front

### Example Output

```
Trial   Return %    1-DD      Trade-off
  0     1730.28    0.4283    High return, higher risk
  1     1647.51    0.4598    Balanced
  2     1404.52    0.4632    Lower return, lower risk
```

### How to Choose

1. **Aggressive**: Pick trial with highest return (accept higher drawdown)
2. **Conservative**: Pick trial with highest 1-DD (lowest drawdown)
3. **Balanced**: Pick middle ground

**Remember**: `1-DD` closer to 1.0 = lower drawdown
- 1.0 = 0% drawdown (perfect)
- 0.5 = 50% drawdown
- 0.0 = 100% drawdown (complete loss)

## 🎯 Best Practices

### 1. Start with 2 Objectives

```python
# Good: Easy to understand trade-offs
objective_metrics=[maximize_return, minimize_drawdown]

# Avoid: Too many objectives make trade-offs complex
objective_metrics=[obj1, obj2, obj3, obj4, obj5]
```

### 2. Use Meaningful Objectives

```python
# Good: Clear trade-off
objective_metrics=[maximize_return, minimize_drawdown]

# Poor: Correlated objectives (redundant)
objective_metrics=[maximize_return, maximize_expectancy]
```

### 3. Run More Trials

Multi-objective needs more trials to find good Pareto front:
- Single-objective: 20-50 trials
- Multi-objective: 50-100 trials

### 4. Inspect Pareto Front

Don't just use the auto-selected solution:

```python
# Access Pareto front
pareto_trials = result.study.best_trials

# Compare solutions
for trial in pareto_trials:
    print(f"Return: {trial.values[0]:.2f}%, DD: {1-trial.values[1]:.2f}%")
    print(f"Params: {trial.params}")
```

## ⚡ Performance Notes

- Multi-objective is same speed as single-objective
- Finding Pareto front is automatic (no extra time)
- More objectives = more trials needed for good coverage

## 🔧 Technical Details

### Objective Functions

All objectives are **maximized** by Optuna. For minimization:

```python
def minimize_drawdown(metrics):
    return 1.0 - (metrics.max_drawdown_pct / 100.0)
    # Returns: 1.0 for 0% DD, 0.0 for 100% DD
```

### Non-Dominated Solutions

Solution A dominates B if:
- A is better than B in at least one objective
- A is not worse than B in any objective

Pareto front = all non-dominated solutions

### Selection Strategy

Current implementation selects solution with:
- Highest first objective (usually return)

Can be customized to:
- Best Sharpe: `max(pareto_trials, key=lambda t: sharpe_from_params(t.params))`
- Best balance: Weighted combination of objectives

## 📚 Resources

- **Optuna Multi-Objective Docs**: https://optuna.readthedocs.io/en/stable/tutorial/10_key_features/003_multi_objective.html
- **Pareto Optimality**: https://en.wikipedia.org/wiki/Pareto_efficiency

## 🎉 Summary

Multi-objective optimization is now fully integrated! Use it to:
1. Find parameter sets with good risk-adjusted returns
2. Understand trade-offs between competing objectives
3. Choose solutions based on your risk tolerance
4. Get multiple good solutions instead of just one

**Example command**:
```bash
python scripts/optimize_multi_objective.py
```

Customize by editing `objective_metrics` list in the script!
