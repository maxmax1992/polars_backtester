"""Configuration classes for Optuna optimization."""

from dataclasses import dataclass
from typing import Callable, Literal

from capital_backtesting.core.metrics import PerformanceMetrics


@dataclass
class ParameterRange:
    """
    Configuration for a parameter to optimize.

    Attributes:
        name: Parameter name
        min_value: Minimum value
        max_value: Maximum value
        param_type: Type of parameter ('int' or 'float')
        step: Step size for sampling (optional, for floats)
        log: Use logarithmic sampling (optional)
    """

    name: str
    min_value: float
    max_value: float
    param_type: Literal["int", "float"] = "float"
    step: float | None = None
    log: bool = False

    def suggest(self, trial, trial_name: str | None = None):
        """
        Suggest a value for this parameter using Optuna trial.

        Args:
            trial: Optuna trial object
            trial_name: Optional name override for the parameter

        Returns:
            Suggested parameter value
        """
        name = trial_name or self.name

        if self.param_type == "int":
            return trial.suggest_int(name, int(self.min_value), int(self.max_value), log=self.log)
        else:
            if self.step:
                return trial.suggest_float(name, self.min_value, self.max_value, step=self.step)
            else:
                return trial.suggest_float(name, self.min_value, self.max_value, log=self.log)


@dataclass
class OptunaConfig:
    """
    Configuration for Optuna optimization.

    Attributes:
        n_trials: Number of optimization trials
        timeout: Timeout in seconds (optional)
        n_jobs: Number of parallel jobs (1 = sequential)
        sampler: Optuna sampler type ('tpe', 'random', 'grid')
        pruner: Optuna pruner type ('median', 'none')
        train_start_date: Start date for training period (or CV start)
        train_end_date: End date for training period (or CV end)
        test_start_date: Start date for test period (optional)
        test_end_date: End date for test period (optional)
        objective_metric: Function to extract score from PerformanceMetrics (single-objective)
        objective_metrics: List of functions for multi-objective optimization (overrides objective_metric)
        use_time_series_cv: Enable time-series K-Fold cross-validation
        cv_n_splits: Number of CV splits (only if use_time_series_cv=True)
        cv_test_size_days: Test size in days for each CV fold
        cv_aggregation: How to aggregate CV scores ('mean', 'median', 'worst')
        study_name: Name for the Optuna study
        storage: Database URL for Optuna storage (optional)
        load_if_exists: Load existing study if available
    """

    n_trials: int
    train_start_date: str
    train_end_date: str
    objective_metric: Callable[[PerformanceMetrics], float] | None = None
    objective_metrics: list[Callable[[PerformanceMetrics], float]] | None = None
    timeout: int | None = None
    n_jobs: int = 1
    sampler: Literal["tpe", "random", "grid"] = "tpe"
    pruner: Literal["median", "none"] = "median"
    test_start_date: str | None = None
    test_end_date: str | None = None
    use_time_series_cv: bool = True  # Enable CV by default
    cv_n_splits: int = 3  # Default to 3 folds
    cv_test_size_days: int = 30
    cv_aggregation: Literal["mean", "median", "worst"] = "mean"
    study_name: str = "strategy_optimization"
    storage: str | None = None
    load_if_exists: bool = True

    def __post_init__(self):
        """Validate configuration."""
        if self.objective_metric is None and self.objective_metrics is None:
            raise ValueError("Must specify either objective_metric or objective_metrics")
        if self.objective_metric is not None and self.objective_metrics is not None:
            raise ValueError("Cannot specify both objective_metric and objective_metrics")

    def is_multi_objective(self) -> bool:
        """Check if this is multi-objective optimization."""
        return self.objective_metrics is not None and len(self.objective_metrics) > 1


# Common objective functions
def maximize_return(metrics: PerformanceMetrics) -> float:
    """Maximize total return percentage."""
    return metrics.total_return_pct


def maximize_sharpe(metrics: PerformanceMetrics) -> float:
    """Maximize Sharpe ratio."""
    return metrics.sharpe_ratio


def maximize_profit_factor(metrics: PerformanceMetrics) -> float:
    """Maximize profit factor."""
    return metrics.profit_factor


def maximize_expectancy(metrics: PerformanceMetrics) -> float:
    """Maximize expectancy per trade."""
    return metrics.expectancy


def maximize_return_over_drawdown(metrics: PerformanceMetrics) -> float:
    """Maximize return / max drawdown ratio."""
    if metrics.max_drawdown_pct == 0:
        return float("inf")
    return metrics.total_return_pct / metrics.max_drawdown_pct


def minimize_drawdown(metrics: PerformanceMetrics) -> float:
    """Minimize max drawdown (returns 1 - drawdown for maximization)."""
    return 1.0 - (metrics.max_drawdown_pct / 100.0)


def maximize_stability(metrics: PerformanceMetrics) -> float:
    """Maximize stability (inverse of drawdown volatility)."""
    return 1.0 / (1.0 + metrics.max_drawdown_pct)
