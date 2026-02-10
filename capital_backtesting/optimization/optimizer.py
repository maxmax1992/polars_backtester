"""Strategy optimizer using Optuna."""

from datetime import datetime, timedelta
from typing import Any

import numpy as np
import optuna
import polars as pl

from capital_backtesting.core.config import BacktestConfig
from capital_backtesting.core.engine import BacktestEngine
from capital_backtesting.core.metrics import PerformanceMetrics, calculate_metrics
from capital_backtesting.optimization.config import OptunaConfig, ParameterRange
from capital_backtesting.strategies.base import BaseStrategy


class OptimizationResult:
    """Result from strategy optimization."""

    def __init__(
        self,
        best_params: dict[str, Any],
        best_score: float,
        train_metrics: PerformanceMetrics,
        test_metrics: PerformanceMetrics | None,
        study: optuna.Study,
        cv_scores: list[float] | None = None,
    ):
        """
        Initialize optimization result.

        Args:
            best_params: Best parameters found
            best_score: Best score achieved (mean if CV)
            train_metrics: Metrics on training data (or full CV period)
            test_metrics: Metrics on test data (if available)
            study: Optuna study object
            cv_scores: Individual CV fold scores (if CV was used)
        """
        self.best_params = best_params
        self.best_score = best_score
        self.train_metrics = train_metrics
        self.test_metrics = test_metrics
        self.study = study
        self.cv_scores = cv_scores

    def __repr__(self) -> str:
        """String representation."""
        cv_info = ""
        if self.cv_scores:
            cv_mean = np.mean(self.cv_scores)
            cv_std = np.std(self.cv_scores)
            cv_info = f"  cv_mean={cv_mean:.4f} ± {cv_std:.4f},\n"

        return (
            f"OptimizationResult(\n"
            f"  best_score={self.best_score:.4f},\n"
            f"{cv_info}"
            f"  train_return={self.train_metrics.total_return_pct:.2f}%,\n"
            f"  test_return={self.test_metrics.total_return_pct if self.test_metrics else 'N/A'}%,\n"
            f"  best_params={self.best_params}\n"
            f")"
        )


class StrategyOptimizer:
    """
    Optimizer for trading strategies using Optuna.

    Example:
        >>> optimizer = StrategyOptimizer(
        ...     strategy_class=Strategy3STTrailing,
        ...     parameters=[
        ...         ParameterRange("sma_length", 100, 300, "int"),
        ...         ParameterRange("st1_factor", 1.0, 10.0, "float", step=0.5),
        ...     ],
        ...     backtest_config=config,
        ... )
        >>> result = optimizer.optimize(df, optuna_config)
    """

    def __init__(
        self,
        strategy_class: type[BaseStrategy],
        parameters: list[ParameterRange],
        backtest_config: BacktestConfig,
    ):
        """
        Initialize optimizer.

        Args:
            strategy_class: Strategy class to optimize
            parameters: List of parameter ranges to optimize
            backtest_config: Base backtest configuration
        """
        self.strategy_class = strategy_class
        self.parameters = parameters
        self.backtest_config = backtest_config

        # Will be set during optimization
        self.train_df: pl.DataFrame | None = None
        self.test_df: pl.DataFrame | None = None
        self.optuna_config: OptunaConfig | None = None

    def _create_cv_folds(self, df: pl.DataFrame, n_splits: int, test_days: int) -> list[tuple[pl.DataFrame, pl.DataFrame]]:
        """
        Create time-series CV folds using expanding window.

        Each fold backtests on progressively more data from the start:
        - Fold 1: Backtest on [START to 1/n]
        - Fold 2: Backtest on [START to 2/n]
        - Fold 3: Backtest on [START to 3/n]

        Example with 3 folds on 471 days:
        - Fold 1: Backtest on [0-157d]   (days 0-157)
        - Fold 2: Backtest on [0-314d]   (days 0-314)
        - Fold 3: Backtest on [0-471d]   (days 0-471, full period)

        Args:
            df: Full training dataset
            n_splits: Number of CV splits (folds)
            test_days: Unused (kept for API compatibility)

        Returns:
            List of (train_df, val_df) tuples where train_df is empty (not used)
            and val_df contains the backtest period
        """
        # Get date range
        min_date = df["timestamp"].min()
        max_date = df["timestamp"].max()
        total_days = (max_date - min_date).days

        # Divide total period into n_splits segments
        segment_days = total_days // n_splits

        folds = []

        for fold_idx in range(n_splits):
            # Each fold backtests from START to progressively further endpoint
            fold_start = min_date  # Always start from beginning
            fold_end = min_date + timedelta(days=segment_days * (fold_idx + 1))

            # Ensure last fold uses all data
            if fold_idx == n_splits - 1:
                fold_end = max_date

            # Filter data for this fold
            fold_df = df.filter(
                (pl.col("timestamp") >= fold_start) & (pl.col("timestamp") <= fold_end)
            )

            if len(fold_df) > 0:
                # Return empty train_df and fold_df as val_df for API compatibility
                # The backtest runs on the entire fold_df
                empty_df = df.head(0)  # Empty dataframe with same schema
                folds.append((empty_df, fold_df))

        if len(folds) == 0:
            raise ValueError(
                f"Cannot create any CV folds with {n_splits} splits from {total_days} total days"
            )

        return folds

    def _evaluate_metrics(self, metrics: PerformanceMetrics) -> float | tuple[float, ...]:
        """
        Evaluate metrics using objective function(s).

        Args:
            metrics: Performance metrics to evaluate

        Returns:
            Single score or tuple of scores for multi-objective
        """
        if self.optuna_config.is_multi_objective():
            # Multi-objective: return tuple of scores
            return tuple(obj_func(metrics) for obj_func in self.optuna_config.objective_metrics)
        else:
            # Single objective: return single score
            return self.optuna_config.objective_metric(metrics)

    def _create_objective(self):
        """Create the objective function for Optuna."""

        def objective(trial: optuna.Trial) -> float | tuple[float, ...]:
            """Objective function for a single trial."""
            # Suggest parameters
            params = {}
            for param_range in self.parameters:
                params[param_range.name] = param_range.suggest(trial)

            # Use CV if enabled
            if self.optuna_config.use_time_series_cv:
                # Create CV folds
                folds = self._create_cv_folds(
                    self.train_df,
                    self.optuna_config.cv_n_splits,
                    self.optuna_config.cv_test_size_days
                )

                # Handle multi-objective CV
                if self.optuna_config.is_multi_objective():
                    n_objectives = len(self.optuna_config.objective_metrics)
                    cv_scores = [[] for _ in range(n_objectives)]

                    for fold_idx, (train_fold, val_fold) in enumerate(folds):
                        strategy = self.strategy_class(self.backtest_config, **params)
                        engine = BacktestEngine(strategy)
                        result = engine.run(val_fold)
                        metrics = calculate_metrics(result)

                        if metrics is None or len(result.completed_trades) == 0:
                            for obj_idx in range(n_objectives):
                                cv_scores[obj_idx].append(float("-inf"))
                        else:
                            scores = self._evaluate_metrics(metrics)
                            for obj_idx, score in enumerate(scores):
                                cv_scores[obj_idx].append(score)

                    # Aggregate each objective separately
                    final_scores = []
                    for obj_idx in range(n_objectives):
                        valid_scores = [s for s in cv_scores[obj_idx] if s != float("-inf")]
                        if not valid_scores:
                            final_scores.append(float("-inf"))
                        else:
                            if self.optuna_config.cv_aggregation == "mean":
                                final_scores.append(float(np.mean(valid_scores)))
                            elif self.optuna_config.cv_aggregation == "median":
                                final_scores.append(float(np.median(valid_scores)))
                            else:  # worst
                                final_scores.append(float(np.min(valid_scores)))

                    # Store CV metrics
                    for obj_idx in range(n_objectives):
                        trial.set_user_attr(f"cv_scores_obj{obj_idx}", cv_scores[obj_idx])

                    return tuple(final_scores)

                else:
                    # Single-objective CV
                    cv_scores = []
                    for fold_idx, (train_fold, val_fold) in enumerate(folds):
                        strategy = self.strategy_class(self.backtest_config, **params)
                        engine = BacktestEngine(strategy)
                        result = engine.run(val_fold)
                        metrics = calculate_metrics(result)

                        if metrics is None or len(result.completed_trades) == 0:
                            cv_scores.append(float("-inf"))
                        else:
                            score = self._evaluate_metrics(metrics)
                            cv_scores.append(score)

                    # Aggregate scores
                    valid_scores = [s for s in cv_scores if s != float("-inf")]
                    if not valid_scores:
                        return float("-inf")

                    if self.optuna_config.cv_aggregation == "mean":
                        final_score = float(np.mean(valid_scores))
                    elif self.optuna_config.cv_aggregation == "median":
                        final_score = float(np.median(valid_scores))
                    else:  # worst
                        final_score = float(np.min(valid_scores))

                    # Store CV metrics
                    trial.set_user_attr("cv_scores", cv_scores)
                    trial.set_user_attr("cv_mean", np.mean(valid_scores))
                    trial.set_user_attr("cv_std", np.std(valid_scores))

                    return final_score

            else:
                # Standard single train/val split (no CV)
                strategy = self.strategy_class(self.backtest_config, **params)
                engine = BacktestEngine(strategy)
                result = engine.run(self.train_df)
                metrics = calculate_metrics(result)

                if metrics is None or len(result.completed_trades) == 0:
                    if self.optuna_config.is_multi_objective():
                        return tuple([float("-inf")] * len(self.optuna_config.objective_metrics))
                    else:
                        return float("-inf")

                scores = self._evaluate_metrics(metrics)

                # Store metrics as user attributes
                trial.set_user_attr("train_trades", metrics.total_trades)
                trial.set_user_attr("train_return", metrics.total_return_pct)
                trial.set_user_attr("train_win_rate", metrics.win_rate)
                trial.set_user_attr("train_profit_factor", metrics.profit_factor)

                return scores

        return objective

    def _split_data(
        self, df: pl.DataFrame, config: OptunaConfig
    ) -> tuple[pl.DataFrame, pl.DataFrame | None]:
        """
        Split data into train and test sets.

        Args:
            df: Full dataset
            config: Optuna configuration

        Returns:
            Tuple of (train_df, test_df)
        """
        # Filter training data
        train_start = datetime.fromisoformat(config.train_start_date)
        train_end = datetime.fromisoformat(config.train_end_date)

        train_df = df.filter(
            (pl.col("timestamp") >= train_start) & (pl.col("timestamp") <= train_end)
        )

        # Filter test data if specified
        test_df = None
        if config.test_start_date and config.test_end_date:
            test_start = datetime.fromisoformat(config.test_start_date)
            test_end = datetime.fromisoformat(config.test_end_date)

            test_df = df.filter(
                (pl.col("timestamp") >= test_start) & (pl.col("timestamp") <= test_end)
            )

        return train_df, test_df

    def optimize(self, df: pl.DataFrame, config: OptunaConfig) -> OptimizationResult:
        """
        Run optimization.

        Args:
            df: Full dataset
            config: Optuna configuration

        Returns:
            OptimizationResult with best parameters and metrics
        """
        print("🔧 Starting optimization...")
        print(f"   Strategy: {self.strategy_class.__name__}")
        print(f"   Trials: {config.n_trials}")
        print(f"   Parameters to optimize: {len(self.parameters)}")

        # Store config
        self.optuna_config = config

        # Split data
        self.train_df, self.test_df = self._split_data(df, config)
        print("\n📊 Data split:")
        if config.use_time_series_cv:
            print(f"   CV Training: {len(self.train_df):,} candles ({config.train_start_date} to {config.train_end_date})")
            print(f"   CV Folds: {config.cv_n_splits}")
            print(f"   CV Test Size: {config.cv_test_size_days} days per fold")
            print(f"   CV Aggregation: {config.cv_aggregation}")
        else:
            print(f"   Train: {len(self.train_df):,} candles ({config.train_start_date} to {config.train_end_date})")

        if self.test_df is not None:
            print(f"   Test:  {len(self.test_df):,} candles ({config.test_start_date} to {config.test_end_date})")

        # Create sampler
        if config.sampler == "tpe":
            sampler = optuna.samplers.TPESampler(seed=42)
        elif config.sampler == "random":
            sampler = optuna.samplers.RandomSampler(seed=42)
        else:
            sampler = optuna.samplers.GridSampler({})

        # Create pruner
        if config.pruner == "median":
            pruner = optuna.pruners.MedianPruner()
        else:
            pruner = optuna.pruners.NopPruner()

        # Create study
        if config.is_multi_objective():
            # Multi-objective: all objectives are maximized
            directions = ["maximize"] * len(config.objective_metrics)
            study = optuna.create_study(
                directions=directions,
                sampler=sampler,
                pruner=pruner,
                study_name=config.study_name,
                storage=config.storage,
                load_if_exists=config.load_if_exists,
            )
            print(f"   Multi-objective: {len(directions)} objectives")
        else:
            # Single objective
            study = optuna.create_study(
                direction="maximize",
                sampler=sampler,
                pruner=pruner,
                study_name=config.study_name,
                storage=config.storage,
                load_if_exists=config.load_if_exists,
            )

        # Run optimization
        print(f"\n🚀 Running optimization...\n")
        study.optimize(
            self._create_objective(),
            n_trials=config.n_trials,
            timeout=config.timeout,
            n_jobs=config.n_jobs,
            show_progress_bar=True,
        )

        # Get best parameters
        print("\n✅ Optimization complete!")

        if config.is_multi_objective():
            # Multi-objective: select best trial from Pareto front
            # For now, just pick the first one or one with best return
            pareto_trials = study.best_trials
            print(f"   Pareto front: {len(pareto_trials)} non-dominated solutions")

            # Pick trial with best first objective (usually return)
            best_trial = max(pareto_trials, key=lambda t: t.values[0])
            best_params = best_trial.params
            best_score = best_trial.values[0]  # First objective
            print(f"   Selected trial (best objective 1): {best_trial.values}")
        else:
            # Single objective
            best_params = study.best_params
            best_score = study.best_value
            print(f"   Best score: {best_score:.4f}")

        # Get CV scores if available
        cv_scores = None
        if config.use_time_series_cv:
            if config.is_multi_objective():
                # For multi-objective CV, store all objective scores
                pass  # TODO: implement if needed
            elif hasattr(study.best_trial, 'user_attrs') and 'cv_scores' in study.best_trial.user_attrs:
                cv_scores = study.best_trial.user_attrs['cv_scores']
                cv_mean = study.best_trial.user_attrs['cv_mean']
                cv_std = study.best_trial.user_attrs['cv_std']
                print(f"   CV Mean: {cv_mean:.4f} ± {cv_std:.4f}")

        print(f"   Best parameters: {best_params}")

        # Evaluate best parameters on full training data
        print("\n📊 Evaluating best parameters on full training period...")
        strategy = self.strategy_class(self.backtest_config, **best_params)
        engine = BacktestEngine(strategy)
        train_result = engine.run(self.train_df)
        train_metrics = calculate_metrics(train_result)

        # Evaluate on test data if available
        test_metrics = None
        if self.test_df is not None:
            print("📊 Evaluating best parameters on hold-out test data...")
            test_result = engine.run(self.test_df)
            test_metrics = calculate_metrics(test_result)

        return OptimizationResult(
            best_params=best_params,
            best_score=best_score,
            train_metrics=train_metrics,
            test_metrics=test_metrics,
            study=study,
            cv_scores=cv_scores,
        )

    def print_parameter_ranges(self):
        """Print the parameter ranges being optimized."""
        print("\n📋 Parameter Ranges:")
        print("=" * 60)
        for param in self.parameters:
            step_info = f", step={param.step}" if param.step else ""
            log_info = " (log scale)" if param.log else ""
            print(
                f"  {param.name:20} [{param.min_value}, {param.max_value}] "
                f"({param.param_type}{step_info}){log_info}"
            )
        print("=" * 60)
