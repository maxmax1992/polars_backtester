"""Utilities for saving and loading optimization results."""

import json
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from capital_backtesting.metrics import PerformanceMetrics


def save_optimization_result(
    best_params: dict[str, Any],
    train_metrics: Any,  # PerformanceMetrics
    test_metrics: Any | None,  # PerformanceMetrics | None
    n_trials: int,
    cv_folds: int,
    output_dir: Path | str = "optimization_runs",
) -> tuple[Path, Path]:
    """
    Save optimization results with timestamp.

    Args:
        best_params: Optimized hyperparameters
        train_metrics: Training performance metrics
        test_metrics: Test performance metrics (optional)
        n_trials: Number of optimization trials
        cv_folds: Number of CV folds used
        output_dir: Directory to save results

    Returns:
        Tuple of (timestamped_path, latest_path)
    """
    runs_dir = Path(output_dir)
    runs_dir.mkdir(exist_ok=True)

    timestamp = datetime.now().strftime("%m_%H_%d_%Y")
    timestamped_file = runs_dir / f"best_params_3st_{timestamp}.json"

    output_data = {
        "timestamp": datetime.now().isoformat(),
        "n_trials": n_trials,
        "cv_folds": cv_folds,
        "best_params": best_params,
        "train_metrics": {
            "return_pct": train_metrics.total_return_pct,
            "max_drawdown_pct": train_metrics.max_drawdown_pct,
            "sharpe_ratio": train_metrics.sharpe_ratio,
            "total_trades": train_metrics.total_trades,
            "win_rate": train_metrics.win_rate,
        },
        "test_metrics": (
            {
                "return_pct": test_metrics.total_return_pct,
                "max_drawdown_pct": test_metrics.max_drawdown_pct,
                "sharpe_ratio": test_metrics.sharpe_ratio,
                "total_trades": test_metrics.total_trades,
                "win_rate": test_metrics.win_rate,
            }
            if test_metrics
            else None
        ),
    }

    with open(timestamped_file, "w") as f:
        json.dump(output_data, f, indent=2)

    latest_file = Path("best_params_3st.json")
    with open(latest_file, "w") as f:
        json.dump(best_params, f, indent=2)

    return timestamped_file, latest_file


def load_optimization_result(file_path: Path | str | None = None) -> dict[str, Any]:
    """
    Load optimization results.

    Args:
        file_path: Path to results file. If None, loads latest from root.
                  If timestamp string (MM_HH_DD_YYYY), loads from optimization_runs.

    Returns:
        Dictionary with best_params and metadata

    Raises:
        FileNotFoundError: If file doesn't exist
    """
    if file_path is None:
        file_path = Path("best_params_3st.json")
        with open(file_path) as f:
            return {"best_params": json.load(f)}

    path = Path(file_path)

    if not path.suffix:
        timestamp = str(file_path)
        path = Path(f"optimization_runs/best_params_3st_{timestamp}.json")

    if not path.exists():
        raise FileNotFoundError(f"Optimization result not found: {path}")

    with open(path) as f:
        return json.load(f)


def list_optimization_runs(output_dir: Path | str = "optimization_runs") -> list[Path]:
    """
    List all optimization run files.

    Args:
        output_dir: Directory containing optimization runs

    Returns:
        List of paths sorted by modification time (newest first)
    """
    runs_dir = Path(output_dir)
    if not runs_dir.exists():
        return []

    return sorted(
        runs_dir.glob("best_params_3st_*.json"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
