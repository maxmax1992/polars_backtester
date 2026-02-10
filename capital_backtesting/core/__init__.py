"""Core backtesting engine and configuration."""

from capital_backtesting.core.config import BacktestConfig, BacktestResult, TradeResult
from capital_backtesting.core.engine import BacktestEngine
from capital_backtesting.core.metrics import PerformanceMetrics, calculate_metrics, print_metrics

__all__ = [
    "BacktestConfig",
    "BacktestResult",
    "TradeResult",
    "BacktestEngine",
    "PerformanceMetrics",
    "calculate_metrics",
    "print_metrics",
]
