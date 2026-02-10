"""
Capital Backtesting Framework

A modular Python framework for backtesting trading strategies with support for
reverse-engineering TradingView PineScript strategies.

## Quick Start

```python
from capital_backtesting import BacktestEngine, BacktestConfig
from capital_backtesting.strategies import Strategy45s
from capital_backtesting.data import DataLoader

# Load data
loader = DataLoader()
df = loader.load_parquet()

# Configure backtest
config = BacktestConfig(
    initial_capital=1000.0,
    leverage=20.0,
    commission=0.25
)

# Run backtest
strategy = Strategy45s(config)
engine = BacktestEngine(strategy)
result = engine.run(df)
```
"""

from capital_backtesting.core.config import BacktestConfig, BacktestResult, TradeResult
from capital_backtesting.core.engine import BacktestEngine
from capital_backtesting.core.metrics import PerformanceMetrics, calculate_metrics, print_metrics
from capital_backtesting.optimization import OptunaConfig, ParameterRange, StrategyOptimizer
from capital_backtesting.strategies.base import BaseStrategy
from capital_backtesting.utils.plotting import plot_equity_curve, plot_trade_distribution

__version__ = "0.1.0"

__all__ = [
    "BacktestConfig",
    "BacktestResult",
    "TradeResult",
    "BacktestEngine",
    "BaseStrategy",
    "PerformanceMetrics",
    "calculate_metrics",
    "print_metrics",
    "plot_equity_curve",
    "plot_trade_distribution",
    "OptunaConfig",
    "ParameterRange",
    "StrategyOptimizer",
]
