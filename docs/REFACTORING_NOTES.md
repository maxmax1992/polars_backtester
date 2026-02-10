# Refactoring Notes

## Overview

The codebase has been refactored into a modular Python package called `capital_backtesting`. This enables:

1. **Easy backtesting** of strategies with clean API
2. **Modular design** for easy adoption and extension
3. **Reverse-engineering** TradingView PineScript strategies

## New Structure

```
capital_backtesting/                  # Main package (installed via pip install -e .)
├── core/                            # Core backtesting engine
│   ├── __init__.py
│   ├── config.py                    # BacktestConfig, TradeResult, BacktestResult
│   ├── engine.py                    # BacktestEngine
│   └── metrics.py                   # PerformanceMetrics, calculate_metrics
├── indicators/                      # Technical indicators
│   ├── __init__.py
│   ├── base.py                      # Base utilities (rma, true_range, hl2)
│   ├── trend.py                     # Trend indicators (SMA, EMA, Supertrend)
│   ├── momentum.py                  # Momentum indicators (RSI, DMI, ADX)
│   ├── volatility.py                # Volatility indicators (ATR)
│   └── pinescript.py                # NumPy-based PineScript-compatible indicators
├── strategies/                      # Strategy implementations
│   ├── __init__.py
│   ├── base.py                      # BaseStrategy abstract class
│   └── reverse_engineered/          # Strategies reverse-engineered from TradingView
│       ├── __init__.py
│       ├── strategy_45s.py          # 45s Supertrend strategy
│       └── strategy_45s_v2.py       # Refactored version using BaseStrategy
├── data/                            # Data management
│   ├── __init__.py
│   ├── downloader.py                # CapitalComDownloader
│   └── loader.py                    # DataLoader with caching
└── utils/                           # Utility functions
    └── __init__.py

scripts/                             # Executable scripts (not part of package)
├── run_backtest_simple.py           # Simple backtest example (NEW - recommended)
├── run_backtest.py                  # Legacy - consider migrating to new API
├── run_backtest_v2.py               # Legacy
├── optimize_strategy_optuna.py      # Hyperparameter optimization
└── ...

tests/                               # Test data and test files
└── {strategy_name}/
    ├── *.csv                        # TradingView exported trades
    └── *.pine                       # PineScript strategy code
```

## Migration from Old Structure

### Old Imports (src/)
```python
from src.strategy_45s import Strategy45s
from src.pinescript_indicators import ta
from src.backtest_config import BacktestConfig
from src.backtest_engine import BacktestEngine
```

### New Imports (capital_backtesting/)
```python
from capital_backtesting import BacktestConfig, BacktestEngine
from capital_backtesting.strategies import Strategy45s, Strategy45sV2
from capital_backtesting.indicators.pinescript import ta
from capital_backtesting.data import DataLoader
```

## Key Improvements

1. **Installable Package**: Use `pip install -e .` to install in editable mode
2. **Clean Imports**: Import from `capital_backtesting` instead of relative imports
3. **Modular Design**: Easy to add new strategies and indicators
4. **Separation of Concerns**:
   - Core: Backtesting engine logic
   - Indicators: Technical analysis calculations
   - Strategies: Trading strategy implementations
   - Data: Data management and caching
5. **Two Indicator APIs**:
   - Polars-based (preferred): Fast, modern, functional
   - NumPy-based PineScript (for reverse-engineering): Exact TradingView matching

## Usage Examples

### Simple Backtest
```python
from capital_backtesting import BacktestConfig, BacktestEngine
from capital_backtesting.strategies import Strategy45sV2
from capital_backtesting.data import DataLoader

# Load data
loader = DataLoader()
df = loader.load_parquet()

# Configure and run
config = BacktestConfig(initial_capital=1000.0, leverage=20.0, commission=0.25)
strategy = Strategy45sV2(config)
engine = BacktestEngine(strategy)
result = engine.run(df)
```

### Adding New Strategy
```python
from capital_backtesting.strategies.base import BaseStrategy
from capital_backtesting.indicators.pinescript import TA
import numpy as np
import polars as pl

class MyStrategy(BaseStrategy):
    def calculate_indicators(self, df: pl.DataFrame) -> dict[str, np.ndarray]:
        # Calculate indicators using TA class
        ...

    def check_entry_conditions(self, i, close, high, low, indicators) -> bool:
        # Entry logic
        ...

    def calculate_exit_stop(self, ...) -> float:
        # Exit logic
        ...

    def get_warmup_period(self) -> int:
        return 900  # Bars needed for warmup

    def get_strategy_params(self) -> dict:
        return {"param1": value1, ...}
```

## Files Removed

- `src/` directory (moved to `capital_backtesting/`)
- Old imports no longer work

## Next Steps

1. Update remaining scripts to use new imports
2. Add more reverse-engineered strategies to `strategies/reverse_engineered/`
3. Add comprehensive tests
4. Add CLI tool using Click for common operations
