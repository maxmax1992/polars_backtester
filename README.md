# Capital Backtesting Framework

Modular Python package for backtesting and reverse-engineering TradingView PineScript strategies.

## Installation

```bash
pip install -e .
```

## Quick Start

Run the example script:
```bash
python scripts/run_backtest_simple.py
```

Or use in your code:

```python
from capital_backtesting import BacktestConfig, BacktestEngine, calculate_metrics, print_metrics
from capital_backtesting.strategies import Strategy45sV2
from capital_backtesting.data import DataLoader

# Load data
loader = DataLoader(data_dir="data")
df = loader.load_parquet()

# Configure and run backtest
config = BacktestConfig(initial_capital=1000.0, leverage=20.0, commission=0.25)
strategy = Strategy45sV2(config)
result = BacktestEngine(strategy).run(df)

# Print metrics and plot results
metrics = calculate_metrics(result)
if metrics:
    print_metrics(metrics, config)

# Plot equity curve
from capital_backtesting import plot_equity_curve
plot_equity_curve(result, title="My Strategy - Equity Curve")
```

## Project Structure

```
capital_backtesting/              # Main package
├── core/                        # Backtesting engine, config, metrics
├── indicators/                  # Technical indicators (Polars & NumPy)
├── strategies/                  # Strategy implementations
│   ├── base.py                 # BaseStrategy abstract class
│   └── reverse_engineered/     # TradingView strategies
├── data/                        # Data download & loading utilities
└── utils/                       # Helper functions

scripts/                         # Example scripts
├── run_backtest_simple.py      # Simple backtest example
├── optimize_strategy_optuna.py # Hyperparameter optimization
└── ...

tests/                          # Test data and validation
└── {strategy_name}/
    ├── *.csv                   # TradingView exported trades
    └── *.pine                  # PineScript code
```

## Creating a New Strategy

1. Create a new file in `capital_backtesting/strategies/reverse_engineered/`
2. Extend `BaseStrategy` and implement required methods:

```python
from capital_backtesting.strategies.base import BaseStrategy
from capital_backtesting.core.config import BacktestConfig
from capital_backtesting.indicators.pinescript import TA
import numpy as np
import polars as pl

class MyStrategy(BaseStrategy):
    def __init__(self, config: BacktestConfig):
        super().__init__(config)
        # Initialize strategy parameters
        self.rsi_period = 14
        self.rsi_oversold = 30

    def calculate_indicators(self, df: pl.DataFrame) -> dict[str, np.ndarray]:
        """Calculate all needed indicators."""
        high = df["high"].to_numpy()
        low = df["low"].to_numpy()
        close = df["close"].to_numpy()

        # Use TA class for PineScript-compatible indicators
        rsi = TA.sma(close, self.rsi_period)

        return {"rsi": rsi}

    def check_entry_conditions(self, i: int, close, high, low, indicators) -> bool:
        """Check if we should enter a trade."""
        return indicators["rsi"][i] < self.rsi_oversold

    def calculate_exit_stop(self, i, entry_price, highest_since_entry,
                           bars_since_entry, high, low, close,
                           indicators, current_stop) -> float:
        """Calculate stop loss."""
        return entry_price * 0.98  # 2% stop loss

    def get_warmup_period(self) -> int:
        """Return warmup period needed."""
        return self.rsi_period

    def get_strategy_params(self) -> dict:
        """Return strategy parameters."""
        return {
            "rsi_period": self.rsi_period,
            "rsi_oversold": self.rsi_oversold
        }
```

3. Add to `capital_backtesting/strategies/reverse_engineered/__init__.py`
4. Test your strategy!

## Reverse Engineering TradingView Strategies

This framework is designed to help reverse-engineer TradingView PineScript strategies:

1. **Export trades** from TradingView to CSV (place in `tests/{strategy_name}/`)
2. **Copy PineScript code** to `tests/{strategy_name}/target_strategy.pine`
3. **Implement strategy** using `BaseStrategy` and `TA` indicators
4. **Validate** by comparing with exported trades
5. **Optimize** using Optuna for hyperparameter tuning

### Workflow

```
TradingView Strategy
    ↓
Export trades.csv + strategy.pine
    ↓
Implement in Python (use TA indicators for exact match)
    ↓
Validate against exported trades
    ↓
Optimize on larger dataset
    ↓
Test on out-of-sample data
```

## Key Components

### Indicators

Two APIs available:

**Polars-based (recommended for new code):**
```python
from capital_backtesting.indicators import sma, atr, add_supertrend
df = df.with_columns(sma(pl.col("close"), 900).alias("sma_900"))
```

**NumPy-based PineScript (for TradingView matching):**
```python
from capital_backtesting.indicators.pinescript import TA
sma_values = TA.sma(close_array, 900)
```

### Strategy Optimization

Use Optuna for hyperparameter tuning with time-series cross-validation:

```bash
python scripts/optimize_strategy_optuna.py
```

Features:
- Bayesian optimization
- Time-series K-fold cross-validation
- Prevents overfitting with proper train/test splits
- Exports best parameters to JSON

### Data Management

```python
from capital_backtesting.data import DataLoader, CapitalComDownloader

# Download data
downloader = CapitalComDownloader(epic="GOLD", is_demo=True)
downloader.authenticate()
data = downloader.download_data(start_date, end_date)

# Load data
loader = DataLoader(data_dir="data")
df = loader.load_parquet("xauusd_1min_*.parquet")
```

## Configuration

Strategy configuration uses `BacktestConfig`:

```python
from capital_backtesting import BacktestConfig

config = BacktestConfig(
    initial_capital=1000.0,  # Starting capital
    leverage=20.0,           # Position leverage
    commission=0.25,         # Per-trade commission
    start_date="2025-01-01"  # Optional: filter trades from this date
)
```

## Performance Metrics

The framework calculates comprehensive metrics:

- Total P&L and returns
- Win rate and trade statistics
- Profit factor and risk/reward ratio
- Maximum drawdown and average drawdown
- Sharpe ratio
- Average trade duration

## Best Practices

1. **Start simple**: Use minimal parameters to avoid overfitting
2. **Use warmup period**: Ensure indicators have enough data
3. **Time-series CV**: Use proper train/test splits for optimization
4. **Validate against TradingView**: Match trades exactly before optimizing
5. **Test out-of-sample**: Always validate on unseen data

## Project Structure

```
capital_backtesting/         # Main package
├── core/                   # BacktestEngine, BacktestConfig, metrics
├── indicators/             # Technical indicators (Polars + NumPy)
├── strategies/             # BaseStrategy + reverse_engineered/
├── data/                   # DataLoader, CapitalComDownloader
└── utils/                  # Utilities

scripts/
└── run_backtest_simple.py  # Example usage

data/                       # Market data (~500MB parquet)
```

## Additional Resources

- `scripts/README.md` - Usage examples (optimization, validation, data download)
- `docs/REFACTORING_NOTES.md` - Migration guide from old structure

## Contributing

1. Add new strategies to `capital_backtesting/strategies/reverse_engineered/`
2. Add new indicators to `capital_backtesting/indicators/`
3. Follow the code style (use ruff for formatting)
4. Add tests for new functionality

## License

MIT
