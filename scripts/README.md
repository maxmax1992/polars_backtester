# Scripts

Example script showing how to use the Capital Backtesting framework.

## Available Script

### `run_backtest_simple.py`
**The only script you need** - Clean example showing how to use the package.

```bash
python scripts/run_backtest_simple.py
```

Shows:
- Loading data with `DataLoader`
- Configuring backtest with `BacktestConfig`
- Running backtest with `BacktestEngine`
- Calculating and printing metrics
- Plotting equity curve and trade distribution

## Usage

Everything is now in the `capital_backtesting` package. Use it directly:

```python
from capital_backtesting import BacktestEngine, BacktestConfig
from capital_backtesting.strategies import Strategy45sV2
from capital_backtesting.data import DataLoader, CapitalComDownloader

# Load data
loader = DataLoader(data_dir="data")
df = loader.load_parquet()

# Or download data
downloader = CapitalComDownloader(epic="GOLD", is_demo=True)
downloader.authenticate()
# ... download logic

# Run backtest
config = BacktestConfig(initial_capital=1000.0, leverage=20.0, commission=0.25)
strategy = Strategy45sV2(config)
result = BacktestEngine(strategy).run(df)
```

## Creating Your Own Scripts

Just import from the package and write your logic. Examples:

**Hyperparameter Optimization:**
```python
import optuna
from capital_backtesting import BacktestEngine, BacktestConfig
from capital_backtesting.strategies import Strategy45sV2
from capital_backtesting.data import DataLoader

def objective(trial):
    # Your optimization logic
    ...
```

**Data Download:**
```python
from capital_backtesting.data import CapitalComDownloader

downloader = CapitalComDownloader(epic="GOLD", is_demo=True)
downloader.authenticate()
data = downloader.download_data(start_date, end_date)
```

**Strategy Validation:**
```python
from capital_backtesting import BacktestEngine
from capital_backtesting.data import DataLoader
# Your validation logic comparing with TradingView exports
```

All functionality is in the package - scripts are just usage examples!
