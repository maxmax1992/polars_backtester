# 3 ST Trailing Strategy

## Overview
Simple trend-following strategy using 3 Supertrend indicators for confirmation, SMA filter, and ATR-based trailing stop.

## Strategy Logic

### Entry Conditions
- All 3 Supertrend indicators are bullish (direction = -1)
- Price is above SMA 200
- ATR is valid (not NaN)

### Exit Conditions
- Price closes below the ATR trailing stop
- Trailing stop = Highest high since entry - (ATR × Multiplier)
- Stop only moves up, never down

## Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `sma_length` | 200 | SMA period for trend filter |
| `st1_period` | 10 | Supertrend 1 ATR period |
| `st1_factor` | 5.0 | Supertrend 1 factor |
| `st2_period` | 20 | Supertrend 2 ATR period |
| `st2_factor` | 10.0 | Supertrend 2 factor |
| `st3_period` | 30 | Supertrend 3 ATR period |
| `st3_factor` | 15.0 | Supertrend 3 factor |
| `trail_atr_period` | 24 | ATR period for trailing stop |
| `trail_atr_mult` | 12.0 | ATR multiplier for trailing stop |

## Backtest Configuration
- Initial Capital: $798.12
- Leverage: 20x
- Commission: $0.25 per contract per side

## Performance (Jan 19 - Feb 4, 2026)
- Total Return: ~970%
- Win Rate: 65%
- Profit Factor: 3.87
- Max Drawdown: ~50%
- Total Trades: 23

## Validation
Strategy has been validated against TradingView PineScript execution:
- Entry/Exit prices match within $0.25 average
- P&L matches within ~10% (due to minor execution differences)
- All 21 overlapping trades successfully matched

## Usage

### Basic Backtest
```python
from capital_backtesting import BacktestConfig, BacktestEngine
from capital_backtesting.data import DataLoader
from capital_backtesting.strategies import Strategy3STTrailing

# Load data
loader = DataLoader(data_dir="data")
df = loader.load_parquet(pattern="xauusd_1min_*.parquet")

# Configure
config = BacktestConfig(
    initial_capital=798.12,
    leverage=20.0,
    commission=0.25,
)

# Run
strategy = Strategy3STTrailing(config)
engine = BacktestEngine(strategy)
result = engine.run(df)
```

### Quick Run
```bash
python scripts/run_3st_trailing.py
```

### Testing vs TradingView
```bash
python scripts/test_3st_trailing.py
```

## Files
- Strategy: `capital_backtesting/strategies/reverse_engineered/strategy_3st_trailing.py`
- Run script: `scripts/run_3st_trailing.py`
- Test script: `scripts/test_3st_trailing.py`
- PineScript reference: See tests directory

## Notes
- Time offset of 1 minute is expected (bar open time vs close time display)
- Missing trades in validation are due to data availability, not logic errors
- Strategy is simpler than Strategy45s (no break-even mode, no parabolic tightening)
