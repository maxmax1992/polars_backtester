# Purpose of the repository

The purpose of this repository, is to backtest on larger dataset than the current PineScript on TradingView.
current strategies are under ./test/{strategy_name}/(.csv exported from TradingView of executed trades and a pinescript .for those trades). Goal is to match the trades iteratively, first make sure first trade we're matching exactly, then test on the rest of trades. Write similar code under /scripts/reverse_engineered_strats/{strategy_name_here}. Util and indicator code write under /scripts/indicators/.

# Keeps to keep in mind

Caveats when backtesting: when splitting to windows we should have a warmup period, e.g. when loading data for 2021/1/1, and testing from that period we'd need valid input fields e.g. for SMA900 we'll need past 900 datapoints prior to that start period.

Strategy generalization:
- The simpler the strategy the better
    - less parameters tend to produce less overfitting
- For unbiased estimation use Timeseries K-Fold CV, after optimizing hyperparams tell e

Strategy optimization workflow:
┌─────────────────────────────────────────────────────┐
│                        FULL DATASET                 │
├─────────────────────────────────────────┬───────────┤
│              TRAIN 70%                  │ TEST 30%  │
├─────────────────────────────────────────│           │
│  [Fold1 train][F1 val]                  │           │
│  [Fold2 train    ][F2 val]              │  Final    │
│  [Fold3 train        ][F3 val]          │  unbiased │
│  [Fold4 train            ][F4 val]      │  estimate │
│                                         │           │
│  ↑ Tune hyperparameters                 │ ↑ Report  │
│    (RSI period, ATR mult, etc.)         │   once    │
└─────────────────────────────────────────┴───────────┘