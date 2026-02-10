"""Configuration classes for backtesting."""

from dataclasses import dataclass


@dataclass(frozen=True)
class BacktestConfig:
    """Configuration for backtest execution."""

    initial_capital: float
    leverage: float
    commission: float  # Per contract commission
    start_date: str | None = None  # Optional start date filter (YYYY-MM-DD)

    def __post_init__(self) -> None:
        """Validate configuration."""
        if self.initial_capital <= 0:
            raise ValueError(f"initial_capital must be > 0, got {self.initial_capital}")
        if self.leverage <= 0:
            raise ValueError(f"leverage must be > 0, got {self.leverage}")
        if self.commission < 0:
            raise ValueError(f"commission must be >= 0, got {self.commission}")


@dataclass
class TradeResult:
    """Result of a single trade."""

    trade_num: int
    entry_time: object  # np.datetime64 or datetime
    entry_price: float
    position_size: float
    position_value: float
    equity_before: float
    exit_time: object | None = None
    exit_price: float | None = None
    pnl: float | None = None
    return_pct: float | None = None
    equity_after: float | None = None

    def is_completed(self) -> bool:
        """Check if trade is completed."""
        return self.pnl is not None

    def to_dict(self) -> dict:
        """Convert to dictionary."""
        return {
            "trade_num": self.trade_num,
            "entry_time": self.entry_time,
            "entry_price": self.entry_price,
            "position_size": self.position_size,
            "position_value": self.position_value,
            "equity_before": self.equity_before,
            "exit_time": self.exit_time,
            "exit_price": self.exit_price,
            "pnl": self.pnl,
            "return_pct": self.return_pct,
            "equity_after": self.equity_after,
        }


@dataclass
class BacktestResult:
    """Result of a complete backtest run."""

    equity_curve: list[float]
    trades: list[TradeResult]
    config: BacktestConfig

    @property
    def completed_trades(self) -> list[TradeResult]:
        """Get only completed trades."""
        return [t for t in self.trades if t.is_completed()]

    @property
    def open_trades(self) -> list[TradeResult]:
        """Get only open trades."""
        return [t for t in self.trades if not t.is_completed()]

    @property
    def final_equity(self) -> float:
        """Get final equity."""
        return self.equity_curve[-1] if self.equity_curve else self.config.initial_capital

    @property
    def total_return_pct(self) -> float:
        """Get total return percentage."""
        return (self.final_equity / self.config.initial_capital - 1) * 100
