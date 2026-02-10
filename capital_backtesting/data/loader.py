"""Data loading utilities with caching support."""

import glob
import json
import logging
from pathlib import Path

import polars as pl

logger = logging.getLogger(__name__)


class DataLoader:
    """Load OHLCV data from parquet files with caching support."""

    def __init__(self, data_dir: str | Path = "data", cache_file: str | Path = ".download_cache.json"):
        """
        Initialize data loader.

        Args:
            data_dir: Directory containing parquet files
            cache_file: Path to cache metadata file
        """
        self.data_dir = Path(data_dir)
        self.cache_file = Path(cache_file)

    def load_parquet(self, pattern: str = "xauusd_1min_*.parquet") -> pl.DataFrame:
        """
        Load OHLCV data from parquet files matching pattern.

        Args:
            pattern: Glob pattern for parquet files

        Returns:
            Polars DataFrame with OHLCV data
        """
        parquet_files = sorted(self.data_dir.glob(pattern))

        if not parquet_files:
            raise FileNotFoundError(f"No parquet files found matching {pattern} in {self.data_dir}")

        logger.info(f"Loading {len(parquet_files)} parquet file(s)")

        if len(parquet_files) == 1:
            df = pl.read_parquet(parquet_files[0])
        else:
            df = pl.concat([pl.read_parquet(f) for f in parquet_files])

        # Ensure sorted by timestamp
        df = df.sort("timestamp")

        logger.info(f"Loaded {len(df):,} rows from {df['timestamp'].min()} to {df['timestamp'].max()}")

        return df

    def get_cache_metadata(self) -> dict:
        """Get cache metadata from cache file."""
        if not self.cache_file.exists():
            return {}

        try:
            with open(self.cache_file) as f:
                return json.load(f)
        except (json.JSONDecodeError, IOError) as e:
            logger.warning(f"Failed to load cache file: {e}")
            return {}

    def update_cache_metadata(self, metadata: dict) -> None:
        """Update cache metadata file."""
        try:
            with open(self.cache_file, "w") as f:
                json.dump(metadata, f, indent=2)
            logger.info(f"Updated cache metadata: {self.cache_file}")
        except IOError as e:
            logger.error(f"Failed to update cache file: {e}")

    def get_available_data_range(self) -> tuple[str, str] | None:
        """
        Get date range of available data from parquet files.

        Returns:
            Tuple of (start_date, end_date) as ISO strings or None
        """
        try:
            df = self.load_parquet()
            return (
                str(df["timestamp"].min()),
                str(df["timestamp"].max()),
            )
        except FileNotFoundError:
            return None
