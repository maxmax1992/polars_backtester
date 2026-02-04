import os
import time
import requests
import pandas as pd
from datetime import datetime, timedelta
from dotenv import load_dotenv
from typing import Optional, List, Dict
import logging

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class CapitalComDataDownloader:
    """Download historical OHLCV data from Capital.com API with rate limiting."""

    BASE_URL_DEMO = "https://demo-api-capital.backend-capital.com"
    BASE_URL_LIVE = "https://api-capital.backend-capital.com"

    def __init__(self):
        load_dotenv()

        self.api_key = os.getenv('CAPITAL_API_KEY')
        self.identifier = os.getenv('CAPITAL_IDENTIFIER')
        self.password = os.getenv('CAPITAL_PASSWORD')
        self.epic = os.getenv('CAPITAL_EPIC', 'GOLD')
        self.is_demo = os.getenv('CAPITAL_DEMO', 'true').lower() == 'true'

        self.base_url = self.BASE_URL_DEMO if self.is_demo else self.BASE_URL_LIVE
        self.session_token = None
        self.cst = None

        # Rate limiting: 10 requests per second max, we'll use 8 to be safe
        self.requests_per_second = 8
        self.request_delay = 1.0 / self.requests_per_second

    def authenticate(self) -> bool:
        """Authenticate with Capital.com API."""
        url = f"{self.base_url}/api/v1/session"

        headers = {
            'X-CAP-API-KEY': self.api_key,
            'Content-Type': 'application/json'
        }

        payload = {
            'identifier': self.identifier,
            'password': self.password
        }

        try:
            response = requests.post(url, json=payload, headers=headers)
            response.raise_for_status()

            # Extract tokens from headers
            self.cst = response.headers.get('CST')
            self.session_token = response.headers.get('X-SECURITY-TOKEN')

            if self.cst and self.session_token:
                logger.info("Successfully authenticated with Capital.com API")
                return True
            else:
                logger.error("Authentication failed: Missing tokens in response")
                return False

        except requests.exceptions.RequestException as e:
            logger.error(f"Authentication error: {e}")
            return False

    def get_prices(self, resolution: str = "MINUTE", from_date: str = None,
                   to_date: str = None, max_points: int = 1000) -> Optional[Dict]:
        """
        Get historical prices for the epic.

        Args:
            resolution: Time resolution (MINUTE, MINUTE_5, MINUTE_15, MINUTE_30, HOUR, HOUR_4, DAY, WEEK)
            from_date: Start date in format YYYY-MM-DDTHH:MM:SS
            to_date: End date in format YYYY-MM-DDTHH:MM:SS
            max_points: Maximum number of data points to retrieve

        Returns:
            Dictionary with price data or None if error
        """
        url = f"{self.base_url}/api/v1/prices/{self.epic}"

        headers = {
            'X-CAP-API-KEY': self.api_key,
            'CST': self.cst,
            'X-SECURITY-TOKEN': self.session_token
        }

        params = {
            'resolution': resolution
        }

        if from_date:
            params['from'] = from_date
        if to_date:
            params['to'] = to_date
        if max_points:
            params['max'] = max_points

        try:
            response = requests.get(url, headers=headers, params=params)
            response.raise_for_status()
            return response.json()
        except requests.exceptions.RequestException as e:
            logger.error(f"Error fetching prices: {e}")
            if hasattr(e, 'response') and e.response is not None:
                logger.error(f"Response content: {e.response.text}")
            return None

    def download_date_range(self, start_date: datetime, end_date: datetime,
                           resolution: str = "MINUTE", chunk_hours: int = 24) -> pd.DataFrame:
        """
        Download historical data for a date range in chunks.

        Args:
            start_date: Start datetime
            end_date: End datetime
            resolution: Time resolution
            chunk_hours: Hours per chunk (to avoid hitting max points limit)

        Returns:
            DataFrame with all historical data
        """
        all_data = []
        current_date = start_date

        total_chunks = int((end_date - start_date).total_seconds() / (chunk_hours * 3600)) + 1
        chunk_num = 0

        logger.info(f"Downloading data from {start_date} to {end_date}")
        logger.info(f"Estimated chunks: {total_chunks}")

        while current_date < end_date:
            chunk_num += 1
            chunk_end = min(current_date + timedelta(hours=chunk_hours), end_date)

            from_str = current_date.strftime('%Y-%m-%dT%H:%M:%S')
            to_str = chunk_end.strftime('%Y-%m-%dT%H:%M:%S')

            logger.info(f"Chunk {chunk_num}/{total_chunks}: {from_str} to {to_str}")

            # Fetch data
            data = self.get_prices(
                resolution=resolution,
                from_date=from_str,
                to_date=to_str,
                max_points=1000  # Capital.com API max appears to be ~1000
            )

            if data and 'prices' in data:
                prices = data['prices']
                logger.info(f"  Retrieved {len(prices)} data points")
                all_data.extend(prices)
            else:
                logger.warning(f"  No data retrieved for chunk {chunk_num}")

            # Rate limiting delay
            time.sleep(self.request_delay)

            current_date = chunk_end

        # Convert to DataFrame
        if all_data:
            df = pd.DataFrame(all_data)
            logger.info(f"Total data points downloaded: {len(df)}")
            return df
        else:
            logger.warning("No data downloaded")
            return pd.DataFrame()

    def process_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """Process and clean the downloaded data."""
        if df.empty:
            return df

        # Convert snapshotTime to datetime
        df['timestamp'] = pd.to_datetime(df['snapshotTime'], format='%Y-%m-%dT%H:%M:%S')

        # Extract OHLCV data
        processed_df = pd.DataFrame({
            'timestamp': df['timestamp'],
            'open': df['openPrice'].apply(lambda x: x['bid'] if isinstance(x, dict) else None),
            'high': df['highPrice'].apply(lambda x: x['bid'] if isinstance(x, dict) else None),
            'low': df['lowPrice'].apply(lambda x: x['bid'] if isinstance(x, dict) else None),
            'close': df['closePrice'].apply(lambda x: x['bid'] if isinstance(x, dict) else None),
            'volume': df.get('lastTradedVolume', None)
        })

        # Remove duplicates and sort
        processed_df = processed_df.drop_duplicates(subset=['timestamp'])
        processed_df = processed_df.sort_values('timestamp').reset_index(drop=True)

        # Remove any rows with NaN values
        processed_df = processed_df.dropna()

        logger.info(f"Processed {len(processed_df)} clean data points")
        return processed_df

    def save_to_csv(self, df: pd.DataFrame, filename: str = None):
        """Save DataFrame to CSV file."""
        if filename is None:
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            filename = f"xauusd_1min_{timestamp}.csv"

        df.to_csv(filename, index=False)
        logger.info(f"Data saved to CSV: {filename}")
        return filename

    def save_to_parquet(self, df: pd.DataFrame, filename: str = None):
        """Save DataFrame to Parquet file."""
        if filename is None:
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            filename = f"xauusd_1min_{timestamp}.parquet"

        df.to_parquet(filename, index=False, engine='pyarrow', compression='snappy')
        logger.info(f"Data saved to Parquet: {filename}")
        return filename

    def download_and_save(self, start_date: datetime, end_date: datetime,
                         resolution: str = "MINUTE", chunk_hours: int = 12):
        """
        Complete workflow: authenticate, download, process, and save data.

        Args:
            start_date: Start datetime
            end_date: End datetime
            resolution: Time resolution (default MINUTE for 1-minute bars)
            chunk_hours: Hours per chunk for downloading
        """
        # Authenticate
        if not self.authenticate():
            logger.error("Failed to authenticate. Exiting.")
            return

        # Download data
        logger.info("Starting data download...")
        raw_df = self.download_date_range(start_date, end_date, resolution, chunk_hours)

        if raw_df.empty:
            logger.error("No data downloaded. Exiting.")
            return

        # Process data
        logger.info("Processing data...")
        processed_df = self.process_dataframe(raw_df)

        if processed_df.empty:
            logger.error("No data after processing. Exiting.")
            return

        # Save to CSV
        logger.info("Saving to CSV...")
        csv_filename = self.save_to_csv(processed_df)

        # Save to Parquet
        logger.info("Converting to Parquet...")
        parquet_filename = self.save_to_parquet(processed_df)

        # Print summary
        logger.info("\n" + "="*50)
        logger.info("DOWNLOAD COMPLETE")
        logger.info("="*50)
        logger.info(f"Date range: {start_date} to {end_date}")
        logger.info(f"Total data points: {len(processed_df)}")
        logger.info(f"CSV file: {csv_filename}")
        logger.info(f"Parquet file: {parquet_filename}")
        logger.info(f"Date range in data: {processed_df['timestamp'].min()} to {processed_df['timestamp'].max()}")
        logger.info("="*50)


def main():
    """Main function with example usage."""
    downloader = CapitalComDataDownloader()

    # Download from start of 2025 until now
    start_date = datetime(2025, 1, 1)
    end_date = datetime.now()

    # For testing with a small range, use:
    # end_date = datetime.now()
    # start_date = end_date - timedelta(days=7)

    # For a full year, use:
    # start_date = datetime(2024, 1, 1)
    # end_date = datetime(2024, 12, 31, 23, 59, 59)

    downloader.download_and_save(
        start_date=start_date,
        end_date=end_date,
        resolution="MINUTE",
        chunk_hours=12  # Download 12 hours at a time (max ~720 points per chunk)
    )


if __name__ == "__main__":
    main()
