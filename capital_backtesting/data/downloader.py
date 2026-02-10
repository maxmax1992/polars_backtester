"""Data downloader for Capital.com API."""

import logging
import os
import time
from datetime import datetime

import requests
from dotenv import load_dotenv

logger = logging.getLogger(__name__)


class CapitalComDownloader:
    """Download historical OHLCV data from Capital.com API with rate limiting."""

    BASE_URL_DEMO = "https://demo-api-capital.backend-capital.com"
    BASE_URL_LIVE = "https://api-capital.backend-capital.com"

    def __init__(self, api_key: str | None = None, identifier: str | None = None,
                 password: str | None = None, epic: str = "GOLD", is_demo: bool = True):
        """
        Initialize Capital.com API downloader.

        Args:
            api_key: Capital.com API key (or from CAPITAL_API_KEY env var)
            identifier: Account identifier (or from CAPITAL_IDENTIFIER env var)
            password: Account password (or from CAPITAL_PASSWORD env var)
            epic: Instrument epic (default: GOLD)
            is_demo: Use demo API (default: True)
        """
        load_dotenv()

        self.api_key = api_key or os.getenv("CAPITAL_API_KEY")
        self.identifier = identifier or os.getenv("CAPITAL_IDENTIFIER")
        self.password = password or os.getenv("CAPITAL_PASSWORD")
        self.epic = epic
        self.is_demo = is_demo

        self.base_url = self.BASE_URL_DEMO if is_demo else self.BASE_URL_LIVE
        self.session_token = None
        self.cst = None

        # Rate limiting: 8 requests per second to be safe
        self.requests_per_second = 8
        self.request_delay = 1.0 / self.requests_per_second

    def authenticate(self) -> bool:
        """Authenticate with Capital.com API."""
        url = f"{self.base_url}/api/v1/session"
        headers = {"X-CAP-API-KEY": self.api_key, "Content-Type": "application/json"}
        payload = {"identifier": self.identifier, "password": self.password}

        try:
            response = requests.post(url, json=payload, headers=headers)
            response.raise_for_status()

            self.cst = response.headers.get("CST")
            self.session_token = response.headers.get("X-SECURITY-TOKEN")

            if self.cst and self.session_token:
                logger.info("Successfully authenticated with Capital.com API")
                return True
            logger.error("Authentication failed: Missing tokens in response")
            return False
        except requests.exceptions.RequestException as e:
            logger.error(f"Authentication error: {e}")
            return False

    def download_data(self, start_date: datetime, end_date: datetime,
                     resolution: str = "MINUTE") -> list[dict]:
        """
        Download OHLCV data for specified date range.

        Args:
            start_date: Start date
            end_date: End date
            resolution: Time resolution (MINUTE, HOUR, DAY, etc.)

        Returns:
            List of OHLCV data dictionaries
        """
        if not self.session_token or not self.cst:
            raise ValueError("Not authenticated. Call authenticate() first.")

        url = f"{self.base_url}/api/v1/prices/{self.epic}"
        headers = {
            "X-SECURITY-TOKEN": self.session_token,
            "CST": self.cst,
        }

        params = {
            "resolution": resolution,
            "from": start_date.isoformat(),
            "to": end_date.isoformat(),
        }

        time.sleep(self.request_delay)

        try:
            response = requests.get(url, headers=headers, params=params)
            response.raise_for_status()
            return response.json().get("prices", [])
        except requests.exceptions.RequestException as e:
            logger.error(f"Download error: {e}")
            return []
