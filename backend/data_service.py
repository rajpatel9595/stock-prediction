import logging
import sys
import os

import pandas as pd
import yfinance as yf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ML.features import compute_features

logger = logging.getLogger(__name__)


def fetch_and_process(symbol: str, period: str = "2y") -> pd.DataFrame:
    """
    Download OHLCV data from Yahoo Finance and compute all features.
    Returns processed DataFrame entirely in memory — no CSV files written.
    """
    symbol = symbol.upper()
    logger.info(f"Fetching {symbol} (period={period}) from Yahoo Finance...")

    ticker = yf.Ticker(symbol)
    raw = ticker.history(period=period)

    if raw.empty:
        raise ValueError(f"No data returned for '{symbol}'. Check the ticker symbol.")

    raw = raw.drop(columns=["Dividends", "Stock Splits"], errors="ignore")
    raw.index.name = "Date"
    raw.index = pd.to_datetime(raw.index).tz_localize(None)

    processed = compute_features(raw)
    logger.info(f"Processed {len(processed)} rows, {len(processed.columns)} features for {symbol}")
    return processed


def get_live_price(symbol: str) -> dict:
    """
    Return the current market price using yfinance fast_info (single lightweight call).
    Raises ValueError if the symbol is invalid or price unavailable.
    """
    symbol = symbol.upper()
    try:
        ticker = yf.Ticker(symbol)
        fast = ticker.fast_info
        price = getattr(fast, "last_price", None) or getattr(fast, "lastPrice", None)
        if price is None:
            hist = ticker.history(period="1d")
            if hist.empty:
                raise ValueError(f"Cannot fetch live price for '{symbol}'")
            price = float(hist["Close"].iloc[-1])

        currency = getattr(fast, "currency", "USD") or "USD"
        return {
            "symbol": symbol,
            "price": round(float(price), 4),
            "currency": str(currency),
            "timestamp": pd.Timestamp.now().isoformat(),
        }
    except Exception as e:
        raise ValueError(f"Failed to fetch live price for '{symbol}': {e}") from e
