"""Load daily adjusted closing prices, one column per ticker."""

from collections.abc import Sequence
from datetime import date, timedelta
from importlib.resources import files

import pandas as pd

DEFAULT_TICKERS = ("AAPL", "JPM", "JNJ", "XOM", "WMT")

MIN_OBSERVATIONS = 60


class DataError(ValueError):
    """The requested prices are missing or too short to use."""


def sample_tickers() -> list[str]:
    """Tickers available in the bundled sample."""
    return list(_read_sample().columns)


def load_sample(
    tickers: Sequence[str] = DEFAULT_TICKERS,
    start: date | None = None,
    end: date | None = None,
) -> pd.DataFrame:
    """Prices from the bundled 2018-2022 sample. Works offline and never changes."""
    prices = _read_sample()
    return _clean(prices.loc[_bound(start) : _bound(end)], tickers)


def download(
    tickers: Sequence[str] = DEFAULT_TICKERS,
    start: date | None = None,
    end: date | None = None,
) -> pd.DataFrame:
    """Prices from Yahoo Finance, adjusted for splits and dividends. `end` is inclusive."""
    import yfinance as yf

    names = _normalise(tickers)
    end = end or date.today()
    start = start or end - timedelta(days=5 * 365)
    try:
        raw = yf.download(
            names,
            start=start.isoformat(),
            end=(end + timedelta(days=1)).isoformat(),  # Yahoo treats `end` as exclusive
            auto_adjust=True,
            progress=False,
        )
    except Exception as exc:
        raise DataError(f"Yahoo Finance request failed: {exc}") from exc
    if raw is None or raw.empty:
        raise DataError(
            "Yahoo Finance returned no prices. Check the tickers and dates, or try again later: "
            "it limits how often one address can ask."
        )
    return _clean(raw["Close"], names)


def _bound(day: date | None) -> pd.Timestamp | None:
    return None if day is None else pd.Timestamp(day)


def _normalise(tickers: Sequence[str]) -> list[str]:
    names = list(dict.fromkeys(t.strip().upper() for t in tickers if t.strip()))
    if len(names) < 2:
        raise DataError("Pick at least two different tickers: one stock cannot be diversified.")
    return names


def _read_sample() -> pd.DataFrame:
    path = files("efficient_frontier") / "sample_data" / "sp500_2018_2022.csv"
    with path.open("r", encoding="utf-8") as handle:
        return pd.read_csv(handle, index_col="Date", parse_dates=True)


def _clean(prices: pd.DataFrame, tickers: Sequence[str]) -> pd.DataFrame:
    """Keep the requested tickers, on the days when all of them traded."""
    names = _normalise(tickers)
    missing = [t for t in names if t not in prices.columns or prices[t].isna().all()]
    if missing:
        raise DataError(f"No prices for: {', '.join(missing)}")
    # Covariance needs every return to span the same days, so partial rows are dropped.
    aligned = prices[names].dropna()
    if len(aligned) < MIN_OBSERVATIONS:
        raise DataError(
            f"Only {len(aligned)} days have prices for every ticker; "
            f"at least {MIN_OBSERVATIONS} are needed."
        )
    if (aligned <= 0).any(axis=None):
        raise DataError("Prices must be positive.")
    return aligned
