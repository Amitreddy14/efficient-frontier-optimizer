from datetime import date

import numpy as np
import pandas as pd
import pytest
import yfinance

from efficient_frontier.data import (
    DEFAULT_TICKERS,
    DataError,
    download,
    load_sample,
    sample_tickers,
)


def fake_yahoo(monkeypatch, close: pd.DataFrame) -> dict:
    seen = {}

    def fake_download(tickers, **kwargs):
        seen.update(kwargs, tickers=tickers)
        return pd.concat({"Close": close}, axis=1)

    monkeypatch.setattr(yfinance, "download", fake_download)
    return seen


def test_sample_has_the_default_stocks_and_no_gaps():
    prices = load_sample()
    assert tuple(prices.columns) == DEFAULT_TICKERS
    assert len(prices) == 1257
    assert not prices.isna().any(axis=None)
    assert set(DEFAULT_TICKERS) <= set(sample_tickers())


def test_sample_respects_dates_and_tidies_tickers():
    prices = load_sample([" aapl", "KO", "AAPL"], date(2020, 1, 1), date(2020, 12, 31))
    assert list(prices.columns) == ["AAPL", "KO"]
    assert set(prices.index.year) == {2020}


@pytest.mark.parametrize(
    ("tickers", "message"),
    [(["AAPL"], "at least two"), (["AAPL", "NOPE"], "No prices for: NOPE")],
)
def test_bad_tickers_are_rejected(tickers, message):
    with pytest.raises(DataError, match=message):
        load_sample(tickers)


def test_short_history_is_rejected():
    with pytest.raises(DataError, match="days have prices"):
        load_sample(start=date(2022, 12, 1))


def test_download_keeps_only_shared_days_and_includes_the_end_date(monkeypatch):
    days = pd.bdate_range("2024-01-01", periods=100)
    close = pd.DataFrame({"B": np.linspace(10, 20, 100), "A": np.linspace(5, 9, 100)}, index=days)
    close.iloc[3, 0] = np.nan
    seen = fake_yahoo(monkeypatch, close)

    prices = download(["A", "B"], date(2024, 1, 1), date(2024, 5, 17))

    assert list(prices.columns) == ["A", "B"]
    assert len(prices) == 99
    assert seen["end"] == "2024-05-18"
    assert seen["auto_adjust"] is True


def test_download_explains_an_empty_answer(monkeypatch):
    monkeypatch.setattr(yfinance, "download", lambda *a, **k: pd.DataFrame())
    with pytest.raises(DataError, match="returned no prices"):
        download()


def test_download_wraps_network_errors(monkeypatch):
    def fail(*args, **kwargs):
        raise ConnectionError("offline")

    monkeypatch.setattr(yfinance, "download", fail)
    with pytest.raises(DataError, match="offline"):
        download()
