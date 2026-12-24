import numpy as np
import pytest

from efficient_frontier.data import load_sample
from efficient_frontier.stats import Market, estimate_market


@pytest.fixture(scope="session")
def market() -> Market:
    """The five default stocks over the bundled sample period."""
    return estimate_market(load_sample(), risk_free=0.02)


@pytest.fixture
def two_stocks() -> Market:
    """Two uncorrelated stocks, simple enough to solve by hand."""
    return Market(
        tickers=("A", "B"),
        mean=np.array([0.10, 0.20]),
        cov=np.array([[0.04, 0.0], [0.0, 0.16]]),
        risk_free=0.02,
    )
