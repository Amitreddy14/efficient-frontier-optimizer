import numpy as np
import pytest

from efficient_frontier.data import load_sample
from efficient_frontier.stats import equal_weight, evaluate


def test_portfolio_maths_matches_the_portfolio_return_series(market):
    """w @ mean and w @ cov @ w must agree with mixing the daily returns directly."""
    weights = np.array([0.1, 0.2, 0.3, 0.15, 0.25])
    daily = load_sample().pct_change().dropna() @ weights
    portfolio = evaluate(weights, market)
    assert portfolio.expected_return == pytest.approx(daily.mean() * 252)
    assert portfolio.volatility == pytest.approx(daily.std() * np.sqrt(252))
    assert portfolio.sharpe == pytest.approx(
        (daily.mean() * 252 - 0.02) / (daily.std() * np.sqrt(252))
    )


def test_diversification_ratio_by_hand(two_stocks):
    portfolio = equal_weight(two_stocks)
    assert portfolio.undiversified_volatility == pytest.approx(0.3)
    assert portfolio.volatility == pytest.approx(np.sqrt(0.05))
    assert portfolio.diversification_ratio == pytest.approx(0.3 / np.sqrt(0.05))


def test_one_stock_has_no_diversification(market):
    assert evaluate(np.eye(5)[0], market).diversification_ratio == pytest.approx(1)
