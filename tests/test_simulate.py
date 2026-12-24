import numpy as np
import pytest

from efficient_frontier.simulate import random_portfolios
from efficient_frontier.stats import evaluate


def test_mixes_are_valid_and_scored_like_single_portfolios(market):
    cloud = random_portfolios(market, count=5000)
    assert cloud.weights.shape == (5000, 5)
    assert (cloud.weights >= 0).all()
    np.testing.assert_allclose(cloud.weights.sum(axis=1), 1)
    one = evaluate(cloud.weights[7], market)
    assert cloud.expected_return[7] == pytest.approx(one.expected_return)
    assert cloud.volatility[7] == pytest.approx(one.volatility)
    assert cloud.sharpe[7] == pytest.approx(one.sharpe)


def test_seed_makes_the_cloud_repeatable(market):
    first, again, other = (random_portfolios(market, 50, seed) for seed in (1, 1, 2))
    np.testing.assert_array_equal(first.weights, again.weights)
    assert not np.array_equal(first.weights, other.weights)
