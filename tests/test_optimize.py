import numpy as np
import pytest

from efficient_frontier.optimize import (
    OptimizationError,
    efficient_frontier,
    max_sharpe,
    min_variance,
)
from efficient_frontier.simulate import random_portfolios
from efficient_frontier.stats import Market, equal_weight


def test_two_stock_answers_match_the_textbook_formulas(two_stocks):
    # Uncorrelated: minimum variance weights go as 1/variance, max Sharpe as excess/variance.
    np.testing.assert_allclose(min_variance(two_stocks).weights, [0.8, 0.2], atol=1e-5)
    raw = np.array([0.08 / 0.04, 0.18 / 0.16])
    np.testing.assert_allclose(max_sharpe(two_stocks).weights, raw / raw.sum(), atol=1e-5)


def test_max_sharpe_satisfies_the_optimality_conditions(market):
    """At the optimum, held stocks share one marginal Sharpe and the rest offer less."""
    best = max_sharpe(market)
    excess = market.mean - market.risk_free
    slope = excess - best.sharpe * (market.cov @ best.weights) / best.volatility
    held = best.weights > 0
    np.testing.assert_allclose(slope[held], 0, atol=1e-5)
    assert (slope[~held] <= 1e-5).all()


def test_nothing_random_beats_the_solver(market):
    cloud = random_portfolios(market, 20_000, seed=7)
    assert max_sharpe(market).sharpe >= cloud.sharpe.max()
    assert min_variance(market).volatility <= cloud.volatility.min()

    frontier = efficient_frontier(market)
    returns = [p.expected_return for p in frontier]
    risk = [p.volatility for p in frontier]
    upper = cloud.expected_return >= returns[0]
    # The frontier is convex, so straight lines between its points sit slightly inside it.
    edge = np.interp(cloud.expected_return[upper], returns, risk)
    assert (cloud.volatility[upper] >= edge - 1e-4).all()


def test_frontier_is_valid_and_risk_rises_with_return(market):
    frontier = efficient_frontier(market, points=30)
    assert len(frontier) == 30
    assert (np.diff([p.expected_return for p in frontier]) > 0).all()
    assert (np.diff([p.volatility for p in frontier]) > 0).all()
    for portfolio in frontier:
        assert (portfolio.weights >= 0).all()
        assert portfolio.weights.sum() == pytest.approx(1)


def test_max_sharpe_sits_on_the_frontier_and_beats_equal_weight(market):
    best = max_sharpe(market)
    frontier = efficient_frontier(market, points=200)
    risk = np.interp(
        best.expected_return,
        [p.expected_return for p in frontier],
        [p.volatility for p in frontier],
    )
    assert best.volatility == pytest.approx(risk, abs=1e-4)
    assert best.sharpe > equal_weight(market).sharpe


def test_max_sharpe_is_global_on_random_markets():
    rng = np.random.default_rng(0)
    for _ in range(50):
        factor = rng.normal(size=(5, 5)) * 0.15
        market = Market(tuple("ABCDE"), rng.normal(0.08, 0.1, 5), factor @ factor.T, 0.02)
        if market.mean.max() <= market.risk_free:
            continue
        cloud = random_portfolios(market, 5000)
        assert max_sharpe(market).sharpe >= cloud.sharpe.max() - 1e-9


def test_no_answer_when_every_stock_trails_the_risk_free_rate(two_stocks):
    losing = Market(two_stocks.tickers, two_stocks.mean, two_stocks.cov, risk_free=0.5)
    with pytest.raises(OptimizationError, match="risk-free"):
        max_sharpe(losing)
