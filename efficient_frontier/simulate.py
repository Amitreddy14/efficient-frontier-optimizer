"""Random long-only portfolios."""

from dataclasses import dataclass

import numpy as np

from efficient_frontier.stats import FloatArray, Market


@dataclass(frozen=True)
class Cloud:
    """Many random mixes, one row (or entry) per mix."""

    weights: FloatArray
    expected_return: FloatArray
    volatility: FloatArray
    sharpe: FloatArray


def random_portfolios(market: Market, count: int = 5000, seed: int = 42) -> Cloud:
    """Draw `count` mixes that are each positive and sum to 100%.

    A flat Dirichlet distribution makes every possible mix equally likely. The common
    shortcut of scaling uniform random numbers bunches the mixes around equal weight.
    """
    rng = np.random.default_rng(seed)
    weights = rng.dirichlet(np.ones(market.size), size=count)
    expected_return = weights @ market.mean
    volatility = np.sqrt(np.einsum("ij,jk,ik->i", weights, market.cov, weights))
    return Cloud(
        weights=weights,
        expected_return=expected_return,
        volatility=volatility,
        sharpe=(expected_return - market.risk_free) / volatility,
    )
