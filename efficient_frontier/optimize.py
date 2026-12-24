"""Solve for the best portfolios with SciPy.

Every portfolio here is long-only (no weight below 0) and fully invested (weights sum to 1).
"""

from collections.abc import Callable
from typing import Any

import numpy as np
from scipy.optimize import minimize

from efficient_frontier.stats import FloatArray, Market, Portfolio, evaluate


class OptimizationError(RuntimeError):
    """No valid optimum exists, or the solver did not reach it."""


def min_variance(market: Market) -> Portfolio:
    """The least risky mix: the left tip of the frontier."""
    return evaluate(_solve_min_variance(market, target_return=None), market)


def max_sharpe(market: Market) -> Portfolio:
    """The mix with the most return above the risk-free rate per unit of risk."""
    excess = market.mean - market.risk_free
    if excess.max() <= 0:
        raise OptimizationError(
            f"No stock beat the {market.risk_free:.1%} risk-free rate in this period, "
            "so no mix has a positive Sharpe ratio. Try other stocks, dates or a lower rate."
        )

    def negative_sharpe(w: FloatArray) -> float:
        return float(-(w @ excess) / np.sqrt(w @ market.cov @ w))

    def gradient(w: FloatArray) -> FloatArray:
        volatility = np.sqrt(w @ market.cov @ w)
        return np.asarray(
            -excess / volatility + (w @ excess) * (market.cov @ w) / volatility**3,
            dtype=np.float64,
        )

    # Starting at the best single stock guarantees a positive Sharpe ratio. In that region
    # the ratio is quasi-concave, so a local optimum is the global one.
    start = np.zeros(market.size)
    start[np.argmax(excess / market.volatility)] = 1.0
    return evaluate(_minimize(negative_sharpe, gradient, start, []), market)


def efficient_frontier(market: Market, points: int = 60) -> list[Portfolio]:
    """The least risky mix for each return, from the minimum variance mix up to the best stock."""
    lowest = min_variance(market)
    best_stock = np.zeros(market.size)
    best_stock[np.argmax(market.mean)] = 1.0
    top = evaluate(best_stock, market)
    targets = np.linspace(lowest.expected_return, top.expected_return, points)
    inner = [evaluate(_solve_min_variance(market, float(t)), market) for t in targets[1:-1]]
    return [lowest, *inner, top]


def _solve_min_variance(market: Market, target_return: float | None) -> FloatArray:
    constraints = []
    if target_return is not None:
        constraints.append(
            {
                "type": "eq",
                "fun": lambda w: w @ market.mean - target_return,
                "jac": lambda w: market.mean,
            }
        )
    return _minimize(
        lambda w: float(w @ market.cov @ w),
        lambda w: np.asarray(2 * market.cov @ w, dtype=np.float64),
        np.full(market.size, 1 / market.size),
        constraints,
    )


def _minimize(
    objective: Callable[[FloatArray], float],
    gradient: Callable[[FloatArray], FloatArray],
    start: FloatArray,
    constraints: list[dict[str, Any]],
) -> FloatArray:
    fully_invested = {
        "type": "eq",
        "fun": lambda w: w.sum() - 1,
        "jac": lambda w: np.ones_like(w),
    }
    result = minimize(
        objective,
        start,
        jac=gradient,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * len(start),
        constraints=[fully_invested, *constraints],
        options={"ftol": 1e-12, "maxiter": 500},
    )
    if not result.success:
        raise OptimizationError(f"The solver stopped early: {result.message}")
    # Remove the solver's tiny negative or not-quite-zero leftovers.
    weights = np.where(result.x < 1e-6, 0.0, result.x)
    return np.asarray(weights / weights.sum(), dtype=np.float64)
