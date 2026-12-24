"""Annualised return, risk and diversification of a set of stocks and their mixes."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import NDArray

TRADING_DAYS = 252

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class Market:
    """What the optimiser needs to know about the stocks, all annualised."""

    tickers: tuple[str, ...]
    mean: FloatArray
    """Expected return of each stock."""
    cov: FloatArray
    """Covariance matrix of the returns."""
    risk_free: float
    """Annual risk-free rate, used by the Sharpe ratio."""

    @property
    def size(self) -> int:
        return len(self.tickers)

    @property
    def volatility(self) -> FloatArray:
        """Risk of each stock held alone."""
        return np.asarray(np.sqrt(np.diag(self.cov)), dtype=np.float64)


@dataclass(frozen=True)
class Portfolio:
    """One mix of the stocks and how it scores."""

    weights: FloatArray
    expected_return: float
    volatility: float
    sharpe: float
    undiversified_volatility: float
    """Risk the same mix would have if its stocks always moved together."""

    @property
    def diversification_ratio(self) -> float:
        """How many times riskier the mix would be without diversification. 1 means no benefit."""
        return self.undiversified_volatility / self.volatility


def estimate_market(prices: pd.DataFrame, risk_free: float) -> Market:
    """Estimate annual return and covariance from daily prices.

    Simple returns are used, not log returns, because a portfolio's simple return is
    exactly the weighted sum of its stocks' simple returns.
    """
    returns = prices.pct_change().iloc[1:]
    return Market(
        tickers=tuple(str(c) for c in prices.columns),
        mean=returns.mean().to_numpy(dtype=np.float64) * TRADING_DAYS,
        cov=returns.cov().to_numpy(dtype=np.float64) * TRADING_DAYS,
        risk_free=risk_free,
    )


def evaluate(weights: FloatArray, market: Market) -> Portfolio:
    """Score one mix."""
    expected_return = float(weights @ market.mean)
    volatility = float(np.sqrt(weights @ market.cov @ weights))
    return Portfolio(
        weights=weights,
        expected_return=expected_return,
        volatility=volatility,
        sharpe=(expected_return - market.risk_free) / volatility,
        undiversified_volatility=float(weights @ market.volatility),
    )


def equal_weight(market: Market) -> Portfolio:
    """The same amount in every stock: the simplest benchmark."""
    return evaluate(np.full(market.size, 1 / market.size), market)
