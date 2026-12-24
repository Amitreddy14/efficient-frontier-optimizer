"""Run the whole study in one call, shared by the command line and the web app."""

from dataclasses import dataclass

import pandas as pd

from efficient_frontier.optimize import efficient_frontier, max_sharpe, min_variance
from efficient_frontier.simulate import Cloud, random_portfolios
from efficient_frontier.stats import Market, Portfolio, equal_weight, estimate_market


@dataclass(frozen=True)
class Analysis:
    market: Market
    cloud: Cloud
    frontier: list[Portfolio]
    max_sharpe: Portfolio
    min_variance: Portfolio
    equal_weight: Portfolio

    def named(self) -> dict[str, Portfolio]:
        """The three portfolios worth comparing."""
        return {
            "Max Sharpe": self.max_sharpe,
            "Min variance": self.min_variance,
            "Equal weight": self.equal_weight,
        }

    def scores(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                name: {
                    "Return": p.expected_return,
                    "Risk": p.volatility,
                    "Sharpe": p.sharpe,
                    "Diversification": p.diversification_ratio,
                }
                for name, p in self.named().items()
            }
        ).T

    def weights(self) -> pd.DataFrame:
        return pd.DataFrame(
            {name: p.weights for name, p in self.named().items()}, index=self.market.tickers
        )


def analyse(
    prices: pd.DataFrame, risk_free: float = 0.02, count: int = 5000, seed: int = 42
) -> Analysis:
    market = estimate_market(prices, risk_free)
    return Analysis(
        market=market,
        cloud=random_portfolios(market, count, seed),
        frontier=efficient_frontier(market),
        max_sharpe=max_sharpe(market),
        min_variance=min_variance(market),
        equal_weight=equal_weight(market),
    )
