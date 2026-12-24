import pytest

from efficient_frontier.analysis import analyse
from efficient_frontier.chart import composition_chart, frontier_chart
from efficient_frontier.data import load_sample


@pytest.fixture(scope="module")
def analysis():
    return analyse(load_sample())


def test_frontier_chart_shows_every_layer(analysis):
    traces = {t.name: t for t in frontier_chart(analysis).data}
    assert list(traces) == [
        "5,000 random mixes",
        "Efficient frontier",
        "Risk removed by diversification",
        "Single stocks",
        "Min variance",
        "Max Sharpe",
    ]
    cloud = traces["5,000 random mixes"]
    assert len(cloud.x) == 5000
    assert list(cloud.marker.color) == list(analysis.cloud.sharpe)
    assert traces["Max Sharpe"].x[0] == analysis.max_sharpe.volatility
    assert traces["Max Sharpe"].y[0] == analysis.max_sharpe.expected_return


def test_composition_adds_up_to_the_whole_portfolio(analysis):
    fig = composition_chart(analysis)
    assert [t.name for t in fig.data] == list(analysis.market.tickers)
    for shares in zip(*(t.y for t in fig.data), strict=True):
        assert sum(shares) == pytest.approx(1)
