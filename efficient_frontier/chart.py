"""Interactive Plotly charts."""

import numpy as np
import plotly.graph_objects as go

from efficient_frontier.analysis import Analysis
from efficient_frontier.stats import FloatArray

INK = "#191919"
MUTED = "#666666"
GRID = "#ececec"
ORANGE = "#f47230"
AQUA = "#00b894"
SHARPE_SCALE = ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]
# Fixed order, chosen so neighbouring colours stay distinct for colour-blind readers.
STOCK_COLORS = [
    "#257de0",
    "#f47230",
    "#00b894",
    "#f2a600",
    "#ee7fac",
    "#008a17",
    "#6a4ce2",
    "#ec4647",
]
MAX_STOCKS = len(STOCK_COLORS)

_SCORE_HOVER = "Return %{y:.1%}<br>Risk %{x:.1%}"


def frontier_chart(analysis: Analysis) -> go.Figure:
    """Return, risk, Sharpe and the diversification benefit in one chart."""
    market, cloud, best = analysis.market, analysis.cloud, analysis.max_sharpe
    fig = go.Figure()
    fig.add_scatter(
        name=f"{len(cloud.sharpe):,} random mixes",
        x=cloud.volatility,
        y=cloud.expected_return,
        mode="markers",
        marker={
            "size": 5,
            "color": cloud.sharpe,
            "colorscale": SHARPE_SCALE,
            "colorbar": {
                "title": {"text": "Sharpe ratio"},
                "thickness": 12,
                "len": 0.6,
                "outlinewidth": 0,
            },
        },
        customdata=cloud.sharpe,
        text=[_weights_text(market.tickers, w) for w in cloud.weights],
        hovertemplate=(
            f"<b>Random mix</b><br>{_SCORE_HOVER}<br>Sharpe %{{customdata:.2f}}"
            "<br>%{text}<extra></extra>"
        ),
    )
    fig.add_scatter(
        name="Efficient frontier",
        x=[p.volatility for p in analysis.frontier],
        y=[p.expected_return for p in analysis.frontier],
        mode="lines",
        line={"color": INK, "width": 2.5},
        customdata=[p.sharpe for p in analysis.frontier],
        text=[_weights_text(market.tickers, p.weights) for p in analysis.frontier],
        hovertemplate=(
            f"<b>Efficient frontier</b><br>{_SCORE_HOVER}<br>Sharpe %{{customdata:.2f}}"
            "<br>%{text}<extra></extra>"
        ),
    )
    fig.add_scatter(
        name="Diversification benefit",
        x=[best.volatility, best.undiversified_volatility],
        y=[best.expected_return] * 2,
        mode="lines+markers",
        line={"color": ORANGE, "width": 2, "dash": "dot"},
        marker={"symbol": "line-ns-open", "size": 12, "color": ORANGE},
        hovertemplate=(
            "<b>Max Sharpe mix</b><br>"
            f"Risk if its stocks moved in lockstep: {best.undiversified_volatility:.1%}<br>"
            f"Actual risk: {best.volatility:.1%}<extra></extra>"
        ),
    )
    fig.add_scatter(
        name="Single stocks",
        x=market.volatility,
        y=market.mean,
        mode="markers+text",
        text=list(market.tickers),
        textposition="middle right",
        textfont={"color": INK, "size": 12},
        cliponaxis=False,
        marker={"size": 10, "color": MUTED, "line": {"color": "white", "width": 2}},
        hovertemplate=f"<b>100%% %{{text}}</b><br>{_SCORE_HOVER}<extra></extra>",
    )
    for name, portfolio, symbol, size, color in (
        ("Min variance", analysis.min_variance, "diamond", 14, AQUA),
        ("Max Sharpe", best, "star", 20, ORANGE),
    ):
        fig.add_scatter(
            name=name,
            x=[portfolio.volatility],
            y=[portfolio.expected_return],
            mode="markers",
            marker={
                "symbol": symbol,
                "size": size,
                "color": color,
                "line": {"color": "white", "width": 2},
            },
            text=[_weights_text(market.tickers, portfolio.weights)],
            hovertemplate=(
                f"<b>{name}</b><br>{_SCORE_HOVER}<br>Sharpe {portfolio.sharpe:.2f}"
                "<br>%{text}<extra></extra>"
            ),
        )
        fig.add_annotation(
            x=portfolio.volatility,
            y=portfolio.expected_return,
            text=f"<b>{name}</b> {portfolio.sharpe:.2f}",
            showarrow=False,
            xanchor="right",
            xshift=-14,
            yshift=10,
            font={"color": INK, "size": 13},
        )
    _style(fig, "Risk (annual volatility)", "Expected return (annual)")
    fig.update_layout(height=620)
    return fig


def composition_chart(analysis: Analysis) -> go.Figure:
    """How the best mix changes as you accept more risk."""
    risk = [p.volatility for p in analysis.frontier]
    weights = np.array([p.weights for p in analysis.frontier])
    fig = go.Figure()
    for column, ticker in enumerate(analysis.market.tickers):
        fig.add_scatter(
            name=ticker,
            x=risk,
            y=weights[:, column],
            mode="lines",
            stackgroup="mix",
            line={"width": 1.5, "color": "white"},
            fillcolor=STOCK_COLORS[column],
            hovertemplate="%{y:.0%}",
        )
    fig.add_vline(x=analysis.max_sharpe.volatility, line={"color": INK, "width": 1.5})
    fig.add_annotation(
        x=analysis.max_sharpe.volatility,
        y=1,
        yref="paper",
        yanchor="bottom",
        text="Max Sharpe",
        showarrow=False,
        font={"color": INK},
    )
    _style(fig, "Risk (annual volatility)", "Share of portfolio")
    fig.update_layout(height=380, hovermode="x unified", yaxis_range=[0, 1])
    return fig


def _weights_text(tickers: tuple[str, ...], weights: FloatArray) -> str:
    return ", ".join(f"{t} {w:.0%}" for t, w in zip(tickers, weights, strict=True) if w >= 0.005)


def _style(fig: go.Figure, x_title: str, y_title: str) -> None:
    axis = {"tickformat": ".0%", "gridcolor": GRID, "zeroline": False, "color": MUTED}
    fig.update_layout(
        template="plotly_white",
        font={"family": "Inter, system-ui, sans-serif", "color": INK},
        xaxis={"title": x_title, **axis},
        yaxis={"title": y_title, **axis},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.06, "x": 0},
        margin={"l": 10, "r": 10, "t": 80, "b": 10},
    )
