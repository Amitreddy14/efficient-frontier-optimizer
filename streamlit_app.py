"""Web app: `uv run streamlit run streamlit_app.py`."""

from datetime import date, timedelta

import pandas as pd
import streamlit as st

from efficient_frontier.analysis import analyse
from efficient_frontier.chart import MAX_STOCKS, composition_chart, frontier_chart
from efficient_frontier.data import (
    DEFAULT_TICKERS,
    DataError,
    download,
    load_sample,
    sample_tickers,
)
from efficient_frontier.optimize import OptimizationError

SAMPLE_START, SAMPLE_END = date(2018, 1, 2), date(2022, 12, 28)


@st.cache_data(ttl="6h", max_entries=100, show_spinner="Fetching prices from Yahoo Finance...")
def yahoo_prices(tickers: tuple[str, ...], start: date, end: date) -> pd.DataFrame:
    return download(tickers, start, end)


st.set_page_config(page_title="Efficient Frontier Optimizer", page_icon="📈", layout="wide")
st.title("Efficient Frontier Optimizer")
st.write("Mix a few stocks thousands of ways, then solve for the best mix at every level of risk.")

with st.sidebar:
    source = st.radio("Prices", ["Sample (2018-2022)", "Yahoo Finance (live)"])
    live = source.startswith("Yahoo")
    if live:
        typed = st.text_input("Tickers, separated by commas", ", ".join(DEFAULT_TICKERS))
        tickers = [t for t in typed.split(",") if t.strip()]
        st.caption("Use stocks priced in one currency: exchange rates are not converted.")
        today = date.today()
        first, last, default_start = date(2000, 1, 1), today, today - timedelta(days=5 * 365)
    else:
        tickers = st.multiselect(
            "Stocks", sample_tickers(), default=DEFAULT_TICKERS, max_selections=MAX_STOCKS
        )
        first, last, default_start = SAMPLE_START, SAMPLE_END, SAMPLE_START
    start = st.date_input("From", default_start, min_value=first, max_value=last, key=f"from{live}")
    end = st.date_input("To", last, min_value=first, max_value=last, key=f"to{live}")
    risk_free = st.slider("Risk-free rate (%)", 0.0, 10.0, 2.0, 0.25) / 100
    count = st.slider("Random mixes", 1000, 10_000, 5000, 1000)

if len(tickers) > MAX_STOCKS:
    st.error(f"Pick at most {MAX_STOCKS} stocks.")
    st.stop()
try:
    prices = yahoo_prices(tuple(tickers), start, end) if live else load_sample(tickers, start, end)
    analysis = analyse(prices, risk_free, count)
except (DataError, OptimizationError) as exc:
    st.error(str(exc))
    st.stop()

best, equal = analysis.max_sharpe, analysis.equal_weight
a, b, c, d = st.columns(4)
a.metric("Max Sharpe ratio", f"{best.sharpe:.2f}", f"{best.sharpe - equal.sharpe:+.2f} vs equal")
b.metric("Expected return", f"{best.expected_return:.1%}")
c.metric("Risk", f"{best.volatility:.1%}")
d.metric(
    "Risk removed by diversification",
    f"{(best.undiversified_volatility - best.volatility) * 100:.1f} pts",
    help="How much lower the risk is than if the same stocks always moved together.",
)

st.plotly_chart(frontier_chart(analysis), theme=None)

with st.expander("How to read this chart", expanded=True):
    st.markdown(
        """
- **Each blue dot is one random mix.** Up is more return, right is more risk, and darker blue is
  a higher **Sharpe ratio**: return above the risk-free rate, divided by risk.
- **The black line is the efficient frontier.** No long-only mix of these stocks gives the same
  return for less risk.
- **Grey dots are single stocks.** Many mixes sit to the *left* of the stocks they are made from.
  That gap is **diversification**: imperfectly correlated stocks cancel some of each other's moves.
- **The dotted line measures that gap** for the max Sharpe mix.
        """
    )

left, right = st.columns([3, 2])
with left:
    st.subheader("The best mix at each level of risk")
    st.plotly_chart(composition_chart(analysis), theme=None)
with right:
    st.subheader("Three mixes compared")
    st.dataframe(
        analysis.scores()
        .style.format("{:.1%}", subset=["Return", "Risk"])
        .format("{:.2f}", subset=["Sharpe", "Diversification"])
    )
    st.dataframe(analysis.weights().style.format("{:.1%}"))

st.caption(
    f"{len(prices):,} trading days, {prices.index[0]:%d %b %Y} to {prices.index[-1]:%d %b %Y}. "
    "The optimiser sees past returns only, so this is the best mix in hindsight, not a forecast "
    "or investment advice."
)
