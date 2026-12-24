# Efficient Frontier Optimizer

[![CI](https://github.com/Amitreddy14/efficient-frontier-optimizer/actions/workflows/ci.yml/badge.svg)](https://github.com/Amitreddy14/efficient-frontier-optimizer/actions/workflows/ci.yml)

Mix five stocks 5,000 random ways, plot every mix by risk and return, colour it by Sharpe
ratio, then solve for the efficient frontier and the max Sharpe mix with SciPy.

**[Open the live app](https://efficient-frontier-optimizer-ezu7selzpqxqnyhi2aaccv.streamlit.app/)**

![Efficient frontier of AAPL, JPM, JNJ, XOM and WMT, 2018-2022](docs/frontier.png)

## Result

Daily prices, January 2018 to December 2022, with a 2% risk-free rate:

| Mix | Return | Risk | Sharpe | Weights |
|---|---|---|---|---|
| **Max Sharpe** | 23.6% | 26.8% | **0.80** | AAPL 68%, WMT 17%, XOM 14% |
| Equal weight | 15.5% | 20.9% | 0.65 | 20% each |
| Min variance | 11.5% | 18.2% | 0.52 | JNJ 50%, WMT 35%, XOM 11%, JPM 3%, AAPL 2% |

This is the best mix *in hindsight*. Past average returns are a poor guide to future ones, so
read it as an explanation of portfolio theory, not as investment advice.

## Run it

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then:

```sh
uv sync
uv run streamlit run streamlit_app.py          # web app
uv run efficient-frontier                      # tables, plus efficient_frontier.html
uv run efficient-frontier --source yahoo --tickers MSFT NVDA KO PG CVX --start 2021-01-01
```

The default prices are bundled, so the first two commands work offline.

## The maths

For weights $w$, annual mean returns $\mu$, covariance matrix $\Sigma$ and risk-free rate $r_f$:

| Idea | Formula |
|---|---|
| Return | $w^\top \mu$ |
| Risk | $\sqrt{w^\top \Sigma w}$ |
| Sharpe ratio | $(w^\top \mu - r_f) / \sqrt{w^\top \Sigma w}$ |
| Diversification | $w^\top \sigma / \sqrt{w^\top \Sigma w}$, where 1 means no benefit |

- **Random mixes** come from a flat Dirichlet distribution, so every possible mix is equally likely.
- **The frontier** minimises $w^\top \Sigma w$ at 60 target returns.
- **The max Sharpe mix** maximises the Sharpe ratio directly.

Both solvers use SciPy's SLSQP with exact gradients. Weights cannot be negative and must sum to 1.

## Layout

| File | Job |
|---|---|
| `efficient_frontier/data.py` | Bundled and Yahoo Finance prices, cleaned and aligned |
| `efficient_frontier/stats.py` | Return, risk, Sharpe and diversification |
| `efficient_frontier/simulate.py` | Random portfolios |
| `efficient_frontier/optimize.py` | Min variance, frontier and max Sharpe solvers |
| `efficient_frontier/analysis.py` | Runs the whole study |
| `efficient_frontier/chart.py` | Plotly charts |
| `efficient_frontier/cli.py`, `streamlit_app.py` | Command line and web app |

## Checks

GitHub Actions runs these on every pull request and every push to `main`:

```sh
uv run ruff check .
uv run ruff format --check .
uv run mypy
uv run pytest
```

The tests compare the solver with hand-solved two-stock answers, check the optimality
conditions, and confirm that none of 20,000 random mixes beats it.

## Deploy for free

1. Sign in to [Streamlit Community Cloud](https://share.streamlit.io) with GitHub.
2. Create an app from this repository: branch `main`, file `streamlit_app.py`.
3. Under advanced settings, choose Python 3.13.

Every push to `main` then redeploys the app. Yahoo Finance may refuse requests from shared
cloud servers, in which case the app says so and the bundled sample still works.

## Credits

Sample prices come from [skfolio](https://github.com/skfolio/skfolio) (BSD 3-Clause). See
[`sample_data/README.md`](efficient_frontier/sample_data/README.md).
