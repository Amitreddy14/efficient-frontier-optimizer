"""Command line entry point."""

import argparse
import sys
from collections.abc import Sequence
from datetime import date
from pathlib import Path

from efficient_frontier.analysis import analyse
from efficient_frontier.chart import frontier_chart
from efficient_frontier.data import DEFAULT_TICKERS, DataError, download, load_sample
from efficient_frontier.optimize import OptimizationError


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    load = download if args.source == "yahoo" else load_sample
    try:
        prices = load(args.tickers, args.start, args.end)
        analysis = analyse(prices, args.risk_free, args.portfolios, args.seed)
    except (DataError, OptimizationError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    first, last = prices.index[0], prices.index[-1]
    print(f"{len(prices):,} days of prices, {first:%Y-%m-%d} to {last:%Y-%m-%d}\n")
    percent = "{:.1%}".format
    scores = analysis.scores()
    print(scores.to_string(formatters={"Return": percent, "Risk": percent}, float_format="%.2f"))
    print("\nWeights")
    print(analysis.weights().to_string(float_format=percent))
    frontier_chart(analysis).write_html(args.output)
    print(f"\nChart saved to {args.output}")
    return 0


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="efficient-frontier",
        description="Plot random portfolios, the efficient frontier and the max Sharpe mix.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--tickers", nargs="+", default=list(DEFAULT_TICKERS))
    parser.add_argument(
        "--source",
        choices=["sample", "yahoo"],
        default="sample",
        help="bundled 2018-2022 prices, or live prices from Yahoo Finance",
    )
    parser.add_argument("--start", type=date.fromisoformat, help="YYYY-MM-DD")
    parser.add_argument("--end", type=date.fromisoformat, help="YYYY-MM-DD, inclusive")
    parser.add_argument("--risk-free", type=float, default=0.02, help="annual rate, 0.02 is 2%%")
    parser.add_argument("--portfolios", type=_positive, default=5000, help="random mixes to draw")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("efficient_frontier.html"))
    return parser


def _positive(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value
