"""Simulate 30 years of monthly saving into the US stock market.

Runs the library end to end on Fama-French US market returns and BLS CPI
inflation, prints summary statistics, and writes the README chart.

Usage, from the backend directory:

    python examples/savings_simulation.py [OUTPUT_PNG]

Install the package first with `pip install -e .` and matplotlib.
"""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from portfolio_trajectory.simulation.cashflow import FixedCashFlowStrategy
from portfolio_trajectory.simulation.engine import Engine
from portfolio_trajectory.simulation.metrics import MetricsGenerator
from portfolio_trajectory.simulation.models import MultiAssetBootstrapReturnModel
from portfolio_trajectory.simulation.rebalancer import PlaceholderRebalancer
from portfolio_trajectory.types import NominalRealArray, Parameters

DATA = Path(__file__).resolve().parents[1] / "notebooks"
YEARS = 30
NUM_PATHS = 10_000
INITIAL = 10_000.0
MONTHLY = 500.0
BLOCK_SIZES = (1, 12, 60)
PERCENTILES = np.array([5, 25, 50, 75, 95])
SEED = 42


def load_history() -> tuple[np.ndarray, np.ndarray, str]:
    """Return aligned monthly nominal returns, inflation rates and the date span."""
    returns = pd.read_csv(DATA / "ff/returns_market_usa_ff.csv", parse_dates=["date"])
    inflation = pd.read_csv(DATA / "cpi/inflation_rate_usa.csv", parse_dates=["date"])
    merged = returns.merge(inflation, on="date", how="inner").sort_values("date")
    span = f"{merged['date'].iloc[0]:%b %Y} to {merged['date'].iloc[-1]:%b %Y}"
    return (
        merged[["nominal_return"]].to_numpy(),
        merged["inflation_rate"].to_numpy(),
        span,
    )


def simulate(returns: np.ndarray, inflation: np.ndarray, block_size: int):
    """Run one simulation and return aggregated engine data and elapsed seconds."""
    engine = Engine(
        return_model=MultiAssetBootstrapReturnModel(
            historical_returns=returns,
            historical_inflation=inflation,
            block_size=block_size,
            circular=True,
            rng=np.random.default_rng(SEED),
        ),
        rebalancer=PlaceholderRebalancer(1),
        cashflow_strategy=FixedCashFlowStrategy(amount=MONTHLY),
    )
    initial = np.full(NUM_PATHS, INITIAL)
    parameters = Parameters(
        num_steps=12 * YEARS,
        num_paths=NUM_PATHS,
        initial_balances=NominalRealArray(nominal=initial, real=initial.copy()),
    )
    start = time.perf_counter()
    data = engine.simulate(parameters)
    elapsed = time.perf_counter() - start
    return MetricsGenerator(percentiles=PERCENTILES).aggregate_data(data), elapsed


def summarize(data, contributed: float) -> dict[str, float]:
    """Compute headline statistics in today's money."""
    metrics = MetricsGenerator(percentiles=PERCENTILES).generate_metrics(data)
    end = metrics.end_balance.real
    return {
        "p5": np.percentile(end, 5),
        "p50": np.percentile(end, 50),
        "p95": np.percentile(end, 95),
        "below_contributed": float(np.mean(end < contributed)),
        "median_drawdown": float(np.median(metrics.max_drawdown.real)),
    }


def plot(data, contributed_path: np.ndarray, span: str, output: Path) -> None:
    """Draw a percentile fan chart of real balances."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter

    years = np.arange(data.balances.real.shape[0]) / 12
    bands = np.percentile(data.balances.real, PERCENTILES, axis=1) / 1000
    blue, muted, text = "#257de0", "#666666", "#191919"

    plt.rcParams.update(
        {
            "font.size": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": muted,
            "xtick.color": muted,
            "ytick.color": muted,
            "axes.grid": True,
            "grid.color": "#e6e6e6",
        }
    )
    fig, ax = plt.subplots(figsize=(10, 5.4), dpi=160)
    ax.fill_between(years, bands[0], bands[4], color=blue, alpha=0.15, linewidth=0)
    ax.fill_between(years, bands[1], bands[3], color=blue, alpha=0.30, linewidth=0)
    ax.plot(years, bands[2], color=blue, linewidth=2)
    ax.plot(years, contributed_path / 1000, color=muted, linewidth=1.5, ls="--")

    end = years[-1]
    labels = [
        (bands[4][-1], "95th percentile", 0),
        (bands[3][-1], "75th", 0),
        (bands[2][-1], "Median", 0),
        (bands[1][-1], "25th", 0),
        (bands[0][-1], "5th", 7),
        (contributed_path[-1] / 1000, "Total contributed", -7),
    ]
    for y, label, dy in labels:
        ax.annotate(
            f"{label}  {y:,.0f}k",
            (end, y),
            xytext=(6, dy),
            textcoords="offset points",
            va="center",
            fontsize=9,
            color=text,
        )

    ax.set_xlim(0, end)
    ax.set_ylim(0, None)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}k"))
    ax.set_xlabel("Years")
    ax.set_ylabel("Portfolio value in today's money")
    ax.set_title(
        f"{NUM_PATHS:,} simulated paths: {INITIAL:,.0f} up front, "
        f"then {MONTHLY:,.0f} a month for {YEARS} years",
        loc="left",
        color=text,
        fontsize=13,
        pad=12,
    )
    fig.text(
        0.01,
        0.01,
        f"100% US stock market. 12-month block bootstrap of Fama-French returns and "
        f"BLS CPI inflation, {span}. Contributions grow with inflation.",
        fontsize=8,
        color=muted,
    )
    fig.tight_layout(rect=(0, 0.03, 0.88, 1))
    fig.savefig(output)
    plt.close(fig)


def main() -> None:
    returns, inflation, span = load_history()
    contributed = INITIAL + MONTHLY * 12 * YEARS
    contributed_path = INITIAL + MONTHLY * np.arange(12 * YEARS + 1)
    print(f"History: {len(returns)} months, {span}")
    print(f"Contributed in today's money: {contributed:,.0f}")
    print("block  p5  median  p95  below-contributed  median-max-drawdown  seconds")
    for block_size in BLOCK_SIZES:
        data, elapsed = simulate(returns, inflation, block_size)
        s = summarize(data, contributed)
        print(
            f"{block_size:>5}  {s['p5']:,.0f}  {s['p50']:,.0f}  {s['p95']:,.0f}  "
            f"{s['below_contributed']:.1%}  {s['median_drawdown']:.1%}  {elapsed:.2f}"
        )
        if block_size == 12 and len(sys.argv) > 1:
            plot(data, contributed_path, span, Path(sys.argv[1]))


if __name__ == "__main__":
    main()
