# Portfolio Trajectory

A vectorized Monte Carlo engine for long-term investing and retirement
planning. It resamples about a century of real market and inflation history
to show the range of outcomes a savings plan can produce, in both nominal and
inflation-adjusted money.

![Percentile fan chart of 10,000 simulated 30-year savings paths](docs/images/savings-fan-chart.png)

## What a 30-year savings plan looks like

The chart above is produced by
[`backend/examples/savings_simulation.py`](backend/examples/savings_simulation.py).
It invests 10,000 up front, then 500 a month for 30 years, entirely in the US
stock market. Contributions rise with inflation, so all values are in today's
money. Returns and inflation come from Fama-French and BLS data covering July
1926 to April 2025.

- **Median outcome:** 713k, from 190k contributed.
- **Spread:** 5% of paths end below 208k and 5% end above 2.71M.
- **Losing money:** 3.8% of paths end with less than was contributed.
- **Drawdowns:** the median path has a worst peak-to-trough fall of 52%.
- **Speed:** 10,000 paths of 360 monthly steps simulate in about 0.1 seconds on
  a laptop CPU.

### Block size changes the tails, not the median

The engine resamples history in contiguous blocks of months, which keeps
streaks such as crashes and recoveries intact. Changing the block length
barely moves the median but changes how extreme the outcomes get:

| Block length | 5th percentile | Median | 95th percentile | Ends below contributions |
|---:|---:|---:|---:|---:|
| 1 month | 216k | 689k | 2.48M | 3.2% |
| 12 months | 208k | 713k | 2.71M | 3.8% |
| 60 months | 236k | 696k | 2.08M | 2.5% |

All three runs use seed 42 and 10,000 paths. The results ignore fees, taxes and
currency effects, and they assume the future resembles resampled US history.

## How the engine works

Each simulation combines four parts in `backend/portfolio_trajectory/simulation/`:

- **Return model:** `MultiAssetBootstrapReturnModel` draws random blocks of
  historical months for every path at once. Each block carries that month's
  return for every asset together with its inflation rate, so correlations
  between assets and inflation are preserved. Blocks can wrap around the end
  of history.
- **Cashflow strategy:** `FixedCashFlowStrategy` adds a fixed real
  contribution, or a withdrawal when the amount is negative. The nominal amount
  grows with simulated inflation.
- **Rebalancer:** decides how each cashflow is split across assets and when to
  restore target weights. `FixedIntervalRebalancer` rebalances on a fixed
  schedule.
- **Engine:** `Engine.simulate` steps through time and applies growth,
  cashflows and rebalancing to every path at once as NumPy array operations.
  It tracks nominal and real balances side by side.

`MetricsGenerator` then computes per-path end balance, annualized return,
volatility, maximum drawdown, and total contributions and withdrawals, plus
percentile paths. `serialize_to_response` converts the results into the
response schemas in `portfolio_trajectory/types/response.py`, ready to be
served by an API.

## Data

`backend/notebooks/dataset_preparation.ipynb` converts the raw source files
into monthly CSVs of `date` with `nominal_return` or `inflation_rate`:

| Dataset | Source | Coverage |
|---|---|---|
| US market and risk-free returns | Kenneth R. French data library, three-factor dataset | Jul 1926 to Apr 2025 |
| US, global and European market returns | AQR, Betting Against Beta factors | US from 1926, global from 1984, Europe from 1986, to Oct 2024 |
| US inflation | U.S. Bureau of Labor Statistics, CPI-U monthly change | Feb 1913 to Apr 2025 |
| Euro area inflation | ECB, HICP annual rate of change | Jan 1997 to May 2025 |

`backend/main.ipynb` walks through the whole pipeline step by step. It loads
and merges these datasets, downloads a single stock from Yahoo Finance, builds
a two-asset model, runs the engine and plots the percentile paths with Plotly.

## Run it

You need Python 3.12 or newer. From the `backend` directory:

```sh
python -m venv .venv
. .venv/bin/activate
pip install -e . pytest matplotlib
pytest
python examples/savings_simulation.py docs-chart.png
```

`pytest` runs 28 tests covering the bootstrap model, cashflows, rebalancer and
metrics. The example prints the block-length table above and writes the chart
to `docs-chart.png`. To open the walkthrough notebook, also install `jupyter`,
`plotly` and `yfinance`, then run `jupyter lab main.ipynb`.

## Status

The simulation library works and is tested. Three gaps remain:

- **API:** the FastAPI service is not written yet. The `Dockerfile` already
  points at `portfolio_trajectory.main:app`, which does not exist.
- **Rebalancing inside the engine:** `FixedIntervalRebalancer` passes its unit
  tests, but `Engine.simulate` hands it the full balance history instead of the
  current step, and the run fails with an `IndexError`. Until that is fixed,
  multi-asset simulations split each cashflow evenly across assets and never
  rebalance.
- **Euro area inflation:** `inflation_rate_eu.csv` holds annual rates, but the
  engine treats every rate as monthly. The file needs converting to monthly
  rates before an EU simulation gives meaningful real values.

## License

[MIT](LICENSE)
