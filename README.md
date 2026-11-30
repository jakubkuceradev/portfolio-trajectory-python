# Portfolio Trajectory

A vectorized Monte Carlo engine for long-term investing and retirement
planning. It resamples about a century of real market and inflation history
to show the range of outcomes a savings plan can produce, in both nominal and
inflation-adjusted money.

![Percentile fan chart of 10,000 simulated 30-year savings paths](docs/images/savings-fan-chart.png)

## What a 30-year savings plan looks like

The chart above comes from one run of the engine. It invests 10,000 up front,
then 500 a month for 30 years, entirely in the US stock market. Contributions
rise with inflation, so all values are in today's money. Returns and inflation
are resampled from Fama-French and BLS data covering July 1926 to April 2025.

- **Median outcome:** 713k, from 190k contributed.
- **Spread:** 5% of paths end below 208k and 5% end above 2.71M.
- **Losing money:** 3.8% of paths end with less than was contributed.
- **Drawdowns:** the median path has a worst peak-to-trough fall of 52%.
- **Speed:** 10,000 paths of 360 monthly steps simulate in about 0.1 seconds on
  a laptop CPU.

### Block length changes the tails, not the median

The engine resamples history in contiguous blocks of months, which keeps
streaks such as crashes and recoveries intact. Changing the block length
barely moves the median but changes how extreme the outcomes get:

| Block length | 5th percentile | Median | 95th percentile | Ends below contributions |
|---:|---:|---:|---:|---:|
| 1 month | 216k | 689k | 2.48M | 3.2% |
| 12 months | 208k | 713k | 2.71M | 3.8% |
| 60 months | 236k | 696k | 2.08M | 2.5% |

All three runs use random seed 42 and 10,000 paths. The results ignore fees,
taxes and currency effects, and they assume the future resembles resampled US
history.

The run is configured like this:

```python
engine = Engine(
    return_model=MultiAssetBootstrapReturnModel(
        historical_returns=us_market_returns,  # shape (months, assets)
        historical_inflation=us_inflation,     # shape (months,)
        block_size=12,
        circular=True,
        rng=np.random.default_rng(42),
    ),
    rebalancer=PlaceholderRebalancer(1),
    cashflow_strategy=FixedCashFlowStrategy(amount=500),
)
data = engine.simulate(
    Parameters(
        num_steps=12 * 30,
        num_paths=10_000,
        initial_balances=NominalRealArray(
            nominal=np.full(10_000, 10_000.0), real=np.full(10_000, 10_000.0)
        ),
    )
)
metrics = MetricsGenerator(percentiles=np.array([5, 25, 50, 75, 95]))
paths = metrics.aggregate_data(data)
summary = metrics.generate_metrics(paths)
```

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

The walkthrough notebook, `backend/main.ipynb`, combines these sources:

| Dataset | Source |
|---|---|
| US market returns | Kenneth R. French data library, Fama-French three factors |
| US and global market returns | AQR, Betting Against Beta factors |
| US inflation | U.S. Bureau of Labor Statistics, CPI-U |
| Individual stocks | Yahoo Finance, through `yfinance` |

The notebook merges the sources, checks for missing months, converts nominal
returns to real returns, builds a two-asset model, runs the engine and plots
percentile paths with Plotly.

## Development timeline

The project was built in stages between March and June 2025:

- **March 2025:** project setup, a placeholder FastAPI endpoint, and validated
  input and output schemas with tests.
- **May 2025:** the bootstrap return model and portfolio rebalancing.
- **June 2025:** the multi-asset engine, cashflow strategies, metrics,
  response serialization, the walkthrough notebook, and a test suite. Older
  prototype modules, including the FastAPI endpoint, were removed.
- **June 2025, on the `feature/add-datasets` branch:** a dataset preparation
  notebook with prepared CSVs for Fama-French, AQR, US CPI and euro area HICP.

## Run the tests

You need Python 3.12 or newer. From the `backend` directory:

```sh
python -m venv .venv
. .venv/bin/activate
pip install -e . pytest
pytest
```

`pytest` runs 28 tests covering the bootstrap model, cashflows, rebalancer and
metrics.

To run the notebook, install `jupyter`, `plotly` and `yfinance` as well. It
expects the raw source files next to it: `cpi_usa.csv`,
`F-F_Research_Data_Factors.csv` and `aqr_dataset_mkt_risk_free.csv`. These
are not committed on `main`.

## Status

The simulation library works and is tested. Two pieces are unfinished:

- **API:** the FastAPI service has not been rebuilt since the June refactor.
  The `Dockerfile` still points at `portfolio_trajectory.main:app`, which no
  longer exists.
- **Rebalancing inside the engine:** `FixedIntervalRebalancer` passes its unit
  tests, but `Engine.simulate` hands it the full balance history instead of the
  current step, and the run fails with an `IndexError`. Until that is fixed,
  multi-asset simulations split each cashflow evenly across assets and never
  rebalance.

## License

[MIT](LICENSE)
