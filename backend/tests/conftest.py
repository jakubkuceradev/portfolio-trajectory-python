import pytest
import numpy as np
from portfolio_trajectory.simulation.models import MultiAssetBootstrapReturnModel
from portfolio_trajectory.types import (
    EngineData,
    NominalRealArray,
    Parameters,
    MetricsData,
    PathsData,
    SimulationData,
    ResponseArray,
    ResponseMetric,
    ResponsePath,
    ResponsePercentilePaths,
    ResponseParameters,
    ResponsePercentileMetric,
    ResponseData,
)


@pytest.fixture(name="sample_rng")
def fixture_sample_rng():
    """Provide a sample NumPy random number generator."""
    return np.random.default_rng(42)


@pytest.fixture(name="sample_historical_returns")
def fixture_sample_historical_returns():
    """Provide sample historical returns (e.g., 6 time steps, 3 assets)."""
    return np.array(
        [
            [0.20, 0.05, 0.00],
            [0.10, 0.05, 0.00],
            [-0.2, 0.00, 1.00],
            [0.30, 0.05, 0.00],
            [0.50, 0.10, -1.0],
            [0.00, -0.1, 0.00],
        ]
    )


@pytest.fixture(name="sample_historical_inflation")
def fixture_sample_historical_inflation():
    """Provide sample historical inflation rates."""
    return np.array(
        [
            0.01,
            0.02,
            0.005,
            0.015,
            0.025,
            0.01,
        ]
    )


@pytest.fixture(name="sample_indices")
def fixture_sample_indices():
    """Provide sample indices for bootstrapping."""
    return np.array(
        [
            [0, 4],
            [3, 2],
            [2, 5],
            [0, 4],
            [1, 0],
        ],
    )


@pytest.fixture(name="sample_bootstrap_model_simple")
def fixture_sample_bootstrap_model_simple(
    sample_historical_returns, sample_historical_inflation, sample_rng
):
    """Provide a sample bootstrap model with block size of 1."""
    return MultiAssetBootstrapReturnModel(
        historical_returns=sample_historical_returns,
        historical_inflation=sample_historical_inflation,
        block_size=1,
        rng=sample_rng,
    )


@pytest.fixture(name="sample_bootstrap_results")
def fixture_sample_bootstrap_results(sample_bootstrap_model_simple):
    """Provide sample ReturnModelResults from the bootstrap model."""
    num_paths = 2
    nominal_returns = np.array(
        [
            [0.01, 0.02, 0.03],
            [0.02, 0.01, 0.02],
            [0.03, 0.04, 0.01],
            [0.01, 0.02, 0.03],
            [0.02, 0.01, 0.02],
        ]
    )
    real_returns = nominal_returns * 0.9  # Simplified for example
    inflation_rates = np.array([0.01, 0.015, 0.01, 0.005, 0.01])

    nominal_returns_expanded = np.tile(nominal_returns, (num_paths, 1, 1))
    real_returns_expanded = np.tile(real_returns, (num_paths, 1, 1))
    inflation_rates_expanded = np.tile(inflation_rates, (num_paths, 1))

    return {
        "nominal_returns": nominal_returns_expanded,
        "real_returns": real_returns_expanded,
        "inflation_rates": inflation_rates_expanded,
    }


# --- Fixtures for `portfolio_trajectory.types` ---


@pytest.fixture(name="sample_nominal_real_array")
def fixture_sample_nominal_real_array():
    """Provide a sample NominalRealArray."""
    return NominalRealArray(
        nominal=np.array([[100.0, 200.0], [105.0, 210.0]]),
        real=np.array([[98.0, 196.0], [102.9, 205.8]]),
    )


@pytest.fixture(name="sample_parameters")
def fixture_sample_parameters():
    """Provide sample Parameters."""
    return Parameters(
        num_steps=5,
        num_paths=10,
        initial_balances=NominalRealArray(
            nominal=np.array([100.0, 100.0, 100.0]),
            real=np.array([98.0, 98.0, 98.0]),
        ),
    )


@pytest.fixture(name="sample_engine_data")
def fixture_sample_engine_data():
    """Provide sample EngineData."""
    num_paths = 2
    num_steps = 5
    num_assets = 3

    # Create realistic-ish data for EngineData
    balances_nominal = np.random.rand(num_paths, num_steps, num_assets) * 1000
    balances_real = balances_nominal * 0.98

    returns_nominal = np.random.rand(num_paths, num_steps, num_assets) * 0.1 - 0.05
    returns_real = returns_nominal * 0.95

    cashflows_nominal = np.random.rand(num_paths, num_steps, num_assets) * 50 - 25
    cashflows_real = cashflows_nominal * 0.97

    inflation_rates = np.random.rand(num_paths, num_steps) * 0.03
    cumulative_inflation = np.cumprod(1 + inflation_rates, axis=1)

    return EngineData(
        balances=NominalRealArray(nominal=balances_nominal, real=balances_real),
        returns=NominalRealArray(nominal=returns_nominal, real=returns_real),
        cashflows=NominalRealArray(nominal=cashflows_nominal, real=cashflows_real),
        inflation_rates=inflation_rates,
        cumulative_inflation=cumulative_inflation,
    )


@pytest.fixture(name="sample_metrics_data")
def fixture_sample_metrics_data():
    """Provide sample MetricsData."""
    return MetricsData(
        end_balance=NominalRealArray(
            nominal=np.array([1500.0, 1200.0]), real=np.array([1450.0, 1180.0])
        ),
        mean_return=NominalRealArray(
            nominal=np.array([0.05, 0.03]), real=np.array([0.04, 0.02])
        ),
        volatility=NominalRealArray(
            nominal=np.array([0.1, 0.08]), real=np.array([0.09, 0.07])
        ),
        max_drawdown=NominalRealArray(
            nominal=np.array([-0.2, -0.15]), real=np.array([-0.18, -0.14])
        ),
        total_contributions=NominalRealArray(
            nominal=np.array([100.0, 50.0]), real=np.array([98.0, 49.0])
        ),
        total_withdrawals=NominalRealArray(
            nominal=np.array([-20.0, -30.0]), real=np.array([-19.5, -29.0])
        ),
    )


@pytest.fixture(name="sample_paths_data")
def fixture_sample_paths_data():
    """Provide sample PathsData."""
    num_paths = 2
    num_steps = 5
    num_assets = 3

    balances_nominal = np.random.rand(num_paths, num_steps, num_assets) * 1000 + 100
    balances_real = balances_nominal * 0.98

    returns_nominal = np.random.rand(num_paths, num_steps, num_assets) * 0.1 - 0.02
    returns_real = returns_nominal * 0.95

    cashflows_nominal = np.random.rand(num_paths, num_steps, num_assets) * 20 - 10
    cashflows_real = cashflows_nominal * 0.97

    inflation = np.random.rand(num_paths, num_steps) * 0.01

    return PathsData(
        balances=NominalRealArray(nominal=balances_nominal, real=balances_real),
        returns=NominalRealArray(nominal=returns_nominal, real=returns_real),
        cashflows=NominalRealArray(nominal=cashflows_nominal, real=cashflows_real),
        inflation=inflation,
    )


@pytest.fixture(name="sample_simulation_data")
def fixture_sample_simulation_data(
    sample_parameters, sample_paths_data, sample_metrics_data
):
    """Provide sample SimulationData."""
    return SimulationData(
        parameters=sample_parameters,
        paths=sample_paths_data,
        metrics=sample_metrics_data,
    )


@pytest.fixture(name="sample_response_array")
def fixture_sample_response_array():
    """Provide a sample ResponseArray."""
    return ResponseArray(nominal=[100.0, 200.0, 300.0], real=[98.0, 196.0, 294.0])


@pytest.fixture(name="sample_response_metric")
def fixture_sample_response_metric():
    """Provide a sample ResponseMetric."""
    return ResponseMetric(nominal=1500.0, real=1450.0, path_id=0)


@pytest.fixture(name="sample_response_path")
def fixture_sample_response_path():
    """Provide a sample ResponsePath."""
    num_steps = 5
    path_id = 0
    return ResponsePath(
        path_id=path_id,
        balances=ResponseArray(
            nominal=[100.0 + i * 10 for i in range(num_steps)],
            real=[98.0 + i * 9.5 for i in range(num_steps)],
        ),
        returns=ResponseArray(
            nominal=[0.01 + i * 0.001 for i in range(num_steps)],
            real=[0.009 + i * 0.0009 for i in range(num_steps)],
        ),
        cashflows=ResponseArray(
            nominal=[10.0 if i % 2 == 0 else -5.0 for i in range(num_steps)],
            real=[9.8 if i % 2 == 0 else -4.9 for i in range(num_steps)],
        ),
        inflation=[0.01, 0.015, 0.01, 0.005, 0.01],
    )


@pytest.fixture(name="sample_response_percentile_paths")
def fixture_sample_response_percentile_paths():
    """Provide a sample ResponsePercentilePaths."""
    num_steps = 5
    return ResponsePercentilePaths(
        percentile=50.0,
        balances=ResponseArray(
            nominal=[110.0 + i * 10 for i in range(num_steps)],
            real=[108.0 + i * 9.5 for i in range(num_steps)],
        ),
        returns=ResponseArray(
            nominal=[0.015 + i * 0.001 for i in range(num_steps)],
            real=[0.014 + i * 0.0009 for i in range(num_steps)],
        ),
        cashflows=ResponseArray(
            nominal=[10.0 if i % 2 == 0 else -5.0 for i in range(num_steps)],
            real=[9.8 if i % 2 == 0 else -4.9 for i in range(num_steps)],
        ),
        inflation=[0.01, 0.015, 0.01, 0.005, 0.01],
    )


@pytest.fixture(name="sample_response_parameters")
def fixture_sample_response_parameters():
    """Provide sample ResponseParameters."""
    return ResponseParameters(
        num_steps=5,
        num_paths=10,
        initial_balances=ResponseArray(nominal=[100.0], real=[98.0]),
    )


@pytest.fixture(name="sample_response_percentile_metric")
def fixture_sample_response_percentile_metric(sample_response_metric):
    """Provide a sample ResponsePercentileMetric."""
    return ResponsePercentileMetric(
        percentile=50.0,
        end_balance=sample_response_metric,
        mean_return=ResponseMetric(nominal=0.03, real=0.028, path_id=0),
        volatility=ResponseMetric(nominal=0.08, real=0.075, path_id=0),
        max_drawdown=ResponseMetric(nominal=-0.1, real=-0.09, path_id=0),
        total_contributions=ResponseMetric(nominal=100.0, real=98.0, path_id=0),
        total_withdrawals=ResponseMetric(nominal=-20.0, real=-19.5, path_id=0),
    )


@pytest.fixture(name="sample_response_data")
def fixture_sample_response_data(
    sample_response_parameters,
    sample_response_path,
    sample_response_percentile_paths,
    sample_response_percentile_metric,
):
    """Provide a sample ResponseData."""
    # Create a dictionary of paths (e.g., two paths)
    paths_dict = {
        0: sample_response_path,
        1: ResponsePath(
            path_id=1,
            balances=ResponseArray(
                nominal=[90.0, 95.0, 100.0, 105.0, 110.0],
                real=[88.0, 92.5, 97.0, 101.5, 106.0],
            ),
            returns=ResponseArray(
                nominal=[0.005, 0.006, 0.007, 0.008, 0.009],
                real=[0.004, 0.005, 0.006, 0.007, 0.008],
            ),
            cashflows=ResponseArray(
                nominal=[0.0, 0.0, 0.0, 0.0, 0.0], real=[0.0, 0.0, 0.0, 0.0, 0.0]
            ),
            inflation=[0.01, 0.015, 0.01, 0.005, 0.01],
        ),
    }

    percentile_paths_list = [
        sample_response_percentile_paths,
        ResponsePercentilePaths(
            percentile=25.0,
            balances=ResponseArray(
                nominal=[95.0, 100.0, 105.0, 110.0, 115.0],
                real=[93.0, 97.0, 101.0, 105.0, 109.0],
            ),
            returns=ResponseArray(
                nominal=[0.008, 0.009, 0.01, 0.011, 0.012],
                real=[0.007, 0.008, 0.009, 0.01, 0.011],
            ),
            cashflows=ResponseArray(
                nominal=[5.0, 0.0, 5.0, 0.0, 5.0], real=[4.9, 0.0, 4.9, 0.0, 4.9]
            ),
            inflation=[0.01, 0.015, 0.01, 0.005, 0.01],
        ),
    ]

    metrics_list = [
        sample_response_percentile_metric,
        ResponsePercentileMetric(
            percentile=75.0,
            end_balance=ResponseMetric(nominal=1800.0, real=1750.0, path_id=0),
            mean_return=ResponseMetric(nominal=0.06, real=0.055, path_id=0),
            volatility=ResponseMetric(nominal=0.12, real=0.11, path_id=0),
            max_drawdown=ResponseMetric(nominal=-0.05, real=-0.045, path_id=0),
            total_contributions=ResponseMetric(nominal=150.0, real=145.0, path_id=0),
            total_withdrawals=ResponseMetric(nominal=-10.0, real=-9.7, path_id=0),
        ),
    ]

    return ResponseData(
        parameters=sample_response_parameters,
        paths=paths_dict,
        percentile_paths=percentile_paths_list,
        metrics=metrics_list,
    )
