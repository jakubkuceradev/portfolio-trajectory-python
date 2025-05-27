import pytest
import numpy as np
from portfolio_trajectory.simulation.engine import EngineData
from portfolio_trajectory.simulation.models import MultiAssetBootstrapReturnModel


@pytest.fixture(name="sample_rng")
def fixture_sample_rng():
    return np.random.default_rng(42)


@pytest.fixture(name="sample_historical_returns")
def fixture_sample_historical_returns():
    """Provide sample historical returns."""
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
    """Provide sample historical inflation."""
    return np.array(
        [
            0.1,
            0,
            0,
            0.2,
            0.1,
            0.05,
        ]
    )


@pytest.fixture(name="sample_indices")
def fixture_sample_indices():
    """Provide sample indices."""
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
