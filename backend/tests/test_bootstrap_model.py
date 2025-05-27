import pytest
import numpy as np
from portfolio_trajectory.simulation.models import (
    MultiAssetBootstrapReturnModel,
    ReturnModelResults,
)


def test_compute_nominal_returns(
    sample_bootstrap_model_simple: MultiAssetBootstrapReturnModel,
):
    """Test the nominal returns helper method."""
    indices = sample_bootstrap_model_simple._compute_random_indices(5, 2)
    nominal = sample_bootstrap_model_simple._compute_nominal_returns(indices)
    expected = np.array(
        [
            [[0.2, 0.05, 0.0], [0.5, 0.1, -1.0]],
            [[0.3, 0.05, 0.0], [-0.2, 0.0, 1.0]],
            [[-0.2, 0.0, 1.0], [0.0, -0.1, 0.0]],
            [[0.2, 0.05, 0.0], [0.5, 0.1, -1.0]],
            [[0.1, 0.05, 0.0], [0.2, 0.05, 0.0]],
        ]
    )
    assert (nominal == expected).all()


def test_compute_inflation_rates(
    sample_bootstrap_model_simple: MultiAssetBootstrapReturnModel,
):
    """Test the inflation rates helper method."""
    indices = sample_bootstrap_model_simple._compute_random_indices(5, 2)
    inflation = sample_bootstrap_model_simple._compute_inflation_rates(indices)
    expected = np.array(
        [
            [0.1, 0.1],
            [0.2, 0.0],
            [0.0, 0.05],
            [0.1, 0.1],
            [0.0, 0.1],
        ],
    )
    assert (inflation == expected).all()


def test_real_returns(
    sample_bootstrap_model_simple: MultiAssetBootstrapReturnModel,
):
    """Test the real returns helper method."""
    indices = sample_bootstrap_model_simple._compute_random_indices(5, 2)
    nominal = sample_bootstrap_model_simple._compute_nominal_returns(indices)
    inflation = sample_bootstrap_model_simple._compute_inflation_rates(indices)
    real = sample_bootstrap_model_simple._compute_real_returns(nominal, inflation)

    expected = np.array(
        [
            [[0.091, -0.045, -0.091], [0.364, 0.0, -1.0]],
            [[0.083, -0.125, -0.167], [-0.200, 0.0, 1.0]],
            [[-0.20, 0.0000, 1.0], [-0.048, -0.143, -0.048]],
            [[0.091, -0.045, -0.091], [0.364, 0.0, -1.0]],
            [[0.100, 0.0500, 0.0], [0.091, -0.045, -0.091]],
        ]
    )

    assert np.isclose(real, expected, rtol=0.1).all()


def test_cumulative_inflation(
    sample_bootstrap_model_simple: MultiAssetBootstrapReturnModel,
):
    """Test the cumulative inflation helper method."""
    indices = sample_bootstrap_model_simple._compute_random_indices(5, 2)
    inflation = sample_bootstrap_model_simple._compute_inflation_rates(indices)
    cumulative = sample_bootstrap_model_simple._compute_cumulative_inflation(inflation)
    expected = np.array(
        [
            [1.1, 1.1],
            [1.32, 1.1],
            [1.32, 1.155],
            [1.452, 1.2705],
            [1.452, 1.39755],
        ],
    )

    assert np.isclose(cumulative, expected, rtol=0.0001).all()


def test_results(sample_bootstrap_model_simple: MultiAssetBootstrapReturnModel):
    """Test ReturnModelResults computation"""

    expected: ReturnModelResults = ReturnModelResults(
        nominal_returns=np.array(
            [
                [[0.2, 0.05, 0.0], [0.5, 0.1, -1.0]],
                [[0.3, 0.05, 0.0], [-0.2, 0.0, 1.0]],
                [[-0.2, 0.0, 1.0], [0.0, -0.1, 0.0]],
                [[0.2, 0.05, 0.0], [0.5, 0.1, -1.0]],
                [[0.1, 0.05, 0.0], [0.2, 0.05, 0.0]],
            ]
        ),
        real_returns=np.array(
            [
                [[0.091, -0.045, -0.091], [0.364, 0.0, -1.0]],
                [[0.083, -0.125, -0.167], [-0.200, 0.0, 1.0]],
                [[-0.20, 0.0000, 1.0], [-0.048, -0.143, -0.048]],
                [[0.091, -0.045, -0.091], [0.364, 0.0, -1.0]],
                [[0.100, 0.0500, 0.0], [0.091, -0.045, -0.091]],
            ]
        ),
        inflation_rates=np.array(
            [
                [0.1, 0.1],
                [0.2, 0.0],
                [0.0, 0.05],
                [0.1, 0.1],
                [0.0, 0.1],
            ],
        ),
        cumulative_inflation=np.array(
            [
                [1.1, 1.1],
                [1.32, 1.1],
                [1.32, 1.155],
                [1.452, 1.2705],
                [1.452, 1.39755],
            ],
        ),
    )

    results = sample_bootstrap_model_simple.get_results(5, 2)

    assert (results.nominal_returns == expected.nominal_returns).all()
    assert (results.inflation_rates == expected.inflation_rates).all()
    assert np.isclose(results.real_returns, expected.real_returns, rtol=0.1).all()
    assert np.isclose(
        results.cumulative_inflation, expected.cumulative_inflation, rtol=0.001
    ).all()
