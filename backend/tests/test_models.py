"""Tests for portfolio_trajectory.simulation.models module."""

import pytest
import numpy as np

from portfolio_trajectory.simulation.models import (
    MultiAssetBootstrapReturnModel,
)


@pytest.fixture(name="multi_asset_bootstrap_model")
def fixture_multi_asset_bootstrap_model(
    sample_historical_returns: np.ndarray,
    sample_historical_inflation: np.ndarray,
    sample_rng: np.random.Generator,
):
    """Provides a MultiAssetBootstrapReturnModel instance."""
    return MultiAssetBootstrapReturnModel(
        historical_returns=sample_historical_returns,
        historical_inflation=sample_historical_inflation,
        block_size=2,
        rng=sample_rng,
    )


def test_multi_asset_bootstrap_model_post_init_no_crash(
    sample_historical_returns: np.ndarray,
    sample_historical_inflation: np.ndarray,
    sample_rng: np.random.Generator,
):
    """Verifies __post_init__ executes without errors for valid inputs."""
    MultiAssetBootstrapReturnModel(
        historical_returns=sample_historical_returns,
        historical_inflation=sample_historical_inflation,
        block_size=2,
        rng=sample_rng,
    )


def test_multi_asset_bootstrap_model_post_init_inflation_dim_error():
    """Verifies __post_init__ raises ValueError for invalid inflation dimension."""
    historical_returns = np.array([[0.1, 0.05], [0.02, 0.03]])
    historical_inflation = np.array([[0.01, 0.02]])  # 2D array
    rng = np.random.default_rng()
    with pytest.raises(ValueError):
        MultiAssetBootstrapReturnModel(
            historical_returns=historical_returns,
            historical_inflation=historical_inflation,
            block_size=1,
            rng=rng,
        )


def test_multi_asset_bootstrap_model_post_init_block_size_negative_error():
    """Verifies __post_init__ raises ValueError for negative block_size."""
    historical_returns = np.array([[0.1, 0.05], [0.02, 0.03]])
    historical_inflation = np.array([0.01, 0.02])
    rng = np.random.default_rng()
    with pytest.raises(ValueError):
        MultiAssetBootstrapReturnModel(
            historical_returns=historical_returns,
            historical_inflation=historical_inflation,
            block_size=0,
            rng=rng,
        )


def test_multi_asset_bootstrap_model_post_init_block_size_too_large_error():
    """Verifies __post_init__ raises ValueError for block_size larger than history."""
    historical_returns = np.array([[0.1, 0.05], [0.02, 0.03]])
    historical_inflation = np.array([0.01, 0.02])
    rng = np.random.default_rng()
    with pytest.raises(ValueError):
        MultiAssetBootstrapReturnModel(
            historical_returns=historical_returns,
            historical_inflation=historical_inflation,
            block_size=3,  # historical_returns length is 2
            rng=rng,
        )


def test_multi_asset_bootstrap_model_get_results_no_crash(
    multi_asset_bootstrap_model: MultiAssetBootstrapReturnModel,
):
    """Verifies get_results executes without errors."""
    model = multi_asset_bootstrap_model
    num_steps = 5
    num_paths = 3
    result = model.get_results(num_steps, num_paths)
    assert result.returns.nominal.shape == (num_steps, num_paths, model.num_assets)
    assert result.inflation_rates.shape == (num_steps, num_paths)
    assert result.cumulative_inflation.shape == (num_steps, num_paths)


def test_multi_asset_bootstrap_model_get_results_num_steps_zero_error(
    multi_asset_bootstrap_model: MultiAssetBootstrapReturnModel,
):
    """Verifies get_results raises ValueError for zero num_steps."""
    model = multi_asset_bootstrap_model
    num_steps = 0
    num_paths = 3
    with pytest.raises(ValueError):
        model.get_results(num_steps, num_paths)


def test_multi_asset_bootstrap_model_get_results_num_paths_less_than_two_error(
    multi_asset_bootstrap_model: MultiAssetBootstrapReturnModel,
):
    """Verifies get_results raises ValueError for num_paths less than 2."""
    model = multi_asset_bootstrap_model
    num_steps = 5
    num_paths = 1
    with pytest.raises(ValueError):
        model.get_results(num_steps, num_paths)


def test_multi_asset_bootstrap_model_num_assets_no_crash(
    multi_asset_bootstrap_model: MultiAssetBootstrapReturnModel,
):
    """Verifies num_assets property accesses without errors."""
    model = multi_asset_bootstrap_model
    num_assets = model.num_assets
    assert isinstance(num_assets, int)
    assert num_assets > 0


def test_multi_asset_bootstrap_model_compute_random_indices_no_crash(
    multi_asset_bootstrap_model: MultiAssetBootstrapReturnModel,
):
    """Verifies _compute_random_indices executes without errors."""
    model = multi_asset_bootstrap_model
    num_steps = 5
    num_paths = 3
    indices = model._compute_random_indices(num_steps, num_paths)
    assert isinstance(indices, np.ndarray)
    assert indices.shape == (num_steps, num_paths)


def test_multi_asset_bootstrap_model_compute_nominal_returns_no_crash(
    multi_asset_bootstrap_model: MultiAssetBootstrapReturnModel,
):
    """Verifies _compute_nominal_returns executes without errors."""
    model = multi_asset_bootstrap_model
    num_steps = 5
    num_paths = 3
    indices = model._compute_random_indices(num_steps, num_paths)
    nominal_returns = model._compute_nominal_returns(indices)
    assert isinstance(nominal_returns, np.ndarray)
    assert nominal_returns.shape == (num_steps, num_paths, model.num_assets)


def test_multi_asset_bootstrap_model_compute_inflation_rates_no_crash(
    multi_asset_bootstrap_model: MultiAssetBootstrapReturnModel,
):
    """Verifies _compute_inflation_rates executes without errors."""
    model = multi_asset_bootstrap_model
    num_steps = 5
    num_paths = 3
    indices = model._compute_random_indices(num_steps, num_paths)
    inflation_rates = model._compute_inflation_rates(indices)
    assert isinstance(inflation_rates, np.ndarray)
    assert inflation_rates.shape == (num_steps, num_paths)


def test_multi_asset_bootstrap_model_compute_real_returns_no_crash(
    multi_asset_bootstrap_model: MultiAssetBootstrapReturnModel,
):
    """Verifies _compute_real_returns executes without errors."""
    model = multi_asset_bootstrap_model
    num_steps = 5
    num_paths = 3
    # Need inputs with correct shapes
    nominal_returns = np.random.rand(num_steps, num_paths, model.num_assets)
    inflation_rates = np.random.rand(num_steps, num_paths)
    real_returns = model._compute_real_returns(nominal_returns, inflation_rates)
    assert isinstance(real_returns, np.ndarray)
    assert real_returns.shape == (num_steps, num_paths, model.num_assets)


def test_multi_asset_bootstrap_model_compute_cumulative_inflation_no_crash(
    multi_asset_bootstrap_model: MultiAssetBootstrapReturnModel,
):
    """Verifies _compute_cumulative_inflation executes without errors."""
    model = multi_asset_bootstrap_model
    num_steps = 5
    num_paths = 3
    inflation_rates = np.random.rand(num_steps, num_paths)
    cumulative_inflation = model._compute_cumulative_inflation(inflation_rates)
    assert isinstance(cumulative_inflation, np.ndarray)
    assert cumulative_inflation.shape == (num_steps, num_paths)
