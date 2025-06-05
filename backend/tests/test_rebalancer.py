"""Test rebalancer"""

import pytest
import numpy as np

from portfolio_trajectory.simulation.rebalancer import PlaceholderRebalancer
from portfolio_trajectory.types import EngineData, NominalRealArray


@pytest.fixture(name="placeholder_rebalancer_with_assets")
def fixture_placeholder_rebalancer_with_assets():
    """Provides a PlaceholderRebalancer instance with 3 assets."""
    return PlaceholderRebalancer(_num_assets=3)


@pytest.fixture(name="cashflow_for_rebalancer")
def fixture_cashflow_for_rebalancer():
    """Provides sample cashflow for rebalancer tests."""
    return NominalRealArray(
        nominal=np.array([50.0, -20.0]), real=np.array([49.0, -19.6])
    )


def test_placeholder_rebalancer_should_rebalance_no_crash(
    placeholder_rebalancer_with_assets: PlaceholderRebalancer,
    sample_engine_data: EngineData,
):
    """Verifies should_rebalance executes without errors."""
    rebalancer = placeholder_rebalancer_with_assets
    step = 0
    result = rebalancer.should_rebalance(sample_engine_data, step)
    assert isinstance(result, bool)


def test_placeholder_rebalancer_rebalance_no_crash(
    placeholder_rebalancer_with_assets: PlaceholderRebalancer,
    sample_engine_data: EngineData,
):
    """Verifies rebalance executes without errors."""
    rebalancer = placeholder_rebalancer_with_assets
    step = 5
    result = rebalancer.rebalance(sample_engine_data, step)
    assert isinstance(result, NominalRealArray)
    assert result.nominal.shape == sample_engine_data.balances.nominal.shape


def test_placeholder_rebalancer_distribute_cashflow_no_crash(
    placeholder_rebalancer_with_assets: PlaceholderRebalancer,
    cashflow_for_rebalancer: NominalRealArray,
    sample_engine_data: EngineData,
):
    """Verifies distribute_cashflow executes without errors."""
    rebalancer = placeholder_rebalancer_with_assets
    step = 2
    result = rebalancer.distribute_cashflow(
        cashflow_for_rebalancer, sample_engine_data, step
    )
    assert isinstance(result, NominalRealArray)
    assert result.nominal.shape == (
        cashflow_for_rebalancer.nominal.shape[0],
        rebalancer.num_assets,
    )


def test_placeholder_rebalancer_num_assets_no_crash(
    placeholder_rebalancer_with_assets: PlaceholderRebalancer,
):
    """Verifies num_assets property accesses without errors."""
    rebalancer = placeholder_rebalancer_with_assets
    num_assets = rebalancer.num_assets
    assert isinstance(num_assets, int)
    assert num_assets > 0
