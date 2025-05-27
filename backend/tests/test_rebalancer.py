"""Test the implementation of Rebalancer."""

import numpy as np
import pytest
from portfolio_trajectory.simulation.rebalancer import FixedIntervalRebalancer


@pytest.fixture(name="sample_weights")
def fixture_sample_weights():
    """Provide sample weights."""
    return np.array([0.2, 0.5, 0.3])


@pytest.fixture(name="sample_balances")
def fixture_sample_balances():
    """Provide sample balances."""
    return np.array(
        [
            [[40.0, 40.0, 20.0], [20.0, 20.0, 10.0]],
            [[80.0, 80.0, 40.0], [40.0, 40.0, 20.0]],
            [[120.0, 120.0, 60.0], [50.0, 50.0, 25.0]],
        ]
    )


@pytest.fixture(name="sample_interval")
def fixture_sample_interval():
    """Provide sample step interval."""
    return 2


def test_fixed_interval_rebalancer_rebalance(
    sample_weights: np.ndarray, sample_balances: np.ndarray, sample_interval: int
):
    """Test FixedIntervalRebalancer rebalance method."""

    rebalancer = FixedIntervalRebalancer(
        step_interval=sample_interval, weights=sample_weights
    )

    expected_rebalanced = np.array(
        [
            [[20.0, 50.0, 30.0], [10.0, 25.0, 15.0]],
            [[40.0, 100.0, 60.0], [20.0, 50.0, 30.0]],
            [[60.0, 150.0, 90.0], [25.0, 62.5, 37.5]],
        ]
    )

    rebalanced = np.empty((3, 2, 3))

    for step, current_balances in enumerate(sample_balances):
        rebalanced[step] = rebalancer.rebalance(current_balances, step)

    assert (expected_rebalanced[0] == rebalanced[0]).all()
    assert (expected_rebalanced[1] == rebalanced[1]).all()
    assert (expected_rebalanced[2] == rebalanced[2]).all()
    assert (expected_rebalanced == rebalanced).all()


def test_fixed_interval_rebalancer_usage(
    sample_weights: np.ndarray, sample_balances: np.ndarray, sample_interval: int
):
    """Test FixedIntervalRebalancer usage."""

    rebalancer = FixedIntervalRebalancer(
        step_interval=sample_interval, weights=sample_weights
    )

    expected_rebalanced = np.array(
        [
            [[20.0, 50.0, 30.0], [10.0, 25.0, 15.0]],
            [[80.0, 80.0, 40.0], [40.0, 40.0, 20.0]],
            [[60.0, 150.0, 90.0], [25.0, 62.5, 37.5]],
        ]
    )

    rebalanced = np.empty((3, 2, 3))

    for step, current_balances in enumerate(sample_balances):
        if rebalancer.should_rebalance(current_balances, step):
            rebalanced[step] = rebalancer.rebalance(current_balances, step)
        else:
            rebalanced[step] = current_balances

    assert (expected_rebalanced[0] == rebalanced[0]).all()
    assert (expected_rebalanced[1] == rebalanced[1]).all()
    assert (expected_rebalanced[2] == rebalanced[2]).all()
    assert (expected_rebalanced == rebalanced).all()
