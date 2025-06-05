"""Tests for portfolio_trajectory.simulation.cashflow module."""

import pytest
import numpy as np

from portfolio_trajectory.simulation.cashflow import (
    ZeroCashFlowStrategy,
    FixedCashFlowStrategy,
)
from portfolio_trajectory.types import EngineData, NominalRealArray


@pytest.fixture(name="zero_cashflow_strategy")
def fixture_zero_cashflow_strategy():
    """Provides a ZeroCashFlowStrategy instance."""
    return ZeroCashFlowStrategy()


@pytest.fixture(name="fixed_cashflow_strategy")
def fixture_fixed_cashflow_strategy():
    """Provides a FixedCashFlowStrategy instance with a fixed amount."""
    return FixedCashFlowStrategy(amount=100.0)


def test_zero_cashflow_strategy_get_cashflow_no_crash(
    zero_cashflow_strategy: ZeroCashFlowStrategy,
    sample_engine_data: EngineData,
):
    """Verifies ZeroCashFlowStrategy.get_cashflow executes without errors."""
    strategy = zero_cashflow_strategy
    step = 0
    result = strategy.get_cashflow(sample_engine_data, step)
    assert isinstance(result, NominalRealArray)
    assert result.nominal.shape == (sample_engine_data.balances.nominal.shape[1],)
    assert result.real.shape == (sample_engine_data.balances.real.shape[1],)


def test_fixed_cashflow_strategy_get_cashflow_no_crash(
    fixed_cashflow_strategy: FixedCashFlowStrategy,
    sample_engine_data: EngineData,
):
    """Verifies FixedCashFlowStrategy.get_cashflow executes without errors."""
    strategy = fixed_cashflow_strategy
    step = 0
    result = strategy.get_cashflow(sample_engine_data, step)
    assert isinstance(result, NominalRealArray)
    assert result.nominal.shape == (sample_engine_data.balances.nominal.shape[1],)
    assert result.real.shape == (sample_engine_data.balances.real.shape[1],)
