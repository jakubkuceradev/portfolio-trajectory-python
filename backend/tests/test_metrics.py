"""Tests for portfolio_trajectory.simulation.metrics module."""

import pytest
import numpy as np

from portfolio_trajectory.simulation.metrics import MetricsGenerator
from portfolio_trajectory.types import EngineData, NominalRealArray, MetricsData


@pytest.fixture(name="metrics_generator")
def fixture_metrics_generator():
    """Provides a MetricsGenerator instance."""
    return MetricsGenerator()


def test_metrics_generator_compute_end_balance_no_crash(
    metrics_generator: MetricsGenerator,
    sample_engine_data: EngineData,
):
    """Verifies _compute_end_balance executes without errors."""
    generator = metrics_generator
    result = generator._compute_end_balance(sample_engine_data.balances)
    assert isinstance(result, NominalRealArray)


def test_metrics_generator_compute_mean_return_no_crash(
    metrics_generator: MetricsGenerator,
    sample_engine_data: EngineData,
):
    """Verifies _compute_mean_return executes without errors."""
    generator = metrics_generator
    result = generator._compute_mean_return(sample_engine_data.returns)
    assert isinstance(result, NominalRealArray)


def test_metrics_generator_compute_volatility_no_crash(
    metrics_generator: MetricsGenerator,
    sample_engine_data: EngineData,
):
    """Verifies _compute_volatility executes without errors."""
    generator = metrics_generator
    result = generator._compute_volatility(sample_engine_data.returns)
    assert isinstance(result, NominalRealArray)


def test_metrics_generator_compute_max_drawdown_no_crash(
    metrics_generator: MetricsGenerator,
    sample_engine_data: EngineData,
):
    """Verifies _compute_max_drawdown executes without errors."""
    generator = metrics_generator
    result = generator._compute_max_drawdown(sample_engine_data.returns)
    assert isinstance(result, NominalRealArray)


def test_metrics_generator_compute_total_contributions_no_crash(
    metrics_generator: MetricsGenerator,
    sample_engine_data: EngineData,
):
    """Verifies _compute_total_contributions executes without errors."""
    generator = metrics_generator
    result = generator._compute_total_contributions(sample_engine_data.cashflows)
    assert isinstance(result, NominalRealArray)


def test_metrics_generator_compute_total_withdrawals_no_crash(
    metrics_generator: MetricsGenerator,
    sample_engine_data: EngineData,
):
    """Verifies _compute_total_withdrawals executes without errors."""
    generator = metrics_generator
    result = generator._compute_total_withdrawals(sample_engine_data.cashflows)
    assert isinstance(result, NominalRealArray)


def test_metrics_generator_compute_percentile_balances_no_crash(
    metrics_generator: MetricsGenerator,
    sample_engine_data: EngineData,
):
    """Verifies _compute_percentile_balances executes without errors."""
    generator = metrics_generator
    result = generator._compute_percentile_balances(sample_engine_data.balances)
    assert isinstance(result, NominalRealArray)


def test_metrics_generator_aggregate_data_no_crash(
    metrics_generator: MetricsGenerator,
    sample_engine_data: EngineData,
):
    """Verifies aggregate_data executes without errors."""
    generator = metrics_generator
    result = generator.aggregate_data(sample_engine_data)
    assert isinstance(result, EngineData)


def test_metrics_generator_generate_metrics_no_crash(
    metrics_generator: MetricsGenerator,
    sample_engine_data: EngineData,
):
    """Verifies generate_metrics executes without errors."""
    generator = metrics_generator
    result = generator.generate_metrics(sample_engine_data)
    assert isinstance(result, MetricsData)
