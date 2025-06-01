"""Support for Responses processing."""

from dataclasses import dataclass


@dataclass
class ResponseArray:
    """Represents arrays of nominal and real values."""

    nominal: list[float]
    real: list[float]


@dataclass
class ResponseMetric:
    """Represents a pair of nominal and real values and an example path id."""

    nominal: float
    real: float
    path_id: int


@dataclass
class ResponsePath:
    """Holds data for a single simulated path."""

    path_id: int
    balances: ResponseArray
    returns: ResponseArray
    cashflows: ResponseArray
    inflation: list[float]


@dataclass
class ResponsePercentilePaths:
    """Holds smoothed-out paths data for a given percentile."""

    percentile: float
    balances: ResponseArray
    returns: ResponseArray
    cashflows: ResponseArray
    inflation: list[float]


@dataclass
class ResponseParameters:
    """Holds simulation parameters such as the number of steps, paths and initial_balances."""

    num_steps: int
    num_paths: int
    initial_balances: ResponseArray


@dataclass
class ResponsePercentileMetric:
    """Holds various percentile metric data computed from the paths."""

    percentile: float
    end_balance: ResponseMetric
    mean_return: ResponseMetric
    volatility: ResponseMetric
    max_drawdown: ResponseMetric
    total_contributions: ResponseMetric
    total_withdrawals: ResponseMetric


@dataclass
class ResponseData:
    """Represents the complete dataset including parameters, paths, and metrics."""

    parameters: ResponseParameters
    paths: dict[int, ResponsePath]
    percentile_paths: list[ResponsePercentilePaths]
    metrics: list[ResponsePercentileMetric]
