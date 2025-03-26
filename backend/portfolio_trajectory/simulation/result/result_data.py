"""Support for Results processing."""

import numpy as np
from dataclasses import dataclass


# Data structures for internal results storage.


@dataclass
class ResultArray:
    """Represents arrays of nominal and real values."""

    nominal: np.ndarray
    real: np.ndarray


@dataclass
class ResultValue:
    """Represents a pair of nominal and real single values."""

    nominal: float
    real: float


@dataclass
class ResultPaths:
    """Holds collections of balance and return path data."""

    balances: ResultArray
    returns: ResultArray


@dataclass
class ResultParameters:
    """Holds simulation parameters such as the number of steps, paths and initial_balances."""

    num_steps: int
    num_paths: int
    initial_balances: np.ndarray


@dataclass
class ResultMetrics:
    """Contains various metric collections computed from the paths."""

    percentile_balances: dict[int, ResultArray]
    end_balance: dict[int, ResultValue]
    mean_return: dict[int, ResultValue]
    volatility: dict[int, ResultValue]
    max_drawdown: dict[int, ResultValue]
    contributions: dict[int, ResultValue]
    withdrawals: dict[int, ResultValue]


@dataclass
class ResultData:
    """Represents the complete dataset including parameters, paths, and metrics."""

    parameters: ResultParameters
    paths: ResultPaths
    metrics: ResultMetrics
