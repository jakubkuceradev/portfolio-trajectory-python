"""Support for generic types used in simulation."""

from dataclasses import dataclass
import numpy as np


@dataclass
class NominalRealArray:
    """Represents a nominal and a real (inflation-adjusted) array."""

    nominal: np.ndarray
    real: np.ndarray

    def __add__(self, other) -> "NominalRealArray":
        """Implement element-wise addition."""

        if isinstance(other, NominalRealArray):
            return NominalRealArray(
                self.nominal + other.nominal,
                self.real + other.real,
            )

        return NominalRealArray(
            self.nominal + other,
            self.real + other,
        )

    def __neg__(self) -> "NominalRealArray":
        """Implement member-wise negation."""
        return NominalRealArray(
            -self.nominal,
            -self.real,
        )

    def __mul__(self, other: "NominalRealArray") -> "NominalRealArray":
        """Implement element-wise multiplication."""
        if isinstance(other, NominalRealArray):
            return NominalRealArray(
                self.nominal * other.nominal,
                self.real * other.real,
            )

        return NominalRealArray(
            self.nominal * other,
            self.real * other,
        )

    def __true_div__(self, other) -> "NominalRealArray":
        """Implement element-wise division."""
        if isinstance(other, NominalRealArray):
            return NominalRealArray(
                self.nominal / other.nominal,
                self.real / other.real,
            )

        return NominalRealArray(
            self.nominal / other,
            self.real / other,
        )


@dataclass
class Parameters:
    """Holds simulation parameters such as the number of steps, paths and initial_balances."""

    num_steps: int
    num_paths: int
    initial_balances: NominalRealArray


@dataclass
class EngineData:
    """Simulation data used by the engine."""

    balances: NominalRealArray
    returns: NominalRealArray
    cashflows: NominalRealArray
    inflation_rates: np.ndarray
    cumulative_inflation: np.ndarray


@dataclass
class MetricsData:
    """Metrics data calculated from simulation data."""

    end_balance: NominalRealArray
    mean_return: NominalRealArray
    volatility: NominalRealArray
    max_drawdown: NominalRealArray
    total_contributions: NominalRealArray
    total_withdrawals: NominalRealArray


@dataclass
class PathsData:
    """Paths data derived from simulation data."""

    balances: NominalRealArray
    returns: NominalRealArray
    cashflows: NominalRealArray
    inflation: np.ndarray


@dataclass
class SimulationData:
    """Holds all relevant simulation data."""

    parameters: Parameters
    paths: PathsData
    metrics: MetricsData
