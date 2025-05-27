"""Support for multi-asset portfolio rebalancing."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
import numpy as np
from portfolio_trajectory.validation import (
    validate_attribute_types,
    validate_two_ndarray_shapes,
)


@dataclass
class Rebalancer(ABC):
    """Base class for portfolio rebalancing."""

    @abstractmethod
    def should_rebalance(self, balances: np.ndarray, step: int) -> bool:
        """Checks whether a rebalance is in order according to internal logic."""
        raise NotImplementedError

    @abstractmethod
    def rebalance(self, balances: np.ndarray, step: int) -> np.ndarray:
        """Rebalances portfolio balances according to internal logic."""
        raise NotImplementedError

    @property
    def num_assets(self):
        """returns the number of assets of the return model."""
        raise NotImplementedError


@dataclass
class PlaceholderRebalancer(Rebalancer):
    """Never rebalances and does nothing."""

    _num_assets: int | None = field(default=None)

    def should_rebalance(self, balances: np.ndarray, step: int) -> bool:
        """Returns False."""
        return False

    def rebalance(self, balances: np.ndarray, step: int) -> np.ndarray:
        """Does nothing."""
        return balances

    @property
    def num_assets(self):
        return self._num_assets


@dataclass
class FixedIntervalRebalancer(Rebalancer):
    """Rebalances a portfolio using fixed step interval and fixed weights."""

    step_interval: int
    weights: np.ndarray

    def __post_init__(self):
        """Validate initialization input parameters."""
        validate_attribute_types(self, {"step_interval": int, "weights": np.ndarray})

    def should_rebalance(self, balances: np.ndarray, step: int) -> bool:
        """Uses current step and step interval to decide whether to rebalance."""
        return step % self.step_interval == 0

    def rebalance(self, balances: np.ndarray, step: int) -> np.ndarray:
        """Rebalances all asset balances to match fixed asset weights."""

        validate_two_ndarray_shapes(
            "balance_assets", balances[0], "weights", self.weights
        )

        total_balances = np.sum(balances, axis=1)  # sum(P, A)
        rebalanced_balances = (
            self.weights * total_balances[:, np.newaxis]
        )  # (A,) * (P, 1)

        return rebalanced_balances  # (P, A)

    @property
    def num_assets(self):
        return len(self.weights)
