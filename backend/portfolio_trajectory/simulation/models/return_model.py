"""Support for return models."""

from dataclasses import dataclass
from abc import ABC, abstractmethod
import numpy as np
from portfolio_trajectory.types import NominalRealArray


@dataclass
class ReturnModelResults:
    """Defines result format of return models."""

    returns: NominalRealArray
    inflation_rates: np.ndarray
    cumulative_inflation: np.ndarray


@dataclass(frozen=True)
class ReturnModel(ABC):
    """Base class for models that simulate portfolio returns in a Monte Carlo framework."""

    @abstractmethod
    def get_results(self, num_steps: int, num_paths: int) -> ReturnModelResults:
        """Computes and returns ReturnModelResults."""
        raise NotImplementedError

    @property
    @abstractmethod
    def num_assets(self) -> int:
        """Returns the number of assets of the return model"""
        raise NotImplementedError
