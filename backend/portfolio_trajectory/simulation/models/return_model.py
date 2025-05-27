"""Support for return models."""

from dataclasses import dataclass
from abc import ABC, abstractmethod
import numpy as np

from portfolio_trajectory.validation import (
    validate_attribute_types,
    validate_attribute_lengths,
    validate_attribute_shapes,
)


@dataclass
class ReturnModelResults:
    """Defines result format of return models."""

    nominal_returns: np.ndarray
    real_returns: np.ndarray
    inflation_rates: np.ndarray
    cumulative_inflation: np.ndarray

    def __post_init__(self):
        """Validate attribute types and shapes."""

        validate_attribute_types(
            self,
            {
                "nominal_returns": np.ndarray,
                "real_returns": np.ndarray,
                "inflation_rates": np.ndarray,
                "cumulative_inflation": np.ndarray,
            },
        )

        validate_attribute_lengths(
            self,
            [
                "nominal_returns",
                "real_returns",
                "inflation_rates",
                "cumulative_inflation",
            ],
        )

        validate_attribute_shapes(self, ["nominal_returns", "real_returns"])
        validate_attribute_shapes(self, ["inflation_rates", "cumulative_inflation"])


@dataclass(frozen=True)
class ReturnModel(ABC):
    """Base class for models that simulate portfolio returns in a Monte Carlo framework."""

    @abstractmethod
    def get_results(self, num_steps: int, num_paths: int) -> ReturnModelResults:
        """Computes and returns ReturnModelResults."""
        raise NotImplementedError
