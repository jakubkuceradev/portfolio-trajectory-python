"""Support for Bootstrap return models."""

from math import ceil
from dataclasses import dataclass, field
import numpy as np
from portfolio_trajectory.validation import (
    validate_attribute_types,
    validate_attribute_lengths,
)
from .return_model import ReturnModel, ReturnModelResults


@dataclass(frozen=True)
class BootstrapReturnModel(ReturnModel):
    """Simulates returns using a block bootstrap method."""

    historical_returns: np.ndarray  # (H, A*)
    historical_inflation: np.ndarray  # (H)
    block_size: int
    circular: bool = field(default=True)
    rng: np.random.Generator = field(default_factory=np.random.default_rng)

    def __post_init__(self):
        """Validate initialization input parameters."""

        validate_attribute_types(
            self,
            {
                "rng": np.random.Generator,
                "historical_returns": np.ndarray,
                "historical_inflation": np.ndarray,
            },
        )

    def get_results(self, num_steps: int, num_paths: int) -> ReturnModelResults:
        """Compute and return ReturnModelResults using a block bootstrap method."""

        if num_steps <= 0:
            raise ValueError(f"Expected 'num_steps' value {num_steps} to be positive")

        if num_paths < 2:
            raise ValueError(
                f"Expected 'num_paths' value {num_paths} to be greater than 1"
            )

        indices = self._compute_random_indices(num_steps, num_paths)
        nominal_returns = self._compute_nominal_returns(indices)
        inflation_rates = self._compute_inflation_rates(indices)
        real_returns = self._compute_real_returns(nominal_returns, inflation_rates)
        cumulative_inflation = self._compute_cumulative_inflation(inflation_rates)

        return ReturnModelResults(
            nominal_returns=nominal_returns,
            real_returns=real_returns,
            inflation_rates=inflation_rates,
            cumulative_inflation=cumulative_inflation,
        )

    def _compute_random_indices(self, num_steps: int, num_paths: int) -> np.ndarray:
        """Compute and return random bootstrap indices based on block sampling."""
        num_blocks = ceil(num_steps / self.block_size)
        block_starts = self.rng.integers(
            0,
            len(self.historical_returns)
            - (self.block_size - 1 if not self.circular else 0),
            (num_blocks, num_paths),
        )  # (B, P)
        blocks = np.arange(num_steps) // self.block_size  # (S)
        offsets = np.arange(num_steps) % self.block_size  # (S)
        indices = block_starts[blocks]  # (B, P)[(S,)] -> (S, P)
        indices = indices + offsets[:, np.newaxis]  # (S, P) + (S, 1) -> (S, P)
        if self.circular:
            indices = indices % len(self.historical_returns)
        return indices  # (S, P)

    def _compute_nominal_returns(self, indices: np.ndarray) -> np.ndarray:
        """Compute and return bootstrapped nominal returns as differences."""
        nominal_returns = self.historical_returns[indices]  # (H, A*)[(S, P)]
        return nominal_returns  # (S, P, A*)

    def _compute_real_returns(
        self, nominal_returns: np.ndarray, inflation_rates: np.ndarray
    ) -> np.ndarray:
        """Compute and return bootstrapped real returns as differences."""
        # (S, P, A*) / (S, P)
        real_returns = (1 + nominal_returns) / (1 + inflation_rates) - 1
        return real_returns  # (S, P, A*)

    def _compute_inflation_rates(self, indices: np.ndarray) -> np.ndarray:
        """Compute and return bootstrapped inflation rates."""
        inflation_rate = self.historical_inflation[indices]  # (S,)[(S, P)]
        return inflation_rate  # (S, P)

    def _compute_cumulative_inflation(self, inflation_rates: np.ndarray) -> np.ndarray:
        """Compute and return the cumulative inflation factors as multiples."""
        cumulative_inflation = np.cumprod(
            1 + inflation_rates, axis=0
        )  # cumprod((S, P))
        return cumulative_inflation  # (S, P)


@dataclass(frozen=True)
class MultiAssetBootstrapReturnModel(BootstrapReturnModel):
    """Simulates returns using a block bootstrap method."""

    def __post_init__(self):
        """Validate initialization input parameters."""

        super().__post_init__()

        validate_attribute_lengths(self, ["historical_inflation", "historical_returns"])

        if self.historical_inflation.ndim != 1:
            raise ValueError(
                f"Expected 'historical_inflation' dimension "
                f"{self.historical_inflation.ndim} to be 1"
            )

        if self.block_size < 1:
            raise ValueError(
                f"Expected 'block_size' {self.block_size} to be a positive integer"
            )

        if self.block_size > len(self.historical_returns):
            raise ValueError(
                f"Expected 'block_size' {self.block_size} to not be greater "
                f"than 'historical_returns' length {len(self.historical_returns)}"
            )

    def _compute_real_returns(
        self, nominal_returns: np.ndarray, inflation_rates: np.ndarray
    ) -> np.ndarray:
        """Compute and return bootstrapped real returns as differences."""
        real_returns = (1 + nominal_returns) / (
            1 + inflation_rates[:, :, np.newaxis]
        ) - 1  # (S, P, A*) / (S, P, 1)
        return real_returns  # (S, P, A*)
