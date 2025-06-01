"""Support for simulating portfolio cash flow."""

from dataclasses import dataclass
import numpy as np
from portfolio_trajectory.types import EngineData, NominalRealArray


@dataclass
class CashFlowResults:
    """Definiton of results for cashflow classes."""

    nominal: np.ndarray
    real: np.ndarray


@dataclass
class CashFlowStrategy:
    """Base class for cash flow retrieval strategies."""

    def get_cashflow(
        self,
        data: EngineData,
        step: int,
    ) -> NominalRealArray:
        """Retrieve the cash flow for a simulation step as a tuple of real and nominal values."""
        raise NotImplementedError


@dataclass
class ZeroCashFlowStrategy(CashFlowStrategy):
    """Cash flow strategy that always returns zero."""

    def get_cashflow(
        self,
        data: EngineData,
        step: int,
    ):
        """Retrieve a zero cash flow."""
        return NominalRealArray(
            nominal=np.zeros(data.balances.nominal.shape[1], dtype=np.float64),
            real=np.zeros(data.balances.real.shape[1], dtype=np.float64),
        )


@dataclass
class FixedCashFlowStrategy(CashFlowStrategy):
    """Cash flow strategy with a fixed amount, adjustable for inflation."""

    amount: float

    def get_cashflow(
        self,
        data: EngineData,
        step: int,
    ) -> NominalRealArray:
        """Retrieve a fixed cash flow adjusted for cumulative inflation."""
        num_paths = data.balances.real.shape[1]
        real = self.amount * np.ones(num_paths, dtype=np.float64)
        nominal = real * data.cumulative_inflation[step]
        return NominalRealArray(nominal=nominal, real=real)
