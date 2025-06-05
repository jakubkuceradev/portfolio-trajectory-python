"""Support for multi-asset portfolio rebalancing."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
import numpy as np
from portfolio_trajectory.types import EngineData, NominalRealArray


@dataclass
class Rebalancer(ABC):
    """Base class for portfolio rebalancing."""

    @abstractmethod
    def should_rebalance(self, data: EngineData, step: int) -> bool:
        """Checks whether a rebalance is in order according to internal logic."""
        raise NotImplementedError

    @abstractmethod
    def rebalance(self, data: EngineData, step: int) -> NominalRealArray:
        """Rebalances portfolio balances according to internal logic."""
        raise NotImplementedError

    @abstractmethod
    def distribute_cashflow(
        self, cashflow: NominalRealArray, data: EngineData, step: int
    ) -> NominalRealArray:
        """Distribute cashflow to get as close to the target distribution."""
        raise NotImplementedError

    @property
    @abstractmethod
    def num_assets(self):
        """Returns the number of assets expected by the rebalancer."""
        raise NotImplementedError


@dataclass
class PlaceholderRebalancer(Rebalancer):
    """Never rebalances and does nothing."""

    _num_assets: int | None = field(default=None)

    def should_rebalance(self, _data: EngineData, _step: int) -> bool:
        """Returns False."""
        return False

    def rebalance(self, data: EngineData, _step: int) -> NominalRealArray:
        """Does nothing."""
        return NominalRealArray(
            nominal=data.balances.nominal,
            real=data.balances.real,
        )

    def distribute_cashflow(
        self, cashflow: NominalRealArray, _data: EngineData, _step: int
    ) -> NominalRealArray:
        """Returns cashflow distribution that minimizes distance from target distribution."""
        nominal = np.full(
            (len(cashflow.nominal), self.num_assets),
            (1 / self.num_assets) * cashflow.nominal[:, np.newaxis],
        )
        real = (
            np.full((len(cashflow.real), self.num_assets), (1 / self.num_assets))
            * cashflow.real[:, np.newaxis]
        )
        return NominalRealArray(nominal, real)

    @property
    def num_assets(self):
        """Returns the number of assets expected by the rebalancer."""
        return self._num_assets


@dataclass
class FixedIntervalRebalancer(Rebalancer):
    """Rebalances a portfolio using fixed step interval and fixed weights."""

    step_interval: int
    weights: np.ndarray

    def should_rebalance(self, _data: EngineData, step: int) -> bool:
        """Uses current step and step interval to decide whether to rebalance."""
        return step % self.step_interval == 0

    def rebalance(self, data: EngineData, step: int) -> NominalRealArray:
        """Rebalances all asset balances to match fixed asset weights."""

        total_balances = NominalRealArray(
            np.sum(data.balances.nominal[step], axis=1),
            np.sum(data.balances.real[step], axis=1),  # sum(P, A)
        )
        rebalanced = NominalRealArray(
            nominal=self.weights * total_balances.nominal[:, np.newaxis],
            real=self.weights * total_balances.real[:, np.newaxis],  # (A,) * (P, 1)
        )
        return rebalanced  # (P, A)

    def distribute_cashflow(
        self, cashflow: NominalRealArray, data: EngineData, step: int
    ):
        "Use a simple heuristic to minimize distance from target distribution."
        new_balances = NominalRealArray(
            nominal=self._distribute_cashflow(cashflow.nominal, data.balances.nominal),
            real=self._distribute_cashflow(cashflow.real, data.balances.real),
        )
        return new_balances

    def _handle_deposits(
        self,
        cashflow: np.ndarray,
        balance: np.ndarray,
        deposit_mask: np.ndarray,
        new_total: np.ndarray,
    ) -> np.ndarray:
        """Helper to manage the distribution of deposits."""
        num_deposit_portfolios = np.sum(deposit_mask)
        if num_deposit_portfolios == 0:
            return np.zeros_like(balance[deposit_mask])

        deposit_cashflow = cashflow[deposit_mask]
        deposit_balance = balance[deposit_mask]
        deposit_target = (
            new_total[deposit_mask, np.newaxis] * self.weights[np.newaxis, :]
        )

        required_deposits = np.maximum(0, deposit_target - deposit_balance)
        sum_needed = np.sum(required_deposits, axis=1)

        proportions = np.full_like(required_deposits, self.weights[np.newaxis, :])
        needs_funding_mask = (
            sum_needed > 1e-9
        )  # Use a small epsilon for floating point comparison
        if np.any(needs_funding_mask):
            proportions[needs_funding_mask] = (
                required_deposits[needs_funding_mask]
                / sum_needed[needs_funding_mask, np.newaxis]
            )

        portfolio_deposits = deposit_cashflow[:, np.newaxis] * proportions
        return portfolio_deposits

    def _handle_withdrawals(
        self,
        cashflow: np.ndarray,
        balance: np.ndarray,
        withdrawal_mask: np.ndarray,
        new_total: np.ndarray,
    ) -> np.ndarray:
        """Helper to manage the distribution of withdrawals."""
        num_withdrawal_portfolios = np.sum(withdrawal_mask)
        if num_withdrawal_portfolios == 0:
            return np.zeros_like(balance[withdrawal_mask])

        withdrawal_cashflow_abs = -cashflow[withdrawal_mask]
        withdrawal_balance = balance[withdrawal_mask]
        withdrawal_target_b = (
            new_total[withdrawal_mask, np.newaxis] * self.weights[np.newaxis, :]
        )

        amount_over_target = np.maximum(0, withdrawal_balance - withdrawal_target_b)
        total_over_target = np.sum(amount_over_target, axis=1)

        withdrawal_proportions = np.full_like(
            amount_over_target, self.weights[np.newaxis, :]
        )
        can_fund_from_over_target_mask = total_over_target > 1e-9
        if np.any(can_fund_from_over_target_mask):
            withdrawal_proportions[can_fund_from_over_target_mask] = (
                amount_over_target[can_fund_from_over_target_mask]
                / total_over_target[can_fund_from_over_target_mask, np.newaxis]
            )

        desired_asset_withdrawals = (
            withdrawal_cashflow_abs[:, np.newaxis] * withdrawal_proportions
        )
        actual_asset_withdrawals = np.minimum(
            desired_asset_withdrawals, withdrawal_balance
        )
        return -actual_asset_withdrawals  # Withdrawals are negative transactions

    def _distribute_cashflow(
        self, cashflow: np.ndarray, balance: np.ndarray
    ) -> np.ndarray:
        """Distributes cashflow (deposits or withdrawals) across assets in portfolios."""
        actual_transactions = np.zeros_like(balance)

        previous_total = np.sum(balance, axis=1)  # (P,)
        new_total = previous_total + cashflow  # (P,)

        deposit_mask = cashflow > 0
        if np.any(deposit_mask):
            actual_transactions[deposit_mask] = self._handle_deposits(
                cashflow, balance, deposit_mask, new_total
            )

        withdrawal_mask = cashflow < 0
        if np.any(withdrawal_mask):
            actual_transactions[withdrawal_mask] = self._handle_withdrawals(
                cashflow, balance, withdrawal_mask, new_total
            )

        return actual_transactions

    @property
    def num_assets(self):
        """Returns the number of assets expected by the rebalancer."""
        return len(self.weights)
