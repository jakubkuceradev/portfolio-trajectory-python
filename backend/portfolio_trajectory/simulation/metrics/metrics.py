"""Support for simulation metrics calculation."""

from dataclasses import dataclass, field
import numpy as np
from portfolio_trajectory.types import (
    NominalRealArray,
    EngineData,
    MetricsData,
)


@dataclass
class MetricsGenerator:
    """Generates structured output for Simulation data, including metrics and percentile paths."""

    percentiles: np.ndarray = field(
        default_factory=lambda: np.array([10, 25, 50, 75, 90])
    )

    def _compute_path_indices(self, values: np.ndarray) -> list[int]:
        """Calculates percentiles for given values and returns indices of example paths."""
        target_percentiles = np.percentile(values, self.percentiles)
        diffs = np.abs(values - target_percentiles[:, np.newaxis])
        min_diffs = np.min(diffs, axis=1)
        mask = np.isclose(diffs, min_diffs[:, np.newaxis])
        candidates_list = [
            np.nonzero(mask[path_index, :])[0]
            for path_index in range(len(target_percentiles))
        ]
        rng = np.random.default_rng()
        path_indices = [int(rng.choice(candidates)) for candidates in candidates_list]

        return path_indices

    def _compute_end_balance(self, balances: NominalRealArray) -> NominalRealArray:
        """Compute ending balances."""
        nominal_end = balances.nominal[-1, :]
        real_end = balances.real[-1, :]
        return NominalRealArray(
            nominal=nominal_end,
            real=real_end,
        )

    def _compute_mean_return(self, returns: NominalRealArray) -> NominalRealArray:
        """Compute annualized mean returns."""
        annualized_nominal_mean = (1 + np.mean(returns.nominal, axis=0)) ** 12 - 1
        annualized_real_mean = (1 + np.mean(returns.real, axis=0)) ** 12 - 1
        return NominalRealArray(
            nominal=annualized_nominal_mean,
            real=annualized_real_mean,
        )

    def _compute_volatility(self, returns: NominalRealArray) -> NominalRealArray:
        """Compute annualized volatility."""
        annualized_nominal_vol = np.std(returns.nominal, axis=0, ddof=1) * np.sqrt(12)
        annualized_real_vol = np.std(returns.real, axis=0, ddof=1) * np.sqrt(12)
        return NominalRealArray(
            nominal=annualized_nominal_vol,
            real=annualized_real_vol,
        )

    def _compute_max_drawdown(self, returns: NominalRealArray) -> NominalRealArray:
        """Compute maximum drawdown."""
        cumulative_nominal = np.cumprod(1 + returns.nominal, axis=0)
        cumulative_real = np.cumprod(1 + returns.real, axis=0)
        nominal_peaks = np.maximum.accumulate(cumulative_nominal, axis=0)
        real_peaks = np.maximum.accumulate(cumulative_real, axis=0)
        nominal_drawdowns = (nominal_peaks - cumulative_nominal) / nominal_peaks
        real_drawdowns = (real_peaks - cumulative_real) / real_peaks
        max_nominal_dd = np.max(nominal_drawdowns, axis=0)
        max_real_dd = np.max(real_drawdowns, axis=0)
        return NominalRealArray(
            nominal=max_nominal_dd,
            real=max_real_dd,
        )

    def _compute_total_contributions(
        self, cashflows: NominalRealArray
    ) -> NominalRealArray:
        """Compute total contributions."""
        nominal_contributions = np.where(cashflows.nominal > 0, cashflows.nominal, 0)
        real_contributions = np.where(cashflows.real > 0, cashflows.real, 0)
        annualized_nominal_contributions = np.sum(nominal_contributions, axis=0)
        annualized_real_contributions = np.sum(real_contributions, axis=0)
        return NominalRealArray(
            nominal=annualized_nominal_contributions,
            real=annualized_real_contributions,
        )

    def _compute_total_withdrawals(
        self, cashflows: NominalRealArray
    ) -> NominalRealArray:
        """Compute annualized withdrawals."""
        nominal_withdrawals = np.where(cashflows.nominal < 0, -cashflows.nominal, 0)
        real_withdrawals = np.where(cashflows.real < 0, -cashflows.real, 0)
        annualized_nominal_withdrawals = np.sum(nominal_withdrawals, axis=0)
        annualized_real_withdrawals = np.sum(real_withdrawals, axis=0)
        return NominalRealArray(
            nominal=annualized_nominal_withdrawals,
            real=annualized_real_withdrawals,
        )

    def _compute_percentile_balances(
        self, balances: NominalRealArray
    ) -> NominalRealArray:
        """Compute percentile values of balance paths at each time step."""
        nominal_percentile_paths = np.percentile(
            balances.nominal, self.percentiles, axis=1
        )
        real_percentile_paths = np.percentile(balances.real, self.percentiles, axis=1)
        return NominalRealArray(
            nominal=nominal_percentile_paths,
            real=real_percentile_paths,
        )

    def aggregate_data(self, data: EngineData) -> EngineData:
        """Aggregate multi-asset EngineData."""
        nominal_balances = np.sum(data.balances.nominal, axis=2)  # (S, P)
        real_balances = np.sum(data.balances.real, axis=2)  # (S, P)
        nominal_returns = np.sum(
            data.balances.nominal[1:]
            / nominal_balances[1:, :, np.newaxis]
            * data.returns.nominal,
            axis=2,
        )
        real_returns = np.sum(
            data.balances.real[1:]
            / real_balances[1:, :, np.newaxis]
            * data.returns.real,
            axis=2,
        )
        nominal_cashflows = np.sum(data.cashflows.nominal, axis=2)
        real_cashflows = np.sum(data.cashflows.real, axis=2)
        return EngineData(
            balances=NominalRealArray(nominal_balances, real_balances),
            returns=NominalRealArray(nominal_returns, real_returns),
            cashflows=NominalRealArray(nominal_cashflows, real_cashflows),
            inflation_rates=data.inflation_rates,
            cumulative_inflation=data.cumulative_inflation,
        )

    def generate_metrics(self, data: EngineData) -> MetricsData:
        """Compute all metrics and paths, generating simulation output with filtered paths."""
        end_balance = self._compute_end_balance(data.balances)
        mean_return = self._compute_mean_return(data.returns)
        volatility = self._compute_volatility(data.returns)
        max_drawdown = self._compute_max_drawdown(data.returns)
        total_contributions = self._compute_total_contributions(data.cashflows)
        total_withdrawals = self._compute_total_withdrawals(data.cashflows)
        return MetricsData(
            end_balance=end_balance,
            mean_return=mean_return,
            volatility=volatility,
            max_drawdown=max_drawdown,
            total_contributions=total_contributions,
            total_withdrawals=total_withdrawals,
        )
