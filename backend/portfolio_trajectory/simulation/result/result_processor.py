"""Support for result processing."""

from dataclasses import dataclass, field
import numpy as np
from . import (
    ResultData,
    ResultPaths,
    ResultParameters,
    ResultMetrics,
    ResultArray,
    ResultValue,
)


@dataclass
class ResultProcessor:
    """Generates or combines structured simulation outpupt."""

    percentiles: list[int] = field(default_factory=lambda: [10, 25, 50, 75, 90])
    metrics: ResultMetrics = field(init=False)

    def compute_metrics(
        self,
        balances: ResultArray,
        returns: ResultArray,
        cash_flows: ResultArray,
    ) -> ResultMetrics:
        """Compute all simulation metrics with their percentiles."""

        end_balance = self._compute_end_balance(balances)
        mean_return = self._compute_mean(returns)
        volatility = self._compute_volatility(returns)
        max_drawdown = self._compute_max_drawdown(returns)
        contributions = self._compute_contributions(cash_flows)
        withdrawals = self._compute_withdrawals(cash_flows)
        percentile_balances = self._compute_percentile_balances(balances)

        metrics = ResultMetrics(
            percentile_balances=percentile_balances,
            end_balance=end_balance,
            mean_return=mean_return,
            volatility=volatility,
            max_drawdown=max_drawdown,
            contributions=contributions,
            withdrawals=withdrawals,
        )

        return metrics

    def _compute_end_balance(self, balances: ResultArray) -> dict[int, ResultValue]:
        """Compute ending balance percentiles."""

        real_end = balances.real[-1]
        nominal_end = balances.nominal[-1]

        nominal_percentiles = np.percentile(nominal_end, self.percentiles)
        real_percentiles = np.percentile(real_end, self.percentiles)

        output = {
            q: ResultValue(nominal=nominal, real=real)
            for nominal, real, q in zip(
                nominal_percentiles, real_percentiles, self.percentiles
            )
        }

        return output

    def _compute_mean(self, returns: ResultArray) -> dict[int, ResultValue]:
        """Compute annualized mean return percentiles."""

        annualized_nominal_mean = (1 + np.mean(returns.nominal, axis=0)) ** 12 - 1
        annualized_real_mean = (1 + np.mean(returns.real, axis=0)) ** 12 - 1

        nominal_percentiles = np.percentile(annualized_nominal_mean, self.percentiles)
        real_percentiles = np.percentile(annualized_real_mean, self.percentiles)

        output = {
            q: ResultValue(nominal=nominal, real=real)
            for nominal, real, q in zip(
                nominal_percentiles, real_percentiles, self.percentiles
            )
        }

        return output

    def _compute_volatility(self, returns: ResultArray) -> dict[int, ResultValue]:
        """Compute annualized volatility percentiles."""

        annualized_nominal_volatility = np.std(
            returns.nominal, axis=0, ddof=1
        ) * np.sqrt(12)
        annualized_real_volatility = np.std(returns.real, axis=0, ddof=1) * np.sqrt(12)

        nominal_percentiles = np.percentile(
            annualized_nominal_volatility, self.percentiles
        )
        real_percentiles = np.percentile(annualized_real_volatility, self.percentiles)

        output = {
            q: ResultValue(nominal=nominal, real=real)
            for nominal, real, q in zip(
                nominal_percentiles, real_percentiles, self.percentiles
            )
        }

        return output

    def _compute_max_drawdown(self, returns: ResultArray) -> dict[int, ResultValue]:
        """Compute maximum drawdown percentiles."""

        cumulative_nominal = np.cumprod(1 + returns.nominal, axis=0)
        cumulative_real = np.cumprod(1 + returns.real, axis=0)
        nominal_peaks = np.maximum.accumulate(cumulative_nominal, axis=0)
        real_peaks = np.maximum.accumulate(cumulative_real, axis=0)
        nominal_drawdowns = (nominal_peaks - cumulative_nominal) / nominal_peaks
        real_drawdowns = (real_peaks - cumulative_real) / real_peaks

        max_nominal_dd = np.max(nominal_drawdowns, axis=0)
        max_real_dd = np.max(real_drawdowns, axis=0)

        nominal_percentiles = np.percentile(max_nominal_dd, self.percentiles)
        real_percentiles = np.percentile(max_real_dd, self.percentiles)

        output = {
            q: ResultValue(nominal=nominal, real=real)
            for nominal, real, q in zip(
                nominal_percentiles, real_percentiles, self.percentiles
            )
        }

        return output

    def _compute_contributions(self, cash_flows: ResultArray) -> dict[int, ResultValue]:
        """Compute contribution sum percentiles."""

        nominal_contributions = np.where(cash_flows.nominal > 0, cash_flows.nominal, 0)
        real_contributions = np.where(cash_flows.real > 0, cash_flows.real, 0)
        nominal_contributions_sum = np.sum(nominal_contributions, axis=0)
        real_contributions_sum = np.sum(real_contributions, axis=0)

        nominal_percentiles = np.percentile(nominal_contributions_sum, self.percentiles)
        real_percentiles = np.percentile(real_contributions_sum, self.percentiles)

        output = {
            q: ResultValue(nominal=nominal, real=real)
            for nominal, real, q in zip(
                nominal_percentiles, real_percentiles, self.percentiles
            )
        }

        return output

    def _compute_withdrawals(self, cash_flows: ResultArray) -> dict[int, ResultValue]:
        """Compute withdrawal sum percentiles."""

        nominal_withdrawals = np.where(cash_flows.nominal < 0, -cash_flows.nominal, 0)
        real_withdrawals = np.where(cash_flows.real < 0, -cash_flows.real, 0)
        nominal_withdrawals_sum = np.sum(nominal_withdrawals, axis=0)
        real_withdrawals_sum = np.sum(real_withdrawals, axis=0)

        nominal_percentiles = np.percentile(nominal_withdrawals_sum, self.percentiles)
        real_percentiles = np.percentile(real_withdrawals_sum, self.percentiles)

        output = {
            q: ResultValue(nominal=nominal, real=real)
            for nominal, real, q in zip(
                nominal_percentiles, real_percentiles, self.percentiles
            )
        }

        return output

    def _compute_percentile_balances(
        self, balances: ResultArray
    ) -> dict[int, ResultArray]:
        """Compute percentile values of balance paths at each time step."""

        nominal_percentile_paths = np.percentile(
            balances.nominal, self.percentiles, axis=1
        )
        real_percentile_paths = np.percentile(balances.real, self.percentiles, axis=1)

        output = {
            q: ResultArray(nominal=nominal, real=real)
            for nominal, real, q in zip(
                nominal_percentile_paths, real_percentile_paths, self.percentiles
            )
        }

        return output
