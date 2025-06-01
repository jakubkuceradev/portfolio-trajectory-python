"""Support for the simulation engine."""

from dataclasses import dataclass
import numpy as np
from portfolio_trajectory.simulation.models import (
    ReturnModel,
)
from portfolio_trajectory.simulation.rebalancer import Rebalancer
from portfolio_trajectory.simulation.cashflow import (
    CashFlowStrategy,
)
from portfolio_trajectory.types import Parameters, EngineData, NominalRealArray


@dataclass(frozen=True)
class Engine:
    """Engine for the financial simulation."""

    return_model: ReturnModel
    rebalancer: Rebalancer
    cashflow_strategy: CashFlowStrategy

    def simulate(self, parameters: Parameters) -> EngineData:
        """Runs the financial simulation with specified Parameters."""

        # Get return results from ReturnModel
        return_results = self.return_model.get_results(
            parameters.num_steps, parameters.num_paths
        )

        # Initialize internal engine data
        data = EngineData(
            balances=NominalRealArray(
                nominal=np.zeros(
                    (
                        parameters.num_steps + 1,
                        parameters.num_paths,
                        self.return_model.num_assets,
                    )
                ),
                real=np.zeros(
                    (
                        parameters.num_steps + 1,
                        parameters.num_paths,
                        self.return_model.num_assets,
                    )
                ),
            ),
            returns=return_results.returns,
            inflation_rates=return_results.inflation_rates,
            cumulative_inflation=return_results.cumulative_inflation,
            cashflows=NominalRealArray(
                nominal=np.zeros(
                    (
                        parameters.num_steps,
                        parameters.num_paths,
                        self.return_model.num_assets,
                    )
                ),
                real=np.zeros(
                    (
                        parameters.num_steps,
                        parameters.num_paths,
                        self.return_model.num_assets,
                    )
                ),
            ),
        )

        # Set initial balances
        distributed_balances = self.rebalancer.distribute_cashflow(
            parameters.initial_balances, data, 0
        )
        data.balances.nominal[0] = distributed_balances.nominal
        data.balances.real[0] = distributed_balances.real

        for step in range(parameters.num_steps):
            # Apply growth
            data.balances.nominal[step + 1] = data.balances.nominal[step] * (
                1 + data.returns.nominal[step]
            )
            data.balances.real[step + 1] = data.balances.real[step] * (
                1 + data.returns.real[step]
            )
            # Add cashflow
            cashflow = self.cashflow_strategy.get_cashflow(data, step)
            # Distribute cashflow
            allocations = self.rebalancer.distribute_cashflow(cashflow, data, step)
            data.cashflows.nominal[step] = allocations.nominal
            data.cashflows.real[step] = allocations.real
            data.balances.nominal[step + 1] += allocations.nominal
            data.balances.real[step + 1] += allocations.real
            # Rebalance if needed
            if self.rebalancer.should_rebalance(data, step):
                rebalanced_balances = self.rebalancer.rebalance(data, step)
                data.balances.nominal[step + 1] = rebalanced_balances.nominal
                data.balances.real[step + 1] = rebalanced_balances.real

        return data
