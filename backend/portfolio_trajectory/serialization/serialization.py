"""Support for serialization of simulation data into API responses."""

from typing import cast
import numpy as np
from portfolio_trajectory.types import (
    ResponseArray,
    ResponseMetric,
    ResponsePath,
    ResponsePercentilePaths,
    ResponseParameters,
    ResponsePercentileMetric,
    ResponseData,
)
from portfolio_trajectory.types import (
    NominalRealArray,
    SimulationData,
)


def compute_path_indices(values: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """Calculates example path indices for given values and targets."""
    diffs = np.abs(values - targets[:, np.newaxis])
    min_diffs = np.min(diffs, axis=1)
    mask = np.isclose(diffs, min_diffs[:, np.newaxis])
    candidates_list = [
        np.nonzero(mask[path_index, :])[0] for path_index in range(len(targets))
    ]
    rng = np.random.default_rng()
    path_indices = np.array(
        [int(rng.choice(candidates)) for candidates in candidates_list]
    )
    return path_indices


def serialize_to_response(
    simulation: SimulationData, percentiles: np.ndarray
) -> ResponseData:
    """Serializes simulation data into an API response."""

    parameters = ResponseParameters(
        num_steps=simulation.parameters.num_steps,
        num_paths=simulation.parameters.num_paths,
        initial_balances=ResponseArray(
            nominal=cast(
                list[float], simulation.parameters.initial_balances.nominal.tolist()
            ),
            real=cast(
                list[float], simulation.parameters.initial_balances.real.tolist()
            ),
        ),
    )

    percentile_metrics_calculated = {
        "end_balance": NominalRealArray(
            nominal=np.percentile(simulation.metrics.end_balance.nominal, percentiles),
            real=np.percentile(simulation.metrics.end_balance.real, percentiles),
        ),
        "mean_return": NominalRealArray(
            nominal=np.percentile(simulation.metrics.mean_return.nominal, percentiles),
            real=np.percentile(simulation.metrics.mean_return.real, percentiles),
        ),
        "volatility": NominalRealArray(
            nominal=np.percentile(simulation.metrics.volatility.nominal, percentiles),
            real=np.percentile(simulation.metrics.volatility.real, percentiles),
        ),
        "max_drawdown": NominalRealArray(
            nominal=np.percentile(simulation.metrics.max_drawdown.nominal, percentiles),
            real=np.percentile(simulation.metrics.max_drawdown.real, percentiles),
        ),
        "total_contributions": NominalRealArray(
            nominal=np.percentile(
                simulation.metrics.total_contributions.nominal, percentiles
            ),
            real=np.percentile(
                simulation.metrics.total_contributions.real, percentiles
            ),
        ),
        "total_withdrawals": NominalRealArray(
            nominal=np.percentile(
                simulation.metrics.total_withdrawals.nominal, percentiles
            ),
            real=np.percentile(simulation.metrics.total_withdrawals.real, percentiles),
        ),
    }

    path_indices_for_metrics = {
        "end_balance": compute_path_indices(
            simulation.metrics.end_balance.real,
            percentile_metrics_calculated["end_balance"].real,
        ),
        "mean_return": compute_path_indices(
            simulation.metrics.mean_return.real,
            percentile_metrics_calculated["mean_return"].real,
        ),
        "volatility": compute_path_indices(
            simulation.metrics.volatility.real,
            percentile_metrics_calculated["volatility"].real,
        ),
        "max_drawdown": compute_path_indices(
            simulation.metrics.max_drawdown.real,
            percentile_metrics_calculated["max_drawdown"].real,
        ),
        "total_contributions": compute_path_indices(
            simulation.metrics.total_contributions.real,
            percentile_metrics_calculated["total_contributions"].real,
        ),
        "total_withdrawals": compute_path_indices(
            simulation.metrics.total_withdrawals.real,
            percentile_metrics_calculated["total_withdrawals"].real,
        ),
    }

    response_metrics_list = [
        ResponsePercentileMetric(
            percentile=float(percentile_value),
            end_balance=ResponseMetric(
                nominal=float(
                    percentile_metrics_calculated["end_balance"].nominal[index]
                ),
                real=float(percentile_metrics_calculated["end_balance"].real[index]),
                path_id=int(path_indices_for_metrics["end_balance"][index]),
            ),
            mean_return=ResponseMetric(
                nominal=float(
                    percentile_metrics_calculated["mean_return"].nominal[index]
                ),
                real=float(percentile_metrics_calculated["mean_return"].real[index]),
                path_id=int(path_indices_for_metrics["mean_return"][index]),
            ),
            volatility=ResponseMetric(
                nominal=float(
                    percentile_metrics_calculated["volatility"].nominal[index]
                ),
                real=float(percentile_metrics_calculated["volatility"].real[index]),
                path_id=int(path_indices_for_metrics["volatility"][index]),
            ),
            max_drawdown=ResponseMetric(
                nominal=float(
                    percentile_metrics_calculated["max_drawdown"].nominal[index]
                ),
                real=float(percentile_metrics_calculated["max_drawdown"].real[index]),
                path_id=int(path_indices_for_metrics["max_drawdown"][index]),
            ),
            total_contributions=ResponseMetric(
                nominal=float(
                    percentile_metrics_calculated["total_contributions"].nominal[index]
                ),
                real=float(
                    percentile_metrics_calculated["total_contributions"].real[index]
                ),
                path_id=int(path_indices_for_metrics["total_contributions"][index]),
            ),
            total_withdrawals=ResponseMetric(
                nominal=float(
                    percentile_metrics_calculated["total_withdrawals"].nominal[index]
                ),
                real=float(
                    percentile_metrics_calculated["total_withdrawals"].real[index]
                ),
                path_id=int(path_indices_for_metrics["total_withdrawals"][index]),
            ),
        )
        for index, percentile_value in enumerate(percentiles)
    ]

    unique_path_ids: set[int] = set()
    for metric_entry in response_metrics_list:
        unique_path_ids.add(metric_entry.end_balance.path_id)
        unique_path_ids.add(metric_entry.mean_return.path_id)
        unique_path_ids.add(metric_entry.volatility.path_id)
        unique_path_ids.add(metric_entry.max_drawdown.path_id)
        unique_path_ids.add(metric_entry.total_contributions.path_id)
        unique_path_ids.add(metric_entry.total_withdrawals.path_id)

    response_paths_dict: dict[int, ResponsePath] = {}
    for path_id in unique_path_ids:
        response_paths_dict[path_id] = ResponsePath(
            path_id=path_id,
            balances=ResponseArray(
                nominal=cast(
                    list[float],
                    simulation.paths.balances.nominal[:, path_id].tolist(),
                ),
                real=cast(
                    list[float], simulation.paths.balances.real[:, path_id].tolist()
                ),
            ),
            returns=ResponseArray(
                nominal=cast(
                    list[float],
                    simulation.paths.returns.nominal[:, path_id].tolist(),
                ),
                real=cast(
                    list[float], simulation.paths.returns.real[:, path_id].tolist()
                ),
            ),
            cashflows=ResponseArray(
                nominal=cast(
                    list[float],
                    simulation.paths.cashflows.nominal[:, path_id].tolist(),
                ),
                real=cast(
                    list[float],
                    simulation.paths.cashflows.real[:, path_id].tolist(),
                ),
            ),
            inflation=cast(
                list[float], simulation.paths.inflation[:, path_id].tolist()
            ),
        )

    percentile_paths_calculated = {
        "balances": NominalRealArray(
            nominal=np.percentile(
                simulation.paths.balances.nominal, percentiles, axis=1
            ),
            real=np.percentile(simulation.paths.balances.real, percentiles, axis=1),
        ),
        "returns": NominalRealArray(
            nominal=np.percentile(
                simulation.paths.returns.nominal, percentiles, axis=1
            ),
            real=np.percentile(simulation.paths.returns.real, percentiles, axis=1),
        ),
        "cashflows": NominalRealArray(
            nominal=np.percentile(
                simulation.paths.cashflows.nominal, percentiles, axis=1
            ),
            real=np.percentile(simulation.paths.cashflows.real, percentiles, axis=1),
        ),
        "inflation": np.percentile(simulation.paths.inflation, percentiles, axis=1),
    }

    response_percentile_paths = [
        ResponsePercentilePaths(
            percentile=percentile,
            balances=ResponseArray(
                nominal=percentile_paths_calculated["balances"].nominal[index],
                real=percentile_paths_calculated["balances"].real[index],
            ),
            returns=ResponseArray(
                nominal=percentile_paths_calculated["returns"].nominal[index],
                real=percentile_paths_calculated["returns"].real[index],
            ),
            cashflows=ResponseArray(
                nominal=percentile_paths_calculated["cashflows"].nominal[index],
                real=percentile_paths_calculated["cashflows"].real[index],
            ),
            inflation=percentile_paths_calculated["inflation"][index],
        )
        for index, percentile in enumerate(percentiles)
    ]

    return ResponseData(
        parameters=parameters,
        metrics=response_metrics_list,
        percentile_paths=response_percentile_paths,
        paths=response_paths_dict,
    )
