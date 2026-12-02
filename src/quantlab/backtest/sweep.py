"""Parameter grid search and systematic multi-parameter sweep utilities."""

from __future__ import annotations

import itertools
import logging
from dataclasses import dataclass
from typing import Any

import pandas as pd

from quantlab.analytics.metrics import compute_metrics
from quantlab.backtest.engine import BacktestEngine, BacktestResult
from quantlab.strategies.base import BaseStrategy, StrategyData

logger = logging.getLogger(__name__)


@dataclass
class SweepResult:
    """Results of a parameter grid search across strategy parameter combinations."""

    summary: pd.DataFrame
    returns_matrix: pd.DataFrame  # columns = trial_id, rows = dates (for CSCV/DSR/PBO)
    results: dict[str, BacktestResult]
    param_names: list[str]
    best_trial_id: str | None
    best_params: dict[str, Any]


def run_parameter_sweep(
    base_strategy: BaseStrategy,
    data: StrategyData,
    param_grid: dict[str, list[Any]],
    engine: BacktestEngine,
    *,
    sort_by: str = "sharpe",
    store_all_results: bool = True,
) -> SweepResult:
    """Evaluate Cartesian product of `param_grid` on `data` using `engine`.

    Skips invalid parameter combinations (e.g. `fast_window >= slow_window`) cleanly.
    Returns both the metric table and a daily returns matrix across all trials so
    downstream multiple-testing & overfitting tools (DSR, CSCV/PBO, BH correction)
    can operate directly on the full trial history.
    """
    if not param_grid:
        raise ValueError("param_grid must contain at least one parameter list")

    param_names = list(param_grid.keys())
    combos = list(itertools.product(*(param_grid[k] for k in param_names)))

    rows: list[dict[str, Any]] = []
    returns_cols: dict[str, pd.Series] = {}
    results_map: dict[str, BacktestResult] = {}

    for idx, values in enumerate(combos):
        override = dict(zip(param_names, values))
        trial_id = f"trial_{idx:04d}"
        try:
            strat = base_strategy.with_params(**override)
            res = engine.run(strat, data)
            metrics = compute_metrics(res)
        except ValueError as exc:
            # Expected for invalid parameter constraints like fast >= slow
            logger.debug("Skipping invalid combo %s: %s", override, exc)
            continue

        row: dict[str, Any] = {"trial_id": trial_id, **override, **metrics}
        rows.append(row)
        returns_cols[trial_id] = res.returns
        if store_all_results:
            results_map[trial_id] = res

    if not rows:
        raise ValueError("No valid parameter combinations succeeded in parameter sweep")

    summary = pd.DataFrame(rows)
    if sort_by in summary.columns:
        summary = summary.sort_values(sort_by, ascending=False).reset_index(drop=True)

    returns_matrix = pd.DataFrame(returns_cols, index=data.dates)
    best_row = summary.iloc[0]
    best_id = str(best_row["trial_id"])
    best_params = {k: best_row[k] for k in param_names}
    # Convert numpy scalar types to native Python types for serialization
    best_params = {k: (v.item() if hasattr(v, "item") else v) for k, v in best_params.items()}

    return SweepResult(
        summary=summary,
        returns_matrix=returns_matrix,
        results=results_map,
        param_names=param_names,
        best_trial_id=best_id,
        best_params=best_params,
    )
