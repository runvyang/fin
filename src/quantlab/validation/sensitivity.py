"""Parameter sensitivity/robustness and transaction-cost sensitivity analysis."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from quantlab.analytics.metrics import compute_metrics
from quantlab.backtest.engine import BacktestEngine
from quantlab.backtest.sweep import SweepResult, run_parameter_sweep
from quantlab.config import CostConfig
from quantlab.strategies.base import BaseStrategy, StrategyData


@dataclass
class ParameterRobustnessReport:
    """Measures whether optimal performance sits on a stable plateau or a fragile overfit spike."""

    sweep: SweepResult
    metric: str
    best_value: float
    median_value: float
    neighbor_mean_value: float
    stability_ratio: float  # neighbor_mean / best_value (closer to 1.0 = more robust plateau)
    profitable_fraction: float  # share of parameter grid with metric > 0
    metric_std: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "metric": self.metric,
            "n_trials": len(self.sweep.summary),
            "best_params": self.sweep.best_params,
            "best_value": self.best_value,
            "median_value": self.median_value,
            "neighbor_mean_value": self.neighbor_mean_value,
            "stability_ratio": self.stability_ratio,
            "profitable_fraction": self.profitable_fraction,
            "metric_std": self.metric_std,
        }


def analyze_parameter_robustness(
    strategy: BaseStrategy,
    data: StrategyData,
    param_grid: dict[str, list[Any]],
    engine: BacktestEngine,
    *,
    metric: str = "sharpe",
) -> ParameterRobustnessReport:
    """Evaluate parameter sensitivity and local neighborhood stability around the best combo."""
    sweep = run_parameter_sweep(
        strategy, data, param_grid, engine, sort_by=metric, store_all_results=False
    )
    df = sweep.summary
    vals = df[metric].astype(float)
    best_val = float(vals.iloc[0])
    med_val = float(vals.median())
    prof_frac = float((vals > 0.0).mean())
    m_std = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0

    # Identify immediate grid neighbors (L1 index distance == 1 in param_grid coordinate space)
    best_p = sweep.best_params
    ordered_grids = {k: list(v) for k, v in param_grid.items()}
    best_coords = {k: ordered_grids[k].index(best_p[k]) for k in sweep.param_names}

    neighbor_vals: list[float] = []
    for _, row in df.iterrows():
        dist = 0
        for k in sweep.param_names:
            val = row[k].item() if hasattr(row[k], "item") else row[k]
            idx = ordered_grids[k].index(val)
            dist += abs(idx - best_coords[k])
        if dist == 1:
            neighbor_vals.append(float(row[metric]))

    neighbor_mean = float(np.mean(neighbor_vals)) if neighbor_vals else best_val
    stability = float(neighbor_mean / best_val) if abs(best_val) > 1e-6 else 0.0

    return ParameterRobustnessReport(
        sweep=sweep,
        metric=metric,
        best_value=best_val,
        median_value=med_val,
        neighbor_mean_value=neighbor_mean,
        stability_ratio=stability,
        profitable_fraction=prof_frac,
        metric_std=m_std,
    )


@dataclass
class CostSensitivityReport:
    """Performance decay across transaction-cost multipliers and estimated breakeven cost."""

    table: pd.DataFrame
    breakeven_multiplier_cagr: float | None
    breakeven_multiplier_sharpe: float | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "breakeven_multiplier_cagr": self.breakeven_multiplier_cagr,
            "breakeven_multiplier_sharpe": self.breakeven_multiplier_sharpe,
            "levels": self.table.to_dict(orient="records"),
        }


def _estimate_breakeven(multipliers: np.ndarray, values: np.ndarray) -> float | None:
    """Linearly interpolate the cost multiplier where a metric crosses zero from positive to negative."""
    if len(multipliers) == 0:
        return None
    if values[0] <= 0:
        return 0.0
    for i in range(len(multipliers) - 1):
        y0, y1 = float(values[i]), float(values[i + 1])
        if y0 > 0 and y1 <= 0:
            x0, x1 = float(multipliers[i]), float(multipliers[i + 1])
            frac = y0 / (y0 - y1)
            return x0 + frac * (x1 - x0)
    return None  # Still positive at highest tested multiplier


def analyze_cost_sensitivity(
    strategy: BaseStrategy,
    data: StrategyData,
    engine: BacktestEngine,
    multipliers: Sequence[float] = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0),
) -> CostSensitivityReport:
    """Run the strategy across scaled commission/tax/slippage assumptions."""
    sorted_mults = sorted(float(m) for m in multipliers)
    rows: list[dict[str, Any]] = []

    for mult in sorted_mults:
        cost_cfg = CostConfig(**{**engine.cost_config.model_dump(), "cost_multiplier": mult})
        sub_engine = BacktestEngine(
            portfolio_config=engine.portfolio_config,
            execution_config=engine.execution_config,
            cost_config=cost_cfg,
        )
        res = sub_engine.run(strategy, data)
        m = compute_metrics(res)
        rows.append(
            {
                "cost_multiplier": mult,
                "total_return": m["total_return"],
                "cagr": m["cagr"],
                "sharpe": m["sharpe"],
                "sortino": m["sortino"],
                "max_drawdown": m["max_drawdown"],
                "total_fees": m["total_fees"],
                "total_slippage": m["total_slippage"],
            }
        )

    df = pd.DataFrame(rows)
    be_cagr = _estimate_breakeven(df["cost_multiplier"].to_numpy(), df["cagr"].to_numpy())
    be_sharpe = _estimate_breakeven(df["cost_multiplier"].to_numpy(), df["sharpe"].to_numpy())
    return CostSensitivityReport(
        table=df,
        breakeven_multiplier_cagr=be_cagr,
        breakeven_multiplier_sharpe=be_sharpe,
    )
