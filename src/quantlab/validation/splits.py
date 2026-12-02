"""In-sample / out-of-sample splitting and walk-forward validation (strictly leak-free)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from quantlab.analytics.metrics import compute_metrics, compute_return_metrics
from quantlab.backtest.engine import BacktestEngine, BacktestResult
from quantlab.backtest.sweep import run_parameter_sweep
from quantlab.strategies.base import BaseStrategy, StrategyData, StrategyOutput


class _PrecomputedSignalStrategy(BaseStrategy):
    """Internal helper wrapping causally precomputed signals sliced to an evaluation window."""

    name = "precomputed"

    def __init__(self, orig_name: str, params: dict[str, Any], output: StrategyOutput) -> None:
        self.name = orig_name
        self._output = output
        super().__init__(**params)

    def generate_signals(self, data: StrategyData) -> StrategyOutput:
        sig = self._output.signals.reindex(index=data.dates, columns=data.symbols)
        return StrategyOutput(signals=sig, signal_type=self._output.signal_type, metadata=self._output.metadata)


def run_backtest_on_window(
    strategy: BaseStrategy,
    full_data: StrategyData,
    engine: BacktestEngine,
    window_start: pd.Timestamp,
    window_end: pd.Timestamp,
) -> BacktestResult:
    """Run a backtest strictly on [window_start, window_end] with causal warmup and ZERO look-ahead.

    1. Truncates `full_data` strictly at `window_end` so future prices beyond `window_end`
       NEVER enter `strategy.generate_signals`.
    2. Computes causal indicators/signals up to `window_end` (allowing indicator warmup prior to `window_start`).
    3. Slices prices & signals to `[window_start, window_end]` and executes portfolio accounting fresh
       from `initial_cash`.
    """
    causal_data = full_data.slice_dates(None, window_end)
    full_output = strategy.generate_signals(causal_data)
    eval_data = causal_data.slice_dates(window_start, window_end)
    wrapped = _PrecomputedSignalStrategy(strategy.name, strategy.params, full_output)
    return engine.run(wrapped, eval_data)


@dataclass
class ISOOSSplitResult:
    """In-sample vs Out-of-sample validation report."""

    split_date: pd.Timestamp
    oos_start_date: pd.Timestamp
    selected_params: dict[str, Any]
    is_result: BacktestResult
    oos_result: BacktestResult
    is_metrics: dict[str, float]
    oos_metrics: dict[str, float]
    sharpe_degradation: float  # OOS Sharpe / IS Sharpe (when IS Sharpe > 0)
    cagr_degradation: float

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "split_date": self.split_date.strftime("%Y-%m-%d"),
            "oos_start_date": self.oos_start_date.strftime("%Y-%m-%d"),
            "selected_params": self.selected_params,
            "is_sharpe": self.is_metrics.get("sharpe", 0.0),
            "oos_sharpe": self.oos_metrics.get("sharpe", 0.0),
            "is_cagr": self.is_metrics.get("cagr", 0.0),
            "oos_cagr": self.oos_metrics.get("cagr", 0.0),
            "is_max_drawdown": self.is_metrics.get("max_drawdown", 0.0),
            "oos_max_drawdown": self.oos_metrics.get("max_drawdown", 0.0),
            "sharpe_degradation": self.sharpe_degradation,
            "cagr_degradation": self.cagr_degradation,
        }


def run_is_oos_split(
    strategy: BaseStrategy,
    data: StrategyData,
    engine: BacktestEngine,
    *,
    is_ratio: float = 0.7,
    split_date: str | pd.Timestamp | None = None,
    embargo_days: int = 5,
    param_grid: dict[str, list[Any]] | None = None,
    optimize_metric: str = "sharpe",
) -> ISOOSSplitResult:
    """Chronological In-Sample / Out-of-Sample validation with optional IS grid optimization."""
    dates = data.dates
    n = len(dates)
    if n < 30:
        raise ValueError(f"Need at least 30 trading days for IS/OOS split, got {n}")

    if split_date is not None:
        split_ts = pd.Timestamp(split_date)
        is_idx = int(np.searchsorted(dates, split_ts, side="right")) - 1
    else:
        is_idx = int(n * is_ratio) - 1

    is_idx = max(10, min(n - 10 - embargo_days, is_idx))
    oos_idx = min(n - 1, is_idx + 1 + max(0, embargo_days))

    is_end = dates[is_idx]
    oos_start = dates[oos_idx]

    is_data = data.slice_dates(dates[0], is_end)

    if param_grid:
        sweep = run_parameter_sweep(
            strategy, is_data, param_grid, engine, sort_by=optimize_metric, store_all_results=True
        )
        chosen_params = sweep.best_params
        chosen_strat = strategy.with_params(**chosen_params)
        is_res = sweep.results[sweep.best_trial_id] if sweep.best_trial_id in sweep.results else engine.run(chosen_strat, is_data)
    else:
        chosen_params = dict(strategy.params)
        chosen_strat = strategy
        is_res = engine.run(chosen_strat, is_data)

    oos_res = run_backtest_on_window(chosen_strat, data, engine, oos_start, dates[-1])

    is_m = compute_metrics(is_res)
    oos_m = compute_metrics(oos_res)

    is_sh = is_m.get("sharpe", 0.0)
    oos_sh = oos_m.get("sharpe", 0.0)
    sh_deg = float(oos_sh / is_sh) if abs(is_sh) > 1e-6 else 0.0

    is_cagr = is_m.get("cagr", 0.0)
    oos_cagr = oos_m.get("cagr", 0.0)
    cagr_deg = float(oos_cagr / is_cagr) if abs(is_cagr) > 1e-6 else 0.0

    return ISOOSSplitResult(
        split_date=is_end,
        oos_start_date=oos_start,
        selected_params=chosen_params,
        is_result=is_res,
        oos_result=oos_res,
        is_metrics=is_m,
        oos_metrics=oos_m,
        sharpe_degradation=sh_deg,
        cagr_degradation=cagr_deg,
    )


@dataclass
class WalkForwardResult:
    """Stitched out-of-sample walk-forward validation result."""

    folds: pd.DataFrame
    oos_returns: pd.Series
    oos_equity: pd.Series
    oos_metrics: dict[str, float]
    wfe_cagr: float  # Walk-Forward Efficiency: stitched OOS CAGR / mean IS CAGR
    wfe_sharpe: float  # stitched OOS Sharpe / mean IS Sharpe

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "n_folds": len(self.folds),
            "oos_metrics": self.oos_metrics,
            "wfe_cagr": self.wfe_cagr,
            "wfe_sharpe": self.wfe_sharpe,
            "folds": self.folds.to_dict(orient="records"),
        }


def run_walk_forward(
    strategy: BaseStrategy,
    data: StrategyData,
    engine: BacktestEngine,
    *,
    train_days: int = 252,
    test_days: int = 63,
    embargo_days: int = 1,
    mode: str = "rolling",
    param_grid: dict[str, list[Any]] | None = None,
    optimize_metric: str = "sharpe",
) -> WalkForwardResult:
    """Execute rolling or expanding walk-forward validation with zero look-ahead bias."""
    dates = data.dates
    n = len(dates)
    if n < train_days + test_days + embargo_days:
        raise ValueError(
            f"Insufficient history ({n} bars) for walk-forward with train={train_days}, "
            f"test={test_days}, embargo={embargo_days}"
        )

    fold_rows: list[dict[str, Any]] = []
    oos_ret_parts: list[pd.Series] = []

    cursor = train_days
    fold_idx = 0

    while cursor + embargo_days < n:
        train_start_idx = 0 if mode == "expanding" else max(0, cursor - train_days)
        train_end_idx = cursor - 1
        test_start_idx = cursor + embargo_days
        test_end_idx = min(n - 1, test_start_idx + test_days - 1)

        if test_end_idx - test_start_idx < 5:
            break

        train_start = dates[train_start_idx]
        train_end = dates[train_end_idx]
        test_start = dates[test_start_idx]
        test_end = dates[test_end_idx]

        train_data = data.slice_dates(train_start, train_end)

        if param_grid:
            sweep = run_parameter_sweep(
                strategy, train_data, param_grid, engine, sort_by=optimize_metric, store_all_results=True
            )
            chosen_params = sweep.best_params
            chosen_strat = strategy.with_params(**chosen_params)
            is_res = sweep.results[sweep.best_trial_id]
        else:
            chosen_params = dict(strategy.params)
            chosen_strat = strategy
            is_res = engine.run(chosen_strat, train_data)

        oos_res = run_backtest_on_window(chosen_strat, data, engine, test_start, test_end)
        is_m = compute_metrics(is_res)
        oos_m = compute_metrics(oos_res)

        oos_ret_parts.append(oos_res.returns)
        fold_rows.append(
            {
                "fold": fold_idx,
                "train_start": train_start.strftime("%Y-%m-%d"),
                "train_end": train_end.strftime("%Y-%m-%d"),
                "test_start": test_start.strftime("%Y-%m-%d"),
                "test_end": test_end.strftime("%Y-%m-%d"),
                "selected_params": chosen_params,
                "is_cagr": is_m["cagr"],
                "is_sharpe": is_m["sharpe"],
                "oos_cagr": oos_m["cagr"],
                "oos_sharpe": oos_m["sharpe"],
                "oos_total_return": oos_m["total_return"],
                "oos_max_drawdown": oos_m["max_drawdown"],
            }
        )

        fold_idx += 1
        cursor += test_days

    if not oos_ret_parts:
        raise ValueError("Walk-forward produced zero valid OOS folds")

    oos_returns = pd.concat(oos_ret_parts).sort_index()
    oos_returns = oos_returns[~oos_returns.index.duplicated(keep="first")]
    oos_equity = (1.0 + oos_returns).cumprod() * engine.portfolio_config.initial_cash
    oos_equity.name = "wf_oos_equity"

    oos_metrics = compute_return_metrics(oos_returns, oos_equity)
    folds_df = pd.DataFrame(fold_rows)

    mean_is_cagr = float(folds_df["is_cagr"].mean())
    mean_is_sharpe = float(folds_df["is_sharpe"].mean())
    wfe_cagr = float(oos_metrics["cagr"] / mean_is_cagr) if abs(mean_is_cagr) > 1e-6 else 0.0
    wfe_sharpe = float(oos_metrics["sharpe"] / mean_is_sharpe) if abs(mean_is_sharpe) > 1e-6 else 0.0

    return WalkForwardResult(
        folds=folds_df,
        oos_returns=oos_returns,
        oos_equity=oos_equity,
        oos_metrics=oos_metrics,
        wfe_cagr=wfe_cagr,
        wfe_sharpe=wfe_sharpe,
    )
