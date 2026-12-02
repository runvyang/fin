"""High-level experiment orchestration connecting data, strategies, backtesting, validation, and tracking."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from quantlab.analytics.metrics import compute_metrics
from quantlab.analytics.plots import (
    plot_cost_sensitivity,
    plot_parameter_heatmap,
    plot_regime_performance,
)
from quantlab.backtest.engine import BacktestEngine, BacktestResult
from quantlab.backtest.sweep import SweepResult
from quantlab.config import ExperimentConfig
from quantlab.data.fundamentals import PointInTimeFundamentalsStore
from quantlab.data.storage import LocalDataStore
from quantlab.data.symbols import normalize_symbol
from quantlab.data.universe import Universe, load_universe
from quantlab.experiments.tracker import ExperimentTracker
from quantlab.strategies.base import BaseStrategy, StrategyData, get_strategy
from quantlab.validation.regimes import analyze_market_regimes
from quantlab.validation.sensitivity import (
    analyze_cost_sensitivity,
    analyze_parameter_robustness,
)
from quantlab.validation.splits import run_is_oos_split, run_walk_forward
from quantlab.validation.statistics import (
    adjust_multiple_testing_pvalues,
    block_bootstrap_metrics,
    cscv_probability_of_overfitting,
    deflated_sharpe_ratio,
    newey_west_tstat,
    permutation_test_returns,
    probabilistic_sharpe_ratio,
)


@dataclass
class RunOutcome:
    """Returned by `run_experiment` for CLI display and notebook inspection."""

    config: ExperimentConfig
    result: BacktestResult
    metrics: dict[str, Any]
    run_id: str | None = None
    validation: dict[str, Any] | None = None
    sweep: SweepResult | None = None


def build_strategy_data(
    config: ExperimentConfig,
    store: LocalDataStore | None = None,
) -> tuple[StrategyData, Universe | None, list[str]]:
    """Load local Parquet panel and construct an engine-independent StrategyData object."""
    store = store or LocalDataStore(config.data_dir)
    universe: Universe | None = None

    if config.universe:
        universe = load_universe(config.universe, Path(config.data_dir) / "universes")
        symbols = universe.all_symbols
        benchmark_sym = config.benchmark or universe.benchmark
    else:
        symbols = [normalize_symbol(s) for s in config.symbols]
        benchmark_sym = config.benchmark

    if not symbols:
        raise ValueError("ExperimentConfig must specify either `symbols` or `universe`")

    panel = store.load_panel(symbols, start_date=config.start_date, end_date=config.end_date)
    dates = panel["close"].index

    use_adj = config.price_field == "adj"
    open_df = panel["adj_open"] if use_adj else panel["open"]
    high_df = panel["adj_high"] if use_adj else panel["high"]
    low_df = panel["adj_low"] if use_adj else panel["low"]
    close_df = panel["adj_close"] if use_adj else panel["close"]

    univ_mask = universe.membership_mask(dates, symbols) if universe is not None else None

    benchmark_series: pd.Series | None = None
    if benchmark_sym:
        bm_norm = normalize_symbol(benchmark_sym, is_index=True)
        try:
            bm_df = store.load_symbol(bm_norm, start_date=config.start_date, end_date=config.end_date)
            if not bm_df.empty:
                col = "adj_close" if use_adj and "adj_close" in bm_df.columns else "close"
                benchmark_series = bm_df.set_index("date")[col].sort_index()
        except FileNotFoundError:
            benchmark_series = None

    fundamentals: dict[str, pd.DataFrame] = {}
    if config.load_fundamentals or config.strategy.name == "value_quality_cs":
        fstore = PointInTimeFundamentalsStore(config.data_dir)
        fundamentals = fstore.align_panel(symbols, dates, fields=config.fundamental_fields)

    data = StrategyData(
        open=open_df,
        high=high_df,
        low=low_df,
        close=close_df,
        volume=panel["volume"],
        raw_open=panel["open"],
        raw_high=panel["high"],
        raw_low=panel["low"],
        raw_close=panel["close"],
        adj_factor=panel["adj_factor"],
        is_suspended=panel["is_suspended"],
        universe_mask=univ_mask,
        benchmark=benchmark_series,
        fundamentals=fundamentals,
    )
    return data, universe, symbols


def run_experiment(
    config: ExperimentConfig,
    *,
    strategy: BaseStrategy | None = None,
    store: LocalDataStore | None = None,
) -> RunOutcome:
    """Run a single reproducible backtest experiment from an ExperimentConfig."""
    store = store or LocalDataStore(config.data_dir)
    data, universe, symbols = build_strategy_data(config, store=store)
    strat = strategy or get_strategy(config.strategy.name, **config.strategy.params)

    engine = BacktestEngine(
        portfolio_config=config.portfolio,
        execution_config=config.execution,
        cost_config=config.costs,
    )
    delist_dates = universe.delist_dates() if universe is not None else {}
    result = engine.run(strat, data, delist_dates=delist_dates)
    metrics = compute_metrics(result)

    run_id: str | None = None
    if config.save_experiment:
        tracker = ExperimentTracker(config.experiments_dir)
        data_ver = store.get_dataset_version(symbols)
        run_id = tracker.log_experiment(
            config=config,
            result=result,
            metrics=metrics,
            code_hash=strat.code_fingerprint(),
            data_version=data_ver,
        )

    return RunOutcome(config=config, result=result, metrics=metrics, run_id=run_id)


def run_validation_suite(
    config: ExperimentConfig,
    *,
    strategy: BaseStrategy | None = None,
    store: LocalDataStore | None = None,
) -> RunOutcome:
    """Run baseline backtest + full validation suite (IS/OOS, Walk-Forward, Sensitivity, Bootstrap, DSR/PBO, Regimes)."""
    store = store or LocalDataStore(config.data_dir)
    data, universe, symbols = build_strategy_data(config, store=store)
    strat = strategy or get_strategy(config.strategy.name, **config.strategy.params)

    engine = BacktestEngine(
        portfolio_config=config.portfolio,
        execution_config=config.execution,
        cost_config=config.costs,
    )
    delist_dates = universe.delist_dates() if universe is not None else {}
    base_result = engine.run(strat, data, delist_dates=delist_dates)
    base_metrics = compute_metrics(base_result)

    vcfg = config.validation
    val_summary: dict[str, Any] = {}
    extra_figs: list[tuple[str, Any]] = []

    # 1. Statistical significance: Newey-West, Block Bootstrap, Permutation, PSR
    val_summary["newey_west"] = newey_west_tstat(base_result.returns)
    val_summary["bootstrap"] = block_bootstrap_metrics(
        base_result.returns,
        n_samples=vcfg.bootstrap_n_samples,
        block_size=vcfg.bootstrap_block_size,
        seed=vcfg.random_seed,
    )
    val_summary["permutation"] = permutation_test_returns(
        base_result.returns,
        n_samples=vcfg.permutation_n_samples,
        seed=vcfg.random_seed,
    )
    val_summary["psr"] = probabilistic_sharpe_ratio(base_result.returns)

    # 2. Transaction cost sensitivity
    cost_rep = analyze_cost_sensitivity(strat, data, engine, multipliers=vcfg.cost_multipliers)
    val_summary["cost_sensitivity"] = cost_rep.to_dict()
    extra_figs.append(("Transaction Cost Sensitivity", plot_cost_sensitivity(cost_rep.table)))

    # 3. Market regime breakdown
    market_px = (
        data.benchmark
        if data.benchmark is not None and not data.benchmark.empty
        else data.close.mean(axis=1)
    )
    regime_df = analyze_market_regimes(base_result.returns, market_px)
    val_summary["regimes"] = regime_df.to_dict(orient="records")
    if not regime_df.empty:
        extra_figs.append(("Market Regime Analysis", plot_regime_performance(regime_df)))

    # 4. In-sample / Out-of-sample split
    try:
        is_oos = run_is_oos_split(
            strat,
            data,
            engine,
            is_ratio=vcfg.is_ratio,
            embargo_days=vcfg.embargo_days,
            param_grid=vcfg.param_grid or None,
            optimize_metric=vcfg.walk_forward_metric,
        )
        val_summary["is_oos"] = is_oos.to_summary_dict()
    except Exception as exc:
        val_summary["is_oos"] = {"error": str(exc)}

    # 5. Walk-forward validation
    try:
        wf = run_walk_forward(
            strat,
            data,
            engine,
            train_days=vcfg.walk_forward_train_days,
            test_days=vcfg.walk_forward_test_days,
            embargo_days=max(1, vcfg.embargo_days),
            mode=vcfg.walk_forward_mode,
            param_grid=vcfg.param_grid or None,
            optimize_metric=vcfg.walk_forward_metric,
        )
        val_summary["walk_forward"] = wf.to_summary_dict()
    except Exception as exc:
        val_summary["walk_forward"] = {"error": str(exc)}

    # 6. Parameter robustness + Multiple testing (DSR, CSCV PBO, BH-adjusted p-values)
    sweep_res: SweepResult | None = None
    if vcfg.param_grid:
        rob = analyze_parameter_robustness(
            strat, data, vcfg.param_grid, engine, metric=vcfg.walk_forward_metric
        )
        sweep_res = rob.sweep
        val_summary["parameter_robustness"] = rob.to_dict()

        n_trials = len(sweep_res.summary)
        sr_std = float(sweep_res.summary["sharpe"].std(ddof=1)) if n_trials > 1 else None
        best_ret = sweep_res.returns_matrix[sweep_res.best_trial_id]
        val_summary["deflated_sharpe"] = deflated_sharpe_ratio(
            best_ret, n_trials=n_trials, trials_sharpe_std=sr_std
        )
        val_summary["cscv_pbo"] = cscv_probability_of_overfitting(
            sweep_res.returns_matrix, n_blocks=vcfg.cscv_n_blocks
        )
        adj_p = adjust_multiple_testing_pvalues(sweep_res.returns_matrix, method="bh")
        val_summary["multiple_testing_bh_top5"] = adj_p.head(5).to_dict(orient="records")

        if len(sweep_res.param_names) >= 2:
            extra_figs.append(
                (
                    "Parameter Sensitivity Heatmap",
                    plot_parameter_heatmap(
                        sweep_res.summary,
                        sweep_res.param_names[0],
                        sweep_res.param_names[1],
                        metric=vcfg.walk_forward_metric,
                    ),
                )
            )
    else:
        val_summary["deflated_sharpe"] = deflated_sharpe_ratio(base_result.returns, n_trials=1)

    run_id: str | None = None
    if config.save_experiment:
        tracker = ExperimentTracker(config.experiments_dir)
        data_ver = store.get_dataset_version(symbols)
        run_id = tracker.log_experiment(
            config=config,
            result=base_result,
            metrics=base_metrics,
            code_hash=strat.code_fingerprint(),
            data_version=data_ver,
            validation_summary=val_summary,
            extra_figures=extra_figs,
        )

    return RunOutcome(
        config=config,
        result=base_result,
        metrics=base_metrics,
        run_id=run_id,
        validation=val_summary,
        sweep=sweep_res,
    )
