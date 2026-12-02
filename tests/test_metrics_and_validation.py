"""Tests for financial metrics, strategies, validation suite (IS/OOS, WF, Bootstrap, DSR, PBO), and tracker."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from quantlab.analytics.metrics import (
    compute_benchmark_metrics,
    compute_metrics,
    compute_return_metrics,
    drawdown_durations,
    drawdown_series,
    monthly_returns_table,
    rolling_metrics,
)
from quantlab.analytics.plots import generate_html_report
from quantlab.backtest.engine import BacktestEngine
from quantlab.config import (
    CostConfig,
    ExperimentConfig,
    PortfolioConfig,
    StrategyConfig,
)
from quantlab.experiments.tracker import ExperimentTracker
from quantlab.strategies.base import StrategyData, get_strategy, list_strategies
from quantlab.validation.regimes import analyze_market_regimes
from quantlab.validation.sensitivity import analyze_cost_sensitivity, analyze_parameter_robustness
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


def test_analytical_return_and_drawdown_metrics():
    # Exact equity path: 100 -> 120 -> 90 (-25% DD) -> 108 -> 120 (recovered after 2 bars in DD) -> 144
    dates = pd.bdate_range("2023-01-02", periods=6)
    eq = pd.Series([100.0, 120.0, 90.0, 108.0, 120.0, 144.0], index=dates)
    rets = eq.pct_change().fillna(0.0)

    dd = drawdown_series(eq)
    assert dd.min() == pytest.approx(-0.25)
    max_dur, avg_dur = drawdown_durations(eq)
    assert max_dur == 2
    assert avg_dur == pytest.approx(2.0)

    m = compute_return_metrics(rets, eq)
    assert m["total_return"] == pytest.approx(0.44)
    assert m["max_drawdown"] == pytest.approx(-0.25)
    assert m["calmar"] == pytest.approx(m["cagr"] / 0.25)

    # Benchmark beta=1.0, alpha=0.0 when strategy == benchmark
    bm = compute_benchmark_metrics(rets, rets)
    assert bm["beta"] == pytest.approx(1.0)
    assert bm["alpha"] == pytest.approx(0.0, abs=1e-10)
    assert bm["excess_return"] == pytest.approx(0.0, abs=1e-10)


def test_all_builtin_strategies_and_sizing_methods(multi_stock_strategy_data: StrategyData):
    available = list_strategies()
    for name in ("dual_ma", "rsi_mean_reversion", "trend_filter", "multifactor_cs"):
        assert name in available

    for name in ("dual_ma", "rsi_mean_reversion", "trend_filter", "multifactor_cs"):
        strat = get_strategy(name)
        for sizing in ("equal_weight", "inverse_vol", "rank_weight"):
            engine = BacktestEngine(
                portfolio_config=PortfolioConfig(
                    initial_cash=1_000_000.0,
                    rebalance_freq="weekly",
                    sizing_method=sizing,
                    top_n=2,
                    max_position_weight=0.6,
                ),
                cost_config=CostConfig(market="AUTO", slippage_bps=5.0),
            )
            res = engine.run(strat, multi_stock_strategy_data)
            m = compute_metrics(res)
            assert np.isfinite(m["total_return"])
            assert np.isfinite(m["sharpe"])
            assert m["max_drawdown"] <= 0.0
            assert not monthly_returns_table(res.returns).empty
            assert not rolling_metrics(res.returns, res.benchmark_returns, window=20).empty


def test_validation_splits_sensitivity_and_regimes(multi_stock_strategy_data: StrategyData):
    strat = get_strategy("dual_ma", fast_window=10, slow_window=30)
    engine = BacktestEngine(
        portfolio_config=PortfolioConfig(initial_cash=1_000_000.0, rebalance_freq="weekly"),
        cost_config=CostConfig(market="AUTO", slippage_bps=5.0),
    )

    grid = {"fast_window": [5, 10, 15], "slow_window": [25, 40]}

    # 1. IS/OOS Split
    is_oos = run_is_oos_split(strat, multi_stock_strategy_data, engine, is_ratio=0.7, embargo_days=5, param_grid=grid)
    assert is_oos.oos_start_date > is_oos.split_date
    assert np.isfinite(is_oos.oos_metrics["sharpe"])

    # 2. Walk-Forward
    wf = run_walk_forward(
        strat,
        multi_stock_strategy_data,
        engine,
        train_days=140,
        test_days=60,
        embargo_days=2,
        mode="rolling",
        param_grid=grid,
    )
    assert len(wf.folds) >= 3
    assert len(wf.oos_returns) > 100
    assert np.isfinite(wf.wfe_sharpe)

    # 3. Parameter Robustness
    rob = analyze_parameter_robustness(strat, multi_stock_strategy_data, grid, engine)
    assert len(rob.sweep.summary) == 6
    assert 0.0 <= rob.profitable_fraction <= 1.0

    # 4. Transaction Cost Sensitivity (higher costs -> lower or equal total return)
    cost_rep = analyze_cost_sensitivity(strat, multi_stock_strategy_data, engine, multipliers=[0.0, 1.0, 3.0])
    assert len(cost_rep.table) == 3
    assert cost_rep.table.iloc[0]["total_return"] >= cost_rep.table.iloc[-1]["total_return"] - 1e-6

    # 5. Market Regime Analysis
    base_res = engine.run(strat, multi_stock_strategy_data)
    reg_df = analyze_market_regimes(base_res.returns, multi_stock_strategy_data.benchmark)
    assert not reg_df.empty
    assert set(reg_df["dimension"]) == {"trend_regime", "vol_regime"}


def test_statistical_significance_dsr_and_cscv_pbo():
    rng = np.random.default_rng(123)
    dates = pd.bdate_range("2020-01-02", periods=600)

    # Strong positive alpha series
    alpha_ret = pd.Series(rng.normal(0.0015, 0.01, size=600), index=dates)
    nw = newey_west_tstat(alpha_ret)
    assert nw["t_stat"] > 2.0
    assert nw["p_value"] < 0.05

    boot = block_bootstrap_metrics(alpha_ret, n_samples=200, block_size=10, seed=42)
    assert boot["sharpe"]["ci95_low"] < boot["sharpe"]["ci95_high"]
    assert boot["prob_positive_sharpe"] > 0.90

    perm = permutation_test_returns(alpha_ret, n_samples=200, block_size=5, seed=42)
    assert perm["p_value"] < 0.05

    psr = probabilistic_sharpe_ratio(alpha_ret, benchmark_sharpe=0.0)
    assert psr["psr"] > 0.95

    # Deflated Sharpe Ratio MUST penalize multiple testing (DSR decreases as n_trials rises)
    dsr_1 = deflated_sharpe_ratio(alpha_ret, n_trials=1, trials_sharpe_std=0.6)
    dsr_100 = deflated_sharpe_ratio(alpha_ret, n_trials=100, trials_sharpe_std=0.6)
    assert dsr_1["dsr"] >= dsr_100["dsr"]
    assert dsr_100["expected_max_sharpe_null"] > 0.0

    # CSCV PBO on pure zero-mean i.i.d. noise trials should be near ~0.5 (high overfitting risk)
    noise_mat = pd.DataFrame(rng.normal(0.0, 0.01, size=(400, 12)), columns=[f"t{i}" for i in range(12)])
    pbo_noise = cscv_probability_of_overfitting(noise_mat, n_blocks=8)
    assert 0.25 <= pbo_noise["pbo"] <= 0.85

    # Multiple testing p-value adjustments preserve ordering and monotonicity
    adj_bh = adjust_multiple_testing_pvalues(noise_mat, method="bh")
    adj_bonf = adjust_multiple_testing_pvalues(noise_mat, method="bonferroni")
    assert (adj_bh["adjusted_p_value"] >= adj_bh["raw_p_value"] - 1e-12).all()
    assert (adj_bonf["adjusted_p_value"] >= adj_bh["adjusted_p_value"].min() - 1e-12).all()


def test_experiment_tracker_and_html_report(tmp_path: Path, multi_stock_strategy_data: StrategyData):
    strat1 = get_strategy("dual_ma", fast_window=10, slow_window=30)
    strat2 = get_strategy("dual_ma", fast_window=20, slow_window=60)
    engine = BacktestEngine(portfolio_config=PortfolioConfig(initial_cash=500_000.0))

    res1 = engine.run(strat1, multi_stock_strategy_data)
    res2 = engine.run(strat2, multi_stock_strategy_data)
    m1 = compute_metrics(res1)
    m2 = compute_metrics(res2)

    tracker = ExperimentTracker(tmp_path / "experiments")
    cfg1 = ExperimentConfig(
        name="exp_fast",
        symbols=multi_stock_strategy_data.symbols,
        strategy=StrategyConfig(name="dual_ma", params={"fast_window": 10, "slow_window": 30}),
        experiments_dir=str(tmp_path / "experiments"),
    )
    cfg2 = ExperimentConfig(
        name="exp_slow",
        symbols=multi_stock_strategy_data.symbols,
        strategy=StrategyConfig(name="dual_ma", params={"fast_window": 20, "slow_window": 60}),
        experiments_dir=str(tmp_path / "experiments"),
    )

    id1 = tracker.log_experiment(
        config=cfg1, result=res1, metrics=m1, code_hash=strat1.code_fingerprint(), data_version={"version_hash": "abc123"}
    )
    id2 = tracker.log_experiment(
        config=cfg2, result=res2, metrics=m2, code_hash=strat2.code_fingerprint(), data_version={"version_hash": "abc123"}
    )

    listed = tracker.list_experiments()
    assert len(listed) == 2

    loaded = tracker.load_experiment(id1)
    assert loaded["metadata"]["strategy"] == "dual_ma"
    assert (Path(loaded["artifact_dir"]) / "report.html").exists()

    cmp_df, curves = tracker.compare_experiments([id1, id2])
    assert len(cmp_df) == 2
    assert len(curves) == 2

    # Direct HTML report generation sanity check (including explicit cost breakdown)
    assert "total_commission" in m1 and "total_stamp_duty" in m1 and "total_costs" in m1
    assert m1["total_costs"] == pytest.approx(m1["total_fees"] + m1["total_slippage"])
    out_html = generate_html_report(res1, m1, tmp_path / "standalone.html")
    assert out_html.exists()
    html_text = out_html.read_text(encoding="utf-8")
    assert "plotly" in html_text.lower()
    assert "Transaction Cost" in html_text
    assert "Stamp Duty" in html_text
