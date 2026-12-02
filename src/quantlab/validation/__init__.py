"""Validation suite: IS/OOS, walk-forward, sensitivity, bootstrap, DSR, CSCV/PBO, and regimes."""

from quantlab.validation.regimes import analyze_market_regimes, classify_market_regimes
from quantlab.validation.sensitivity import (
    CostSensitivityReport,
    ParameterRobustnessReport,
    analyze_cost_sensitivity,
    analyze_parameter_robustness,
)
from quantlab.validation.splits import (
    ISOOSSplitResult,
    WalkForwardResult,
    run_backtest_on_window,
    run_is_oos_split,
    run_walk_forward,
)
from quantlab.validation.statistics import (
    adjust_multiple_testing_pvalues,
    block_bootstrap_metrics,
    cscv_probability_of_overfitting,
    deflated_sharpe_ratio,
    newey_west_tstat,
    permutation_test_returns,
    probabilistic_sharpe_ratio,
)

__all__ = [
    "CostSensitivityReport",
    "ISOOSSplitResult",
    "ParameterRobustnessReport",
    "WalkForwardResult",
    "adjust_multiple_testing_pvalues",
    "analyze_cost_sensitivity",
    "analyze_market_regimes",
    "analyze_parameter_robustness",
    "block_bootstrap_metrics",
    "classify_market_regimes",
    "cscv_probability_of_overfitting",
    "deflated_sharpe_ratio",
    "newey_west_tstat",
    "permutation_test_returns",
    "probabilistic_sharpe_ratio",
    "run_backtest_on_window",
    "run_is_oos_split",
    "run_walk_forward",
]
