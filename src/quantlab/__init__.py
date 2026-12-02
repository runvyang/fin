"""QuantLab: Personal quantitative research and backtesting platform for A-share and HK equities."""

from quantlab.analytics.metrics import compute_metrics, format_metrics_summary
from quantlab.backtest.engine import BacktestEngine, BacktestResult
from quantlab.backtest.sweep import SweepResult, run_parameter_sweep
from quantlab.config import (
    CostConfig,
    ExecutionConfig,
    ExperimentConfig,
    PortfolioConfig,
    StrategyConfig,
    ValidationConfig,
    load_config,
)
from quantlab.data.storage import LocalDataStore
from quantlab.data.universe import Universe, load_universe
from quantlab.experiments.tracker import ExperimentTracker
from quantlab.runner import RunOutcome, build_strategy_data, run_experiment, run_validation_suite
from quantlab.strategies.base import (
    BaseStrategy,
    FunctionStrategy,
    StrategyData,
    StrategyOutput,
    get_strategy,
    list_strategies,
    strategy,
)

__version__ = "0.1.0"

__all__ = [
    "BacktestEngine",
    "BacktestResult",
    "BaseStrategy",
    "CostConfig",
    "ExecutionConfig",
    "ExperimentConfig",
    "ExperimentTracker",
    "FunctionStrategy",
    "LocalDataStore",
    "PortfolioConfig",
    "RunOutcome",
    "StrategyConfig",
    "StrategyData",
    "StrategyOutput",
    "SweepResult",
    "Universe",
    "ValidationConfig",
    "__version__",
    "build_strategy_data",
    "compute_metrics",
    "format_metrics_summary",
    "get_strategy",
    "list_strategies",
    "load_config",
    "load_universe",
    "run_experiment",
    "run_parameter_sweep",
    "run_validation_suite",
    "strategy",
]
