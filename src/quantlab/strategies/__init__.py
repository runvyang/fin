"""Strategy abstractions, signal primitives, and built-in examples."""

from quantlab.strategies.base import (
    BaseStrategy,
    FunctionStrategy,
    SignalType,
    StrategyData,
    StrategyOutput,
    get_strategy,
    list_strategies,
    register_strategy,
    strategy,
)
from quantlab.strategies.regime_classifier import (
    StockRegimePanel,
    classify_stock_regimes,
    summarize_regime_distribution,
)

__all__ = [
    "BaseStrategy",
    "FunctionStrategy",
    "SignalType",
    "StockRegimePanel",
    "StrategyData",
    "StrategyOutput",
    "classify_stock_regimes",
    "get_strategy",
    "list_strategies",
    "register_strategy",
    "strategy",
    "summarize_regime_distribution",
]
