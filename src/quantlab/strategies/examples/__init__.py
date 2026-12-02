"""Built-in example strategies demonstrating function, class, and cross-sectional paradigms."""

from quantlab.strategies.examples.dual_ma import dual_ma_strategy
from quantlab.strategies.examples.highvol_range_pivot import (
    HighVolRangePivotStrategy,
    run_highvol_range_limit_sim,
)
from quantlab.strategies.examples.multifactor_cs import CrossSectionalMultiFactorStrategy
from quantlab.strategies.examples.rsi_mean_reversion import rsi_mean_reversion_strategy
from quantlab.strategies.examples.trend_filter import VolatilityTrendStrategy
from quantlab.strategies.examples.value_quality_cs import ValueQualityCrossSectionalStrategy

__all__ = [
    "CrossSectionalMultiFactorStrategy",
    "HighVolRangePivotStrategy",
    "ValueQualityCrossSectionalStrategy",
    "VolatilityTrendStrategy",
    "dual_ma_strategy",
    "rsi_mean_reversion_strategy",
    "run_highvol_range_limit_sim",
]
