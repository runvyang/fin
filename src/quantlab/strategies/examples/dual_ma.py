"""Example 1: Python function strategy — Dual Moving Average Crossover."""

from __future__ import annotations

from quantlab.strategies.base import StrategyData, StrategyOutput, strategy
from quantlab.strategies.signals import ema, sma


@strategy("dual_ma", signal_type="position")
def dual_ma_strategy(
    data: StrategyData,
    fast_window: int = 20,
    slow_window: int = 60,
    ma_type: str = "sma",
) -> StrategyOutput:
    """Long-only Dual Moving Average Crossover strategy.

    Enters long (1.0) when fast MA > slow MA; flat (0.0) otherwise.
    Works seamlessly on single-stock or multi-stock panels.
    """
    if fast_window <= 0 or slow_window <= 0:
        raise ValueError("fast_window and slow_window must be positive")
    if fast_window >= slow_window:
        raise ValueError(f"fast_window ({fast_window}) must be strictly less than slow_window ({slow_window})")

    ma_fn = ema if ma_type.lower() == "ema" else sma
    fast = ma_fn(data.close, fast_window)
    slow = ma_fn(data.close, slow_window)

    signals = (fast > slow).astype(float)
    # No signal during warmup period
    signals = signals.where(slow.notna(), 0.0)

    if data.universe_mask is not None:
        signals = signals.where(data.universe_mask, 0.0)

    return StrategyOutput(
        signals=signals,
        signal_type="position",
        metadata={"fast_window": fast_window, "slow_window": slow_window, "ma_type": ma_type},
    )
