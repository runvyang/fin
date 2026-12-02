"""Example 2: Python function strategy — RSI Mean Reversion with optional trend filter."""

from __future__ import annotations

import numpy as np
import pandas as pd

from quantlab.strategies.base import StrategyData, StrategyOutput, strategy
from quantlab.strategies.signals import rsi, sma


@strategy("rsi_mean_reversion", signal_type="position")
def rsi_mean_reversion_strategy(
    data: StrategyData,
    rsi_window: int = 14,
    entry_threshold: float = 30.0,
    exit_threshold: float = 65.0,
    trend_window: int = 120,
    use_trend_filter: bool = True,
) -> StrategyOutput:
    """Mean-reversion strategy entering on oversold RSI and exiting on rebound.

    Maintains position state between entry_threshold and exit_threshold without look-ahead bias.
    Optionally requires price > trend SMA to avoid catching falling knives in bear trends.
    """
    if entry_threshold >= exit_threshold:
        raise ValueError("entry_threshold must be less than exit_threshold")

    rsi_df = rsi(data.close, window=rsi_window)
    trend_ma = sma(data.close, window=trend_window) if use_trend_filter else None

    signals = pd.DataFrame(0.0, index=data.dates, columns=data.symbols)

    for sym in data.symbols:
        r_vals = rsi_df[sym].to_numpy(dtype=float)
        c_vals = data.close[sym].to_numpy(dtype=float)
        t_vals = trend_ma[sym].to_numpy(dtype=float) if trend_ma is not None else None
        pos = np.zeros(len(data.dates), dtype=float)
        holding = False

        for i in range(len(data.dates)):
            rv = r_vals[i]
            if np.isnan(rv):
                pos[i] = 0.0
                continue
            if not holding:
                trend_ok = True
                if t_vals is not None:
                    trend_ok = (not np.isnan(t_vals[i])) and (c_vals[i] > t_vals[i])
                if rv <= entry_threshold and trend_ok:
                    holding = True
            else:
                if rv >= exit_threshold:
                    holding = False
            pos[i] = 1.0 if holding else 0.0

        signals[sym] = pos

    if data.universe_mask is not None:
        signals = signals.where(data.universe_mask, 0.0)

    return StrategyOutput(
        signals=signals,
        signal_type="position",
        metadata={
            "rsi_window": rsi_window,
            "entry_threshold": entry_threshold,
            "exit_threshold": exit_threshold,
            "use_trend_filter": use_trend_filter,
        },
    )
