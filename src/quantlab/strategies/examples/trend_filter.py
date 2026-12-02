"""Example 3: Python class strategy — Stateful Volatility-Filtered Trend with ATR Trailing Stop."""

from __future__ import annotations

import numpy as np
import pandas as pd

from quantlab.strategies.base import BaseStrategy, StrategyData, StrategyOutput, strategy
from quantlab.strategies.signals import atr, rolling_volatility, sma


@strategy("trend_filter")
class VolatilityTrendStrategy(BaseStrategy):
    """Stateful class-based trend strategy combining breakout, ATR trailing stop, and vol filter.

    Demonstrates the Python Class strategy workflow:
    - Explicit parameter validation.
    - Stateful per-symbol entry/exit & trailing-stop tracking.
    - Regime-aware volatility ceiling.
    """

    name = "trend_filter"
    default_params = {
        "breakout_window": 40,
        "trend_ma_window": 100,
        "atr_window": 14,
        "atr_stop_mult": 2.5,
        "max_annual_vol": 0.65,
        "vol_window": 20,
    }

    def validate_params(self) -> None:
        if self.params["breakout_window"] < 2:
            raise ValueError("breakout_window must be >= 2")
        if self.params["atr_stop_mult"] <= 0:
            raise ValueError("atr_stop_mult must be positive")

    def generate_signals(self, data: StrategyData) -> StrategyOutput:
        bw = int(self.params["breakout_window"])
        tw = int(self.params["trend_ma_window"])
        aw = int(self.params["atr_window"])
        stop_mult = float(self.params["atr_stop_mult"])
        max_vol = float(self.params["max_annual_vol"])
        vw = int(self.params["vol_window"])

        rolling_high = data.high.rolling(window=bw, min_periods=bw).max().shift(1)
        trend_ma = sma(data.close, window=tw)
        atr_df = atr(data.high, data.low, data.close, window=aw)
        vol_df = rolling_volatility(data.close, window=vw, annualize=True)

        signals = pd.DataFrame(0.0, index=data.dates, columns=data.symbols)

        for sym in data.symbols:
            c = data.close[sym].to_numpy(dtype=float)
            rh = rolling_high[sym].to_numpy(dtype=float)
            tm = trend_ma[sym].to_numpy(dtype=float)
            a = atr_df[sym].to_numpy(dtype=float)
            v = vol_df[sym].to_numpy(dtype=float)

            pos = np.zeros(len(c), dtype=float)
            in_pos = False
            peak_price = 0.0

            for i in range(len(c)):
                if np.isnan(c[i]) or np.isnan(rh[i]) or np.isnan(tm[i]) or np.isnan(a[i]):
                    pos[i] = 0.0
                    continue

                vol_ok = np.isnan(v[i]) or (v[i] <= max_vol)

                if not in_pos:
                    if c[i] > rh[i] and c[i] > tm[i] and vol_ok:
                        in_pos = True
                        peak_price = c[i]
                else:
                    peak_price = max(peak_price, c[i])
                    stop_level = peak_price - stop_mult * a[i]
                    if c[i] < stop_level or c[i] < tm[i]:
                        in_pos = False
                        peak_price = 0.0

                pos[i] = 1.0 if in_pos else 0.0

            signals[sym] = pos

        if data.universe_mask is not None:
            signals = signals.where(data.universe_mask, 0.0)

        return StrategyOutput(
            signals=signals,
            signal_type="position",
            metadata={"params": dict(self.params)},
        )
