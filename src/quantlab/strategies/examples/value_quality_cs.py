"""Example 5: Point-in-Time Fundamental (Value + Quality + Earnings Surprise) + Momentum Strategy."""

from __future__ import annotations

import pandas as pd

from quantlab.strategies.base import BaseStrategy, StrategyData, StrategyOutput, strategy
from quantlab.strategies.signals import (
    cross_sectional_zscore,
    momentum,
    rolling_volatility,
)


@strategy("value_quality_cs")
class ValueQualityCrossSectionalStrategy(BaseStrategy):
    """Cross-sectional composite combining PIT Value, Quality, Earnings Surprise, and Price Momentum.

    Requires PIT fundamentals aligned strictly by `announce_date <= trade_date` (no look-ahead):
    - Value: `ep_ttm` (1/PE) and `bp_mrq` (1/PB)
    - Quality: `roe` (and optional `roe_change`)
    - Earnings Surprise: `sue` (Standardized Unexpected Earnings from verified quarterly EPS)
    - Price/Volume: 60d skip-5d momentum and low realized volatility
    """

    name = "value_quality_cs"
    default_params = {
        "w_value": 0.30,
        "w_quality": 0.25,
        "w_surprise": 0.20,
        "w_momentum": 0.15,
        "w_low_vol": 0.10,
        "mom_lookback": 60,
        "mom_skip": 5,
        "vol_window": 20,
    }

    def generate_signals(self, data: StrategyData) -> StrategyOutput:
        mask = ~data.is_suspended
        if data.universe_mask is not None:
            mask = mask & data.universe_mask

        funds = data.fundamentals
        zero_df = pd.DataFrame(0.0, index=data.dates, columns=data.symbols)

        def _z(df: pd.DataFrame | None) -> pd.DataFrame:
            if df is None or df.empty:
                return zero_df
            aligned = df.reindex(index=data.dates, columns=data.symbols)
            if len(data.symbols) >= 3:
                return cross_sectional_zscore(aligned, mask=mask).fillna(0.0)
            return aligned.fillna(0.0)

        # 1. Value composite (Earnings Yield + Book-to-Price)
        z_ep = _z(funds.get("ep_ttm"))
        z_bp = _z(funds.get("bp_mrq"))
        z_value = 0.5 * z_ep + 0.5 * z_bp

        # 2. Quality (ROE)
        z_quality = _z(funds.get("roe"))

        # 3. Earnings Surprise (SUE)
        z_surprise = _z(funds.get("sue"))

        # 4. Price momentum & low volatility
        f_mom = momentum(data.close, lookback=int(self.params["mom_lookback"]), skip_days=int(self.params["mom_skip"]))
        f_low_vol = -rolling_volatility(data.close, window=int(self.params["vol_window"]), annualize=True)
        z_mom = _z(f_mom)
        z_vol = _z(f_low_vol)

        composite = (
            float(self.params["w_value"]) * z_value
            + float(self.params["w_quality"]) * z_quality
            + float(self.params["w_surprise"]) * z_surprise
            + float(self.params["w_momentum"]) * z_mom
            + float(self.params["w_low_vol"]) * z_vol
        )

        # Valid where at least price warmup and any fundamental or price data exist
        valid = f_mom.notna() & mask
        scores = composite.where(valid)

        return StrategyOutput(
            signals=scores,
            signal_type="score",
            metadata={"params": dict(self.params), "fundamentals_used": sorted(funds.keys())},
        )
