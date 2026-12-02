"""Example 4: Cross-sectional multi-factor ranking strategy for multi-stock portfolios."""

from __future__ import annotations

from quantlab.strategies.base import BaseStrategy, StrategyData, StrategyOutput, strategy
from quantlab.strategies.signals import (
    cross_sectional_zscore,
    momentum,
    rolling_volatility,
    sma,
)


@strategy("multifactor_cs")
class CrossSectionalMultiFactorStrategy(BaseStrategy):
    """Multi-stock cross-sectional factor model combining momentum, low volatility, and reversal.

    Produces continuous cross-sectional alpha scores (`signal_type="score"`) that are passed
    to PortfolioConstructor for top-N selection, weighting (equal / inverse-vol / rank), and
    daily/weekly/monthly rebalancing.
    """

    name = "multifactor_cs"
    default_params = {
        "mom_lookback": 60,
        "mom_skip": 5,
        "vol_window": 20,
        "rev_window": 5,
        "w_momentum": 0.55,
        "w_low_vol": 0.30,
        "w_reversal": 0.15,
        "require_uptrend": False,
        "trend_window": 60,
    }

    def validate_params(self) -> None:
        if self.params["mom_lookback"] < 5:
            raise ValueError("mom_lookback must be >= 5")
        if self.params["vol_window"] < 5:
            raise ValueError("vol_window must be >= 5")

    def generate_signals(self, data: StrategyData) -> StrategyOutput:
        mom_lb = int(self.params["mom_lookback"])
        mom_skip = int(self.params["mom_skip"])
        vol_win = int(self.params["vol_window"])
        rev_win = int(self.params["rev_window"])

        w_mom = float(self.params["w_momentum"])
        w_vol = float(self.params["w_low_vol"])
        w_rev = float(self.params["w_reversal"])

        # Eligibility mask: active universe & tradable (not suspended)
        mask = ~data.is_suspended
        if data.universe_mask is not None:
            mask = mask & data.universe_mask

        # Factor 1: Medium-term momentum skipping recent short-term reversal days
        f_mom = momentum(data.close, lookback=mom_lb, skip_days=mom_skip)
        # Factor 2: Low volatility (negated so higher score = lower vol)
        f_low_vol = -rolling_volatility(data.close, window=vol_win, annualize=True)
        # Factor 3: Short-term mean reversion (negated 5-day return)
        f_rev = -momentum(data.close, lookback=rev_win, skip_days=0)

        if len(data.symbols) >= 3:
            z_mom = cross_sectional_zscore(f_mom, mask=mask)
            z_vol = cross_sectional_zscore(f_low_vol, mask=mask)
            z_rev = cross_sectional_zscore(f_rev, mask=mask)
        else:
            # Graceful fallback for 1-2 stocks: use raw standardized indicators
            z_mom = f_mom
            z_vol = f_low_vol
            z_rev = f_rev

        composite = w_mom * z_mom.fillna(0.0) + w_vol * z_vol.fillna(0.0) + w_rev * z_rev.fillna(0.0)

        # Require warmup completion for primary momentum factor
        valid = f_mom.notna() & mask
        if bool(self.params["require_uptrend"]):
            t_ma = sma(data.close, int(self.params["trend_window"]))
            valid = valid & (data.close > t_ma)

        scores = composite.where(valid)

        return StrategyOutput(
            signals=scores,
            signal_type="score",
            metadata={"params": dict(self.params)},
        )
