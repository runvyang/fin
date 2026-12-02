"""Market regime decomposition (trend regimes and volatility regimes)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from quantlab.analytics.metrics import TRADING_DAYS_PER_YEAR


def classify_market_regimes(
    market_prices: pd.Series,
    *,
    trend_window: int = 60,
    trend_threshold: float = 0.03,
    vol_window: int = 20,
) -> pd.DataFrame:
    """Classify each trading day into trend (Bull/Bear/Sideways) and volatility (Low/High) regimes.

    Uses strictly backward-looking rolling windows to avoid look-ahead bias in regime labels.
    """
    px = market_prices.dropna().astype(float)
    ret = px.pct_change().fillna(0.0)
    ma = px.rolling(trend_window, min_periods=max(5, trend_window // 2)).mean()
    trail_ret = px.pct_change(trend_window)

    trend = pd.Series("Sideways", index=px.index)
    bull_mask = (px > ma) & (trail_ret > trend_threshold)
    bear_mask = (px < ma) & (trail_ret < -trend_threshold)
    trend = trend.mask(bull_mask, "Bull").mask(bear_mask, "Bear")

    vol = ret.rolling(vol_window, min_periods=max(5, vol_window // 2)).std(ddof=1) * np.sqrt(TRADING_DAYS_PER_YEAR)
    # Expanding median volatility to keep classification strictly causal
    med_vol = vol.expanding(min_periods=vol_window).median().bfill()
    vol_regime = pd.Series(np.where(vol > med_vol, "High Vol", "Low Vol"), index=px.index)

    return pd.DataFrame({"trend_regime": trend, "vol_regime": vol_regime}, index=px.index)


def analyze_market_regimes(
    strategy_returns: pd.Series,
    market_prices: pd.Series,
    *,
    trend_window: int = 60,
    trend_threshold: float = 0.03,
    vol_window: int = 20,
    periods_per_year: int = TRADING_DAYS_PER_YEAR,
) -> pd.DataFrame:
    """Evaluate strategy & market performance conditional on trend and volatility regimes."""
    regimes = classify_market_regimes(
        market_prices,
        trend_window=trend_window,
        trend_threshold=trend_threshold,
        vol_window=vol_window,
    )
    bm_ret = market_prices.pct_change().fillna(0.0)

    df = pd.concat(
        [
            strategy_returns.rename("strat"),
            bm_ret.rename("bm"),
            regimes,
        ],
        axis=1,
    ).dropna(subset=["strat"])

    rows: list[dict[str, float | str | int]] = []
    for col in ("trend_regime", "vol_regime"):
        for label, grp in df.groupby(col, sort=False):
            n = len(grp)
            if n < 2:
                continue
            s = grp["strat"]
            b = grp["bm"]
            s_ann = float(s.mean() * periods_per_year)
            s_vol = float(s.std(ddof=1) * np.sqrt(periods_per_year))
            s_sh = float(s_ann / s_vol) if s_vol > 1e-12 else 0.0
            b_ann = float(b.mean() * periods_per_year)
            rows.append(
                {
                    "dimension": col,
                    "regime": str(label),
                    "days": int(n),
                    "pct_time": float(n / len(df)),
                    "ann_return": s_ann,
                    "ann_vol": s_vol,
                    "sharpe": s_sh,
                    "daily_win_rate": float((s > 0).mean()),
                    "benchmark_ann_return": b_ann,
                    "excess_ann_return": s_ann - b_ann,
                }
            )

    return pd.DataFrame(rows)
