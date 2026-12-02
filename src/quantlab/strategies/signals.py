"""Vectorized, strictly causal technical and cross-sectional factor primitives."""

from __future__ import annotations

import numpy as np
import pandas as pd
import polars as pl


def sma(prices: pd.DataFrame, window: int) -> pd.DataFrame:
    """Simple moving average (strictly causal)."""
    return prices.rolling(window=window, min_periods=window).mean()


def ema(prices: pd.DataFrame, span: int) -> pd.DataFrame:
    """Exponential moving average (strictly causal)."""
    return prices.ewm(span=span, adjust=False, min_periods=span).mean()


def rsi(prices: pd.DataFrame, window: int = 14) -> pd.DataFrame:
    """Wilder's Relative Strength Index (0-100, strictly causal)."""
    delta = prices.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / window, min_periods=window, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / window, min_periods=window, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    out = 100.0 - (100.0 / (1.0 + rs))
    return out.where(avg_loss > 0, 100.0).where(avg_gain.notna())


def atr(
    high: pd.DataFrame,
    low: pd.DataFrame,
    close: pd.DataFrame,
    window: int = 14,
) -> pd.DataFrame:
    """Average True Range (strictly causal)."""
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = np.maximum(tr1, np.maximum(tr2, tr3))
    return tr.rolling(window=window, min_periods=window).mean()


def rolling_volatility(
    prices: pd.DataFrame,
    window: int = 20,
    annualize: bool = True,
    trading_days: int = 252,
) -> pd.DataFrame:
    """Rolling realized return volatility."""
    ret = prices.pct_change(fill_method=None)
    vol = ret.rolling(window=window, min_periods=window).std(ddof=1)
    if annualize:
        vol = vol * np.sqrt(trading_days)
    return vol


def momentum(prices: pd.DataFrame, lookback: int = 60, skip_days: int = 0) -> pd.DataFrame:
    """Trailing price momentum, optionally skipping most recent `skip_days` (e.g. 5d reversal)."""
    end_p = prices.shift(skip_days) if skip_days > 0 else prices
    start_p = prices.shift(lookback + skip_days)
    return (end_p / start_p) - 1.0


def bollinger_zscore(prices: pd.DataFrame, window: int = 20) -> pd.DataFrame:
    """Rolling time-series Z-score of price relative to its moving average."""
    mean = prices.rolling(window=window, min_periods=window).mean()
    std = prices.rolling(window=window, min_periods=window).std(ddof=1)
    return (prices - mean) / std.replace(0.0, np.nan)


def cross_sectional_zscore(
    factor: pd.DataFrame,
    mask: pd.DataFrame | None = None,
    clip: float | None = 3.0,
) -> pd.DataFrame:
    """Cross-sectional Z-score across symbols on each trading day."""
    f = factor.where(mask) if mask is not None else factor
    mean = f.mean(axis=1)
    std = f.std(axis=1, ddof=0).replace(0.0, np.nan)
    z = f.sub(mean, axis=0).div(std, axis=0)
    if clip is not None:
        z = z.clip(lower=-clip, upper=clip)
    return z


def cross_sectional_rank(
    factor: pd.DataFrame,
    mask: pd.DataFrame | None = None,
    pct: bool = True,
) -> pd.DataFrame:
    """Cross-sectional percentile rank (0..1) across symbols on each trading day."""
    f = factor.where(mask) if mask is not None else factor
    return f.rank(axis=1, pct=pct, ascending=True)


def compute_factors_polars(long_df: pl.DataFrame, mom_window: int = 20, vol_window: int = 20) -> pl.DataFrame:
    """Example Polars expression pipeline for fast multi-symbol factor calculation."""
    return (
        long_df.sort(["symbol", "date"])
        .with_columns(
            pl.col("adj_close").pct_change().over("symbol").alias("daily_return"),
        )
        .with_columns(
            (pl.col("adj_close") / pl.col("adj_close").shift(mom_window).over("symbol") - 1.0).alias(
                f"mom_{mom_window}d"
            ),
            (pl.col("daily_return").rolling_std(window_size=vol_window).over("symbol") * np.sqrt(252.0)).alias(
                f"vol_{vol_window}d"
            ),
        )
    )
