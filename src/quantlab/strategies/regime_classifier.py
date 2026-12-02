"""Strictly causal 2D orthogonal stock regime classifier (Volatility x Trend) and adaptive box features."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from quantlab.strategies.base import StrategyData

TRADING_DAYS_PER_YEAR = 252
VolMode = Literal["auto", "cross_sectional", "absolute"]
PivotMode = Literal["midpoint", "sma", "median"]


@dataclass
class StockRegimePanel:
    """Wide panel (index=dates, columns=symbols) of strictly causal regime labels and adaptive thresholds.

    All fields at index `t` are computed strictly from observations `<= t` (zero look-ahead).
    When executing on day `t`, strategies/simulators must read `t - 1` (shifted by 1).
    """

    rv: pd.DataFrame  # Annualized realized volatility
    box_width: pd.DataFrame  # (High_L / Low_L) - 1
    er: pd.DataFrame  # Kaufman Efficiency Ratio in [0, 1]
    linreg_slope_ann: pd.DataFrame  # Annualized log-price linear regression slope
    linreg_r2: pd.DataFrame  # Log-price linear regression R^2 in [0, 1]
    net_return: pd.DataFrame  # L-day net return
    box_low: pd.DataFrame  # Rolling L-day low
    box_high: pd.DataFrame  # Rolling L-day high
    pivot: pd.DataFrame  # Dynamic L-day pivot price
    top_k_drop: pd.DataFrame  # k-th worst daily return over rolling L days (< 0)
    top_k_surge: pd.DataFrame  # k-th best daily return over rolling L days (> 0)
    short_slope_z: pd.DataFrame  # Standardized short-term slope (for safety-buffer scaling)
    vol_regime: pd.DataFrame  # "HIGH_VOL" | "LOW_VOL" | "UNKNOWN"
    trend_regime: pd.DataFrame  # "UPTREND" | "DOWNTREND" | "SIDEWAYS" | "UNKNOWN"
    is_highvol_sideways: pd.DataFrame  # Boolean target activation mask


def _rolling_linreg_slope_r2(log_prices: np.ndarray, window: int) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized rolling OLS slope (per bar) and R^2 on 2D array (T, N), strictly causal."""
    t_len, n_cols = log_prices.shape
    slope = np.full((t_len, n_cols), np.nan, dtype=float)
    r2 = np.full((t_len, n_cols), np.nan, dtype=float)
    if t_len < window or window < 3:
        return slope, r2

    x = np.arange(window, dtype=float)
    x_c = x - x.mean()
    sxx = float(np.dot(x_c, x_c))

    # Shape: (T - window + 1, N, window)
    win = sliding_window_view(log_prices, window_shape=window, axis=0)
    valid = np.all(np.isfinite(win), axis=2)

    safe_win = np.where(valid[:, :, None], win, 0.0)
    y_mean = np.mean(safe_win, axis=2)
    y_c = np.where(valid[:, :, None], safe_win - y_mean[:, :, None], 0.0)
    sxy = np.einsum("ijk,k->ij", y_c, x_c)
    syy = np.sum(y_c * y_c, axis=2)

    b = sxy / sxx
    denom = np.where(syy > 1e-16, sxx * syy, 1.0)
    r2_raw = np.where(syy > 1e-16, (sxy * sxy) / denom, 0.0)
    r2_raw = np.clip(r2_raw, 0.0, 1.0)

    slope[window - 1 :] = np.where(valid, b, np.nan)
    r2[window - 1 :] = np.where(valid, r2_raw, np.nan)
    return slope, r2


def _rolling_kth_extremes(returns: np.ndarray, window: int, k: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized rolling k-th worst return (drop < 0) and k-th best return (surge > 0) over window."""
    t_len, n_cols = returns.shape
    kth_drop = np.full((t_len, n_cols), np.nan, dtype=float)
    kth_surge = np.full((t_len, n_cols), np.nan, dtype=float)
    if t_len < window or window < k:
        return kth_drop, kth_surge

    # Shape: (T - window + 1, N, window)
    win = sliding_window_view(returns, window_shape=window, axis=0)
    valid_cnt = np.sum(np.isfinite(win), axis=2)

    # For k-th smallest (worst drops): replace NaN with +inf so NaNs sort to the end
    for_drop = np.where(np.isfinite(win), win, np.inf)
    part_drop = np.partition(for_drop, k - 1, axis=2)[:, :, k - 1]
    kth_drop[window - 1 :] = np.where((valid_cnt >= max(k, window // 2)) & np.isfinite(part_drop), part_drop, np.nan)

    # For k-th largest (best surges): replace NaN with -inf so NaNs sort to the start
    for_surge = np.where(np.isfinite(win), win, -np.inf)
    idx_hi = window - k
    part_surge = np.partition(for_surge, idx_hi, axis=2)[:, :, idx_hi]
    kth_surge[window - 1 :] = np.where((valid_cnt >= max(k, window // 2)) & np.isfinite(part_surge), part_surge, np.nan)

    return kth_drop, kth_surge


def _apply_hysteresis_labels(raw_labels: pd.DataFrame, confirm_days: int) -> pd.DataFrame:
    """Require `confirm_days` consecutive identical raw labels before switching regime."""
    if confirm_days <= 1:
        return raw_labels

    out = pd.DataFrame("UNKNOWN", index=raw_labels.index, columns=raw_labels.columns, dtype=object)
    for col in raw_labels.columns:
        arr = raw_labels[col].to_numpy(dtype=object)
        res = np.full(len(arr), "UNKNOWN", dtype=object)
        cur = "UNKNOWN"
        cand = "UNKNOWN"
        streak = 0
        for i, lbl in enumerate(arr):
            if lbl == "UNKNOWN":
                res[i] = cur
                continue
            if cur == "UNKNOWN":
                # Initial lock-in once confirm_days consecutive valid labels appear
                if lbl == cand:
                    streak += 1
                else:
                    cand = lbl
                    streak = 1
                if streak >= confirm_days:
                    cur = cand
                res[i] = cur
            elif lbl == cur:
                cand = cur
                streak = 0
                res[i] = cur
            else:
                if lbl == cand:
                    streak += 1
                else:
                    cand = lbl
                    streak = 1
                if streak >= confirm_days:
                    cur = cand
                    streak = 0
                res[i] = cur
        out[col] = res
    return out


def classify_stock_regimes(
    data: StrategyData,
    *,
    window: int = 60,
    vol_mode: VolMode = "auto",
    vol_top_pct: float = 0.40,
    min_high_vol_cs: float = 0.32,
    min_high_vol_abs: float = 0.35,
    min_box_width: float = 0.18,
    er_trend_threshold: float = 0.25,
    r2_trend_threshold: float = 0.45,
    net_ret_trend_threshold: float = 0.12,
    confirm_days: int = 3,
    pivot_mode: PivotMode = "midpoint",
    extreme_rank_k: int = 3,
    slope_window: int = 10,
) -> StockRegimePanel:
    """Classify every stock on every date into orthogonal Volatility x Trend regimes.

    All quantities at date `t` depend strictly on observations `<= t`.
    """
    dates = data.dates
    symbols = data.symbols
    close = data.close.reindex(index=dates, columns=symbols).astype(float)
    high = data.high.reindex(index=dates, columns=symbols).astype(float)
    low = data.low.reindex(index=dates, columns=symbols).astype(float)

    # 1. Volatility & Box Width
    daily_ret = close.pct_change(fill_method=None)
    rv = daily_ret.rolling(window, min_periods=window).std(ddof=1) * np.sqrt(TRADING_DAYS_PER_YEAR)
    box_high = high.rolling(window, min_periods=window).max()
    box_low = low.rolling(window, min_periods=window).min()
    box_width = (box_high / box_low.replace(0.0, np.nan)) - 1.0

    # Dynamic pivot
    if pivot_mode == "midpoint":
        pivot = 0.5 * (box_high + box_low)
    elif pivot_mode == "sma":
        pivot = close.rolling(window, min_periods=window).mean()
    elif pivot_mode == "median":
        pivot = close.rolling(window, min_periods=window).median()
    else:
        raise ValueError(f"Unsupported pivot_mode: {pivot_mode!r}")

    # 2. Trend indicators: Kaufman ER, log-price OLS slope & R^2, L-day net return
    net_move = (close - close.shift(window)).abs()
    path_len = close.diff().abs().rolling(window, min_periods=window).sum()
    er = (net_move / path_len.replace(0.0, np.nan)).clip(lower=0.0, upper=1.0)
    net_return = close.pct_change(window, fill_method=None)

    log_c = np.where(close.to_numpy(dtype=float) > 0, np.log(np.maximum(close.to_numpy(dtype=float), 1e-12)), np.nan)
    slope_bar, r2_arr = _rolling_linreg_slope_r2(log_c, window)
    linreg_slope_ann = pd.DataFrame(slope_bar * TRADING_DAYS_PER_YEAR, index=dates, columns=symbols)
    linreg_r2 = pd.DataFrame(r2_arr, index=dates, columns=symbols)

    # 3. Adaptive 60-day Top-k drop/surge thresholds & short-term normalized slope
    drop_arr, surge_arr = _rolling_kth_extremes(daily_ret.to_numpy(dtype=float), window=window, k=extreme_rank_k)
    top_k_drop = pd.DataFrame(drop_arr, index=dates, columns=symbols)
    top_k_surge = pd.DataFrame(surge_arr, index=dates, columns=symbols)

    short_slope_bar, _ = _rolling_linreg_slope_r2(log_c, slope_window)
    daily_vol = daily_ret.rolling(max(slope_window, 20), min_periods=slope_window).std(ddof=1).replace(0.0, np.nan)
    short_slope_z = pd.DataFrame(short_slope_bar, index=dates, columns=symbols) / daily_vol
    short_slope_z = short_slope_z.clip(lower=-3.0, upper=3.0)

    # 4. Orthogonal Volatility Regime Classification
    use_cs = (vol_mode == "cross_sectional") or (vol_mode == "auto" and len(symbols) >= 10)
    valid_vol = rv.notna() & box_width.notna()
    if use_cs:
        vol_pct_rank = rv.rank(axis=1, pct=True, ascending=True)
        is_high_vol = valid_vol & (vol_pct_rank >= (1.0 - vol_top_pct)) & (rv >= min_high_vol_cs) & (box_width >= min_box_width)
    else:
        is_high_vol = valid_vol & (rv >= min_high_vol_abs) & (box_width >= min_box_width)

    raw_vol = pd.DataFrame("UNKNOWN", index=dates, columns=symbols, dtype=object)
    raw_vol = raw_vol.mask(valid_vol, "LOW_VOL").mask(is_high_vol, "HIGH_VOL")

    # 5. Orthogonal Trend Regime Classification
    valid_trend = er.notna() & linreg_r2.notna() & net_return.notna()
    strong_trend = (er >= er_trend_threshold) | (linreg_r2 >= r2_trend_threshold)
    is_up = valid_trend & strong_trend & (net_return > net_ret_trend_threshold) & (linreg_slope_ann > 0)
    is_down = valid_trend & strong_trend & (net_return < -net_ret_trend_threshold) & (linreg_slope_ann < 0)

    raw_trend = pd.DataFrame("UNKNOWN", index=dates, columns=symbols, dtype=object)
    raw_trend = raw_trend.mask(valid_trend, "SIDEWAYS").mask(is_up, "UPTREND").mask(is_down, "DOWNTREND")

    # 6. Hysteresis smoothing
    vol_regime = _apply_hysteresis_labels(raw_vol, confirm_days=confirm_days)
    trend_regime = _apply_hysteresis_labels(raw_trend, confirm_days=confirm_days)
    is_hv_sideways = (vol_regime == "HIGH_VOL") & (trend_regime == "SIDEWAYS")

    return StockRegimePanel(
        rv=rv,
        box_width=box_width,
        er=er,
        linreg_slope_ann=linreg_slope_ann,
        linreg_r2=linreg_r2,
        net_return=net_return,
        box_low=box_low,
        box_high=box_high,
        pivot=pivot,
        top_k_drop=top_k_drop,
        top_k_surge=top_k_surge,
        short_slope_z=short_slope_z,
        vol_regime=vol_regime,
        trend_regime=trend_regime,
        is_highvol_sideways=is_hv_sideways,
    )


def summarize_regime_distribution(panel: StockRegimePanel) -> pd.DataFrame:
    """Return share of stock-days spent in each of the 2x3 Volatility x Trend cells."""
    v = panel.vol_regime.to_numpy().ravel()
    tr = panel.trend_regime.to_numpy().ravel()
    valid = (v != "UNKNOWN") & (tr != "UNKNOWN")
    if not np.any(valid):
        return pd.DataFrame(columns=["vol_regime", "trend_regime", "stock_days", "share"])
    df = pd.DataFrame({"vol_regime": v[valid], "trend_regime": tr[valid]})
    counts = df.value_counts().reset_index(name="stock_days")
    counts["share"] = counts["stock_days"] / counts["stock_days"].sum()
    return counts.sort_values(["vol_regime", "trend_regime"]).reset_index(drop=True)
