"""Portfolio construction, rebalancing schedules, and position sizing rules."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from quantlab.config import PortfolioConfig
from quantlab.strategies.base import StrategyData, StrategyOutput
from quantlab.strategies.signals import rolling_volatility


@dataclass
class PortfolioTargets:
    """Target portfolio weights and rebalance schedule produced at end-of-day t."""

    weights: pd.DataFrame
    rebalance_mask: pd.Series


def build_rebalance_mask(
    dates: pd.DatetimeIndex,
    freq: str = "daily",
    weekday: int = 0,
) -> pd.Series:
    """Return boolean Series indicating trading days where rebalancing is scheduled.

    - `daily`: every trading day.
    - `weekly`: first trading day of each ISO week on or after `weekday` (or first trading day of week).
    - `monthly`: first trading day of each calendar month.
    """
    if len(dates) == 0:
        return pd.Series(dtype=bool)

    freq_l = freq.lower()
    if freq_l == "daily":
        return pd.Series(True, index=dates)

    if freq_l == "weekly":
        iso = dates.isocalendar()
        week_id = iso["year"].astype(str) + "-" + iso["week"].astype(str)
        mask = pd.Series(False, index=dates)
        # Pick the first trading day in each week with weekday >= target, else last day of that week
        for _, grp in pd.Series(dates, index=dates).groupby(week_id.values, sort=False):
            candidates = grp[grp.dt.weekday >= weekday]
            chosen = candidates.iloc[0] if len(candidates) > 0 else grp.iloc[0]
            mask.loc[chosen] = True
        return mask

    if freq_l == "monthly":
        month_id = dates.to_period("M")
        mask = pd.Series(False, index=dates)
        for _, grp in pd.Series(dates, index=dates).groupby(month_id, sort=False):
            mask.loc[grp.iloc[0]] = True
        return mask

    raise ValueError(f"Unsupported rebalance_freq: {freq!r}. Choose 'daily', 'weekly', or 'monthly'.")


def _cap_and_normalize_weights(
    raw_weights: np.ndarray,
    max_weight: float,
    investable_budget: float,
) -> np.ndarray:
    """Normalize positive weights to sum <= investable_budget while respecting max_weight."""
    w = np.clip(np.nan_to_num(raw_weights, nan=0.0, posinf=0.0, neginf=0.0), 0.0, None)
    total = w.sum()
    if total <= 0:
        return np.zeros_like(w)

    w = (w / total) * investable_budget

    # Iteratively cap positions exceeding max_weight and redistribute surplus if possible
    for _ in range(10):
        over = w > max_weight + 1e-12
        if not np.any(over):
            break
        surplus = (w[over] - max_weight).sum()
        w[over] = max_weight
        under = (~over) & (w > 0) & (w < max_weight - 1e-12)
        if not np.any(under) or surplus <= 1e-12:
            break
        room = (max_weight - w[under]).sum()
        add_total = min(surplus, room)
        under_sum = w[under].sum()
        if under_sum > 0:
            w[under] += add_total * (w[under] / under_sum)
        else:
            break

    return np.clip(w, 0.0, max_weight)


class PortfolioConstructor:
    """Translates strategy signals/scores/weights into target portfolio weights."""

    def __init__(self, config: PortfolioConfig) -> None:
        self.config = config

    def construct(
        self,
        output: StrategyOutput,
        data: StrategyData,
        *,
        allow_short: bool = False,
    ) -> PortfolioTargets:
        cfg = self.config
        signals = output.signals.reindex(index=data.dates, columns=data.symbols)
        sig_type = output.signal_type
        rebal_mask = build_rebalance_mask(data.dates, cfg.rebalance_freq, cfg.rebalance_weekday)

        investable = max(0.0, 1.0 - cfg.cash_buffer)
        vol_df = rolling_volatility(data.close, window=cfg.vol_lookback, annualize=True)

        weights = pd.DataFrame(0.0, index=data.dates, columns=data.symbols)
        n_dates = len(data.dates)
        n_syms = len(data.symbols)
        sig_arr = signals.to_numpy(dtype=float)
        vol_arr = vol_df.to_numpy(dtype=float)
        susp_arr = data.is_suspended.reindex(index=data.dates, columns=data.symbols).fillna(True).to_numpy(dtype=bool)
        univ_arr = (
            data.universe_mask.reindex(index=data.dates, columns=data.symbols).fillna(False).to_numpy(dtype=bool)
            if data.universe_mask is not None
            else np.ones((n_dates, n_syms), dtype=bool)
        )

        last_w = np.zeros(n_syms, dtype=float)

        for i in range(n_dates):
            if not rebal_mask.iloc[i]:
                weights.iloc[i] = last_w
                continue

            row_sig = sig_arr[i]
            eligible = (~np.isnan(row_sig)) & univ_arr[i]
            if sig_type == "score":
                eligible = eligible & (~susp_arr[i])

            if sig_type == "weight" or cfg.sizing_method == "raw_weights":
                w = np.where(eligible, row_sig, 0.0)
                if not allow_short:
                    w = np.clip(w, 0.0, cfg.max_position_weight)
                    s = w.sum()
                    if s > investable and s > 0:
                        w = w * (investable / s)
                weights.iloc[i] = w
                last_w = w
                continue

            if sig_type == "position":
                selected = eligible & (row_sig > 0)
                if cfg.top_n is not None and selected.sum() > cfg.top_n:
                    idx = np.where(selected)[0]
                    order = idx[np.argsort(-row_sig[idx])[: cfg.top_n]]
                    selected = np.zeros(n_syms, dtype=bool)
                    selected[order] = True
            elif sig_type == "score":
                valid_idx = np.where(eligible)[0]
                if len(valid_idx) == 0:
                    selected = np.zeros(n_syms, dtype=bool)
                else:
                    k = cfg.top_n if cfg.top_n is not None else max(1, len(valid_idx) // 2)
                    k = min(k, len(valid_idx))
                    # Rank descending by score
                    top_idx = valid_idx[np.argsort(-row_sig[valid_idx])[:k]]
                    selected = np.zeros(n_syms, dtype=bool)
                    selected[top_idx] = True
            else:
                raise ValueError(f"Unsupported signal_type: {sig_type!r}")

            if not np.any(selected):
                w = np.zeros(n_syms, dtype=float)
            else:
                raw_w = np.zeros(n_syms, dtype=float)
                sel_idx = np.where(selected)[0]

                if cfg.sizing_method == "equal_weight":
                    raw_w[sel_idx] = 1.0
                elif cfg.sizing_method == "inverse_vol":
                    vols = vol_arr[i, sel_idx]
                    valid_v = np.where(np.isfinite(vols) & (vols > 1e-6), vols, np.nan)
                    med_v = float(np.nanmedian(valid_v)) if np.any(np.isfinite(valid_v)) else 0.25
                    clean_v = np.where(np.isfinite(valid_v), valid_v, med_v)
                    raw_w[sel_idx] = 1.0 / clean_v
                elif cfg.sizing_method == "signal_weight":
                    vals = row_sig[sel_idx]
                    if vals.min() <= 0:
                        vals = vals - vals.min() + 1e-3
                    raw_w[sel_idx] = vals
                elif cfg.sizing_method == "rank_weight":
                    # Linearly ascending rank weights (1..K) so top score receives highest weight
                    order = np.argsort(row_sig[sel_idx])
                    ranks = np.empty(len(sel_idx), dtype=float)
                    ranks[order] = np.arange(1, len(sel_idx) + 1, dtype=float)
                    raw_w[sel_idx] = ranks
                else:
                    raise ValueError(f"Unsupported sizing_method: {cfg.sizing_method!r}")

                w = _cap_and_normalize_weights(raw_w, cfg.max_position_weight, investable)

            weights.iloc[i] = w
            last_w = w

        # Optional strictly causal volatility targeting overlay
        if cfg.target_vol is not None and cfg.target_vol > 0:
            asset_rets = data.close.pct_change().fillna(0.0)
            # Estimate trailing volatility of unscaled target portfolio using previous-day weights
            port_proxy_ret = (weights.shift(1).fillna(0.0) * asset_rets).sum(axis=1)
            realized_vol = port_proxy_ret.rolling(cfg.vol_lookback, min_periods=cfg.vol_lookback).std(ddof=1) * np.sqrt(252.0)
            scale = (cfg.target_vol / realized_vol.replace(0.0, np.nan)).clip(lower=0.0, upper=1.0).fillna(1.0)
            weights = weights.mul(scale, axis=0)

        return PortfolioTargets(weights=weights, rebalance_mask=rebal_mask)
