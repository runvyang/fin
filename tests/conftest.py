"""Shared deterministic synthetic market data fixtures for unit tests."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quantlab.strategies.base import StrategyData


def make_synthetic_ohlcv(
    symbol: str,
    n_days: int = 300,
    start: str = "2022-01-03",
    drift: float = 0.0005,
    vol: float = 0.015,
    start_price: float = 20.0,
    seed: int = 42,
    adj_factor_split_idx: int | None = None,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start=start, periods=n_days)
    rets = rng.normal(drift, vol, size=n_days)
    close = start_price * np.cumprod(1.0 + rets)
    open_px = close * (1.0 + rng.normal(0.0, 0.003, size=n_days))
    high = np.maximum(open_px, close) * (1.0 + np.abs(rng.normal(0.0, 0.006, size=n_days)))
    low = np.minimum(open_px, close) * (1.0 - np.abs(rng.normal(0.0, 0.006, size=n_days)))
    volume = rng.integers(500_000, 5_000_000, size=n_days).astype(float)

    adj_factor = np.ones(n_days, dtype=float)
    raw_close = close.copy()
    raw_open = open_px.copy()
    raw_high = high.copy()
    raw_low = low.copy()

    if adj_factor_split_idx is not None and 0 < adj_factor_split_idx < n_days:
        # Simulate 2-for-1 split at split_idx: raw prices halve from split_idx onward, adj_factor doubles
        raw_open[adj_factor_split_idx:] *= 0.5
        raw_high[adj_factor_split_idx:] *= 0.5
        raw_low[adj_factor_split_idx:] *= 0.5
        raw_close[adj_factor_split_idx:] *= 0.5
        adj_factor[adj_factor_split_idx:] = 2.0

    return pd.DataFrame(
        {
            "date": dates,
            "symbol": symbol,
            "open": raw_open,
            "high": raw_high,
            "low": raw_low,
            "close": raw_close,
            "volume": volume,
            "amount": raw_close * volume,
            "adj_factor": adj_factor,
            "adj_open": raw_open * adj_factor,
            "adj_high": raw_high * adj_factor,
            "adj_low": raw_low * adj_factor,
            "adj_close": raw_close * adj_factor,
            "is_suspended": False,
            "source": "synthetic",
        }
    )


@pytest.fixture
def multi_stock_strategy_data() -> StrategyData:
    """Deterministic 4-stock CN+HK StrategyData fixture with 360 trading days."""
    specs = [
        ("600036.SH", 0.0007, 0.014, 30.0, 101),
        ("000001.SZ", 0.0003, 0.018, 12.0, 102),
        ("300750.SZ", 0.0009, 0.022, 180.0, 103),
        ("0700.HK", 0.0005, 0.019, 320.0, 104),
    ]
    frames = [
        make_synthetic_ohlcv(sym, n_days=360, drift=d, vol=v, start_price=p, seed=s)
        for sym, d, v, p, s in specs
    ]
    long_df = pd.concat(frames, ignore_index=True)

    def _piv(col: str) -> pd.DataFrame:
        return long_df.pivot(index="date", columns="symbol", values=col)[[s[0] for s in specs]]

    bm_df = make_synthetic_ohlcv("000300.SH", n_days=360, drift=0.0004, vol=0.011, start_price=4000.0, seed=999)
    bm = bm_df.set_index("date")["adj_close"]

    return StrategyData(
        open=_piv("adj_open"),
        high=_piv("adj_high"),
        low=_piv("adj_low"),
        close=_piv("adj_close"),
        volume=_piv("volume"),
        raw_open=_piv("open"),
        raw_high=_piv("high"),
        raw_low=_piv("low"),
        raw_close=_piv("close"),
        adj_factor=_piv("adj_factor"),
        is_suspended=_piv("is_suspended").astype(bool),
        benchmark=bm,
    )
