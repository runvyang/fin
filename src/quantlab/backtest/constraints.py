"""A-share (CN) and Hong Kong (HK) market trading constraints."""

from __future__ import annotations

import math

import numpy as np


def is_limit_up_locked(
    exec_open: float,
    high: float,
    low: float,
    prev_close: float,
    price_limit: float | None,
    tolerance: float = 0.002,
) -> bool:
    """Return True if an A-share session opens locked at the daily upper price limit (unbuyable).

    Conservative approximation using daily OHLC:
    - If `open >= prev_close * (1 + price_limit - tolerance)` AND `open <= low * 1.0005`
      (i.e. price never traded below the limit-up open, "一字涨停"), a buy at open cannot fill.
    """
    if price_limit is None or prev_close <= 0 or not np.isfinite(prev_close) or not np.isfinite(exec_open):
        return False
    limit_px = prev_close * (1.0 + price_limit - tolerance)
    if exec_open >= limit_px and abs(exec_open - low) <= max(1e-6, exec_open * 0.0005):
        return True
    return False


def is_limit_down_locked(
    exec_open: float,
    high: float,
    low: float,
    prev_close: float,
    price_limit: float | None,
    tolerance: float = 0.002,
) -> bool:
    """Return True if an A-share session opens locked at the daily lower price limit (unsellable).

    Conservative approximation ("一字跌停"):
    - `open <= prev_close * (1 - price_limit + tolerance)` AND `open >= high * 0.9995`.
    """
    if price_limit is None or prev_close <= 0 or not np.isfinite(prev_close) or not np.isfinite(exec_open):
        return False
    limit_px = prev_close * (1.0 - price_limit + tolerance)
    if exec_open <= limit_px and abs(exec_open - high) <= max(1e-6, exec_open * 0.0005):
        return True
    return False


def round_to_lot_size(
    raw_shares: float,
    lot_size: int,
    *,
    is_full_liquidation: bool = False,
) -> float:
    """Round real share order quantity according to A-share / HK board lot rules.

    - Buys (raw_shares > 0): always floored to multiples of `lot_size`.
    - Full liquidation sells: exact remaining shares (odd lots allowed on full exit in CN/HK).
    - Partial sells (raw_shares < 0): floored in magnitude to multiples of `lot_size`.
    """
    if lot_size <= 1 or abs(raw_shares) < 1e-9:
        return raw_shares
    if is_full_liquidation and raw_shares < 0:
        return raw_shares
    if raw_shares > 0:
        return float(math.floor(raw_shares / lot_size) * lot_size)
    return -float(math.floor(abs(raw_shares) / lot_size) * lot_size)
