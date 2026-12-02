"""Unit tests for 2D stock regime classifier and High-Vol Sideways Dynamic-Pivot strategy."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quantlab.backtest.engine import BacktestEngine
from quantlab.config import CostConfig, ExecutionConfig, PortfolioConfig
from quantlab.strategies.base import StrategyData
from quantlab.strategies.examples.highvol_range_pivot import (
    HighVolRangePivotStrategy,
    compute_effective_buffer_ratio,
    run_highvol_range_limit_sim,
)
from quantlab.strategies.regime_classifier import (
    classify_stock_regimes,
    summarize_regime_distribution,
)


def _make_four_quadrant_data(n_days: int = 240) -> StrategyData:
    """Create 4 clean synthetic stocks representing each key regime quadrant."""
    dates = pd.bdate_range("2022-01-03", periods=n_days)
    t = np.arange(n_days, dtype=float)

    # 1. HIGH_VOL + SIDEWAYS: wide sine wave oscillation (+/-22% amplitude around 25 HKD)
    hv_sw = 25.0 * (1.0 + 0.22 * np.sin(2.0 * np.pi * t / 18.0))
    # 2. LOW_VOL + SIDEWAYS: tiny oscillation (+/-2% around 25 HKD)
    lv_sw = 25.0 * (1.0 + 0.02 * np.sin(2.0 * np.pi * t / 18.0))
    # 3. HIGH_VOL + UPTREND: strong smooth upward compound trend (~+120%/yr) with oscillation
    hv_up = 20.0 * np.exp(0.0045 * t) * (1.0 + 0.04 * np.sin(2.0 * np.pi * t / 10.0))
    # 4. HIGH_VOL + DOWNTREND: strong downward trend
    hv_dn = 50.0 * np.exp(-0.0045 * t) * (1.0 + 0.04 * np.sin(2.0 * np.pi * t / 10.0))

    cols = {
        "0700.HK": hv_sw,
        "0941.HK": lv_sw,
        "1810.HK": hv_up,
        "9988.HK": hv_dn,
    }
    close = pd.DataFrame(cols, index=dates)
    open_df = close.shift(1).bfill()
    high = np.maximum(open_df, close) * 1.015
    low = np.minimum(open_df, close) * 0.985
    vol = pd.DataFrame(1_000_000.0, index=dates, columns=list(cols.keys()))
    adj = pd.DataFrame(1.0, index=dates, columns=list(cols.keys()))
    susp = pd.DataFrame(False, index=dates, columns=list(cols.keys()))

    return StrategyData(
        open=open_df,
        high=high,
        low=low,
        close=close,
        volume=vol,
        raw_open=open_df,
        raw_high=high,
        raw_low=low,
        raw_close=close,
        adj_factor=adj,
        is_suspended=susp,
    )


def test_2d_regime_classifier_identifies_four_quadrants():
    data = _make_four_quadrant_data(220)
    panel = classify_stock_regimes(
        data,
        window=60,
        vol_mode="absolute",
        min_high_vol_abs=0.25,
        min_box_width=0.15,
        confirm_days=3,
    )

    # Check stabilized tail (after warmup)
    tail_idx = slice(120, 220)
    assert (panel.vol_regime["0700.HK"].iloc[tail_idx] == "HIGH_VOL").mean() > 0.9
    assert (panel.trend_regime["0700.HK"].iloc[tail_idx] == "SIDEWAYS").mean() > 0.9
    assert panel.is_highvol_sideways["0700.HK"].iloc[tail_idx].mean() > 0.9

    assert (panel.vol_regime["0941.HK"].iloc[tail_idx] == "LOW_VOL").mean() > 0.9
    assert (panel.trend_regime["0941.HK"].iloc[tail_idx] == "SIDEWAYS").mean() > 0.9
    assert panel.is_highvol_sideways["0941.HK"].iloc[tail_idx].mean() == 0.0

    assert (panel.trend_regime["1810.HK"].iloc[tail_idx] == "UPTREND").mean() > 0.9
    assert (panel.trend_regime["9988.HK"].iloc[tail_idx] == "DOWNTREND").mean() > 0.9

    dist = summarize_regime_distribution(panel)
    assert not dist.empty
    assert dist["share"].sum() == pytest.approx(1.0)


def test_regime_classifier_and_strategy_have_zero_lookahead():
    data_orig = _make_four_quadrant_data(180)
    cutoff = 130

    # Corrupt all prices strictly AFTER cutoff
    corrupted_close = data_orig.close.copy()
    corrupted_close.iloc[cutoff + 1 :] *= 3.5
    corrupted_open = data_orig.open.copy()
    corrupted_open.iloc[cutoff + 1 :] *= 3.5
    corrupted_high = data_orig.high.copy()
    corrupted_high.iloc[cutoff + 1 :] *= 3.5
    corrupted_low = data_orig.low.copy()
    corrupted_low.iloc[cutoff + 1 :] *= 3.5

    data_mod = StrategyData(
        open=corrupted_open,
        high=corrupted_high,
        low=corrupted_low,
        close=corrupted_close,
        volume=data_orig.volume,
        raw_open=corrupted_open,
        raw_high=corrupted_high,
        raw_low=corrupted_low,
        raw_close=corrupted_close,
        adj_factor=data_orig.adj_factor,
        is_suspended=data_orig.is_suspended,
    )

    p1 = classify_stock_regimes(data_orig, window=60, vol_mode="absolute")
    p2 = classify_stock_regimes(data_mod, window=60, vol_mode="absolute")

    # Everything up to and including cutoff MUST be bit-for-bit identical
    pd.testing.assert_frame_equal(p1.pivot.iloc[: cutoff + 1], p2.pivot.iloc[: cutoff + 1])
    pd.testing.assert_frame_equal(p1.top_k_drop.iloc[: cutoff + 1], p2.top_k_drop.iloc[: cutoff + 1])
    pd.testing.assert_frame_equal(p1.is_highvol_sideways.iloc[: cutoff + 1], p2.is_highvol_sideways.iloc[: cutoff + 1])

    strat = HighVolRangePivotStrategy(window=60, vol_mode="absolute", min_high_vol_abs=0.25)
    s1 = strat.generate_signals(data_orig).signals
    s2 = strat.generate_signals(data_mod).signals
    pd.testing.assert_frame_equal(s1.iloc[: cutoff + 1], s2.iloc[: cutoff + 1])


def test_top3_buffer_formula_and_regime_exit_execution():
    # Verify exact 30% safety buffer calculation: -8% * (1 + 0.30) = -10.4%
    eff_fixed = compute_effective_buffer_ratio(-1.5, "buy", base_buffer_ratio=0.30, slope_adaptive=False)
    assert eff_fixed == pytest.approx(0.30)
    assert -0.08 * (1.0 + eff_fixed) == pytest.approx(-0.104)

    # Slope-adaptive increases buffer on steep negative slope for buys
    eff_steep_dn = compute_effective_buffer_ratio(-1.0, "buy", base_buffer_ratio=0.30, slope_adaptive=True)
    eff_flat = compute_effective_buffer_ratio(0.0, "buy", base_buffer_ratio=0.30, slope_adaptive=True)
    assert eff_steep_dn > eff_flat == pytest.approx(0.30)

    # End-to-end test: stock starts HIGH_VOL+SIDEWAYS, triggers limit buy below pivot,
    # then shifts into DOWNTREND and MUST liquidate via regime_exit!
    n = 180
    dates = pd.bdate_range("2023-01-03", periods=n)
    t = np.arange(n, dtype=float)
    px = np.empty(n, dtype=float)
    # First 125 bars: high-vol sideways oscillation around 25
    px[:125] = 25.0 * (1.0 + 0.20 * np.sin(2.0 * np.pi * t[:125] / 16.0))
    # Inject a sharp intraday -12% flush below pivot on bar 110
    lows = px * 0.99
    highs = px * 1.01
    lows[110] = px[109] * 0.85  # deep intraday flush below pivot & well past top3 * 1.30
    px[110] = px[109] * 0.94
    # Bars 125..179: strong downtrend -> triggers regime_exit
    px[125:] = px[124] * np.exp(-0.012 * np.arange(1, n - 125 + 1))
    lows[125:] = px[125:] * 0.99
    highs[125:] = px[125:] * 1.01

    sym = "1810.HK"
    c_df = pd.DataFrame({sym: px}, index=dates)
    o_df = c_df.shift(1).bfill()
    h_df = pd.DataFrame({sym: np.maximum(highs, np.maximum(o_df[sym], px))}, index=dates)
    l_df = pd.DataFrame({sym: np.minimum(lows, np.minimum(o_df[sym], px))}, index=dates)

    data = StrategyData(
        open=o_df,
        high=h_df,
        low=l_df,
        close=c_df,
        volume=pd.DataFrame({sym: 2e6}, index=dates),
        raw_open=o_df,
        raw_high=h_df,
        raw_low=l_df,
        raw_close=c_df,
        adj_factor=pd.DataFrame({sym: 1.0}, index=dates),
        is_suspended=pd.DataFrame({sym: False}, index=dates),
    )

    res_lim, panel = run_highvol_range_limit_sim(
        data,
        window=60,
        vol_mode="absolute",
        min_high_vol_abs=0.20,
        min_box_width=0.15,
        buffer_ratio=0.30,
        slope_adaptive=False,
        cost_config=CostConfig(market="HK", slippage_bps=5.0),
    )
    assert res_lim.execution_stats["target_buys"] >= 1
    assert res_lim.execution_stats["regime_exits"] >= 1
    # Final position must be flat once in DOWNTREND
    assert res_lim.positions.iloc[-1, 0] == pytest.approx(0.0)

    # Also verify standard BacktestEngine path runs cleanly
    strat = HighVolRangePivotStrategy(window=60, vol_mode="absolute", min_high_vol_abs=0.20, min_box_width=0.15)
    eng = BacktestEngine(
        portfolio_config=PortfolioConfig(initial_cash=1_000_000.0),
        execution_config=ExecutionConfig(enforce_lot_size=True),
        cost_config=CostConfig(market="HK", slippage_bps=5.0),
    )
    res_eng = eng.run(strat, data)
    assert len(res_eng.equity) == n
    assert res_eng.positions.iloc[-1, 0] == pytest.approx(0.0)
