"""Tests for BacktestEngine realism: anti-lookahead, CN/HK costs, lots, price limits, suspensions, VBT."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quantlab.backtest.constraints import (
    is_limit_down_locked,
    is_limit_up_locked,
    round_to_lot_size,
)
from quantlab.backtest.costs import resolve_cost_schedule
from quantlab.backtest.engine import BacktestEngine
from quantlab.config import CostConfig, ExecutionConfig, PortfolioConfig
from quantlab.strategies.base import FunctionStrategy, StrategyData, get_strategy


def _simple_single_stock_data(
    symbol: str,
    opens: list[float],
    closes: list[float],
    *,
    highs: list[float] | None = None,
    lows: list[float] | None = None,
    volumes: list[float] | None = None,
) -> StrategyData:
    n = len(closes)
    dates = pd.bdate_range("2023-01-03", periods=n)
    o = np.asarray(opens, dtype=float)
    c = np.asarray(closes, dtype=float)
    h = np.asarray(highs, dtype=float) if highs is not None else np.maximum(o, c)
    l = np.asarray(lows, dtype=float) if lows is not None else np.minimum(o, c)
    v = np.asarray(volumes, dtype=float) if volumes is not None else np.full(n, 1_000_000.0)
    susp = v <= 0

    def _df(arr: np.ndarray) -> pd.DataFrame:
        return pd.DataFrame({symbol: arr}, index=dates)

    return StrategyData(
        open=_df(o),
        high=_df(h),
        low=_df(l),
        close=_df(c),
        volume=_df(v),
        raw_open=_df(o),
        raw_high=_df(h),
        raw_low=_df(l),
        raw_close=_df(c),
        adj_factor=_df(np.ones(n)),
        is_suspended=_df(susp).astype(bool),
    )


def test_cn_and_hk_cost_schedules():
    cn = resolve_cost_schedule("600519.SH", CostConfig(market="AUTO", slippage_bps=5.0))
    # Small order hits 5 CNY min commission; buy has 0 stamp duty
    buy_small = cn.calculate_fees(5_000.0, "buy")
    assert buy_small["commission"] == pytest.approx(5.0)
    assert buy_small["stamp_duty"] == pytest.approx(0.0)

    # Large sell pays 0.025% comm + 0.05% stamp duty + 0.001% transfer fee
    sell_large = cn.calculate_fees(100_000.0, "sell")
    assert sell_large["commission"] == pytest.approx(25.0)
    assert sell_large["stamp_duty"] == pytest.approx(50.0)
    assert sell_large["transfer_fee"] == pytest.approx(1.0)
    assert sell_large["total_fee"] == pytest.approx(76.0)

    # HK pays 0.10% stamp duty on BOTH buy and sell
    hk = resolve_cost_schedule("0700.HK", CostConfig(market="AUTO", slippage_bps=5.0))
    hk_buy = hk.calculate_fees(100_000.0, "buy")
    hk_sell = hk.calculate_fees(100_000.0, "sell")
    assert hk_buy["stamp_duty"] == pytest.approx(100.0)
    assert hk_sell["stamp_duty"] == pytest.approx(100.0)
    assert hk.effective_price(100.0, "buy") == pytest.approx(100.05)
    assert hk.effective_price(100.0, "sell") == pytest.approx(99.95)


def test_next_open_execution_and_no_lookahead():
    """Signal emitted at EOD t=1 must execute on day t=2 OPEN, never day t=1 close."""
    data = _simple_single_stock_data(
        "600036.SH",
        opens=[10.0, 10.0, 11.0, 12.0, 12.0],
        closes=[10.0, 10.5, 11.5, 12.5, 13.0],
    )

    def sig_fn(d: StrategyData) -> pd.DataFrame:
        s = pd.DataFrame(0.0, index=d.dates, columns=d.symbols)
        s.iloc[1] = 1.0  # EOD day 1 -> buy on day 2 open (11.0)
        s.iloc[2] = 1.0  # hold through day 3
        s.iloc[3] = 0.0  # EOD day 3 -> sell on day 4 open (12.0)
        return s

    strat = FunctionStrategy(sig_fn, name="test_timing")
    engine = BacktestEngine(
        portfolio_config=PortfolioConfig(initial_cash=100_000.0, cash_buffer=0.0),
        execution_config=ExecutionConfig(
            execution_price="next_open", enforce_lot_size=True, enforce_price_limits=False
        ),
        cost_config=CostConfig(market="CN", slippage_bps=0.0, cost_multiplier=0.0),
    )
    res = engine.run(strat, data)

    assert len(res.orders) == 2
    buy_ord = res.orders.iloc[0]
    sell_ord = res.orders.iloc[1]
    assert buy_ord["date"] == data.dates[2]
    assert buy_ord["exec_price"] == pytest.approx(11.0)
    # 100,000 / 11.0 = 9090.9 -> floored to 9000 shares (100-share lots!)
    assert buy_ord["real_shares"] == pytest.approx(9000.0)
    assert sell_ord["date"] == data.dates[4]
    assert sell_ord["exec_price"] == pytest.approx(12.0)
    # Exact PnL: 9000 * (12.0 - 11.0) = +9000
    assert res.equity.iloc[-1] == pytest.approx(109_000.0)


def test_price_limit_blocks_locked_limit_up_and_down():
    # Day 0 close = 10.0; Day 1 opens locked at limit-up 11.0 (open=high=low=close=11.0)
    # Day 2 normal open 11.0 -> buy fills here
    # Day 3 opens locked at limit-down 9.9 (open=high=low=close=9.9) -> sell blocked!
    # Day 4 normal open 9.5 -> sell fills here
    data = _simple_single_stock_data(
        "600036.SH",
        opens=[10.0, 11.0, 11.0, 9.9, 9.5],
        closes=[10.0, 11.0, 11.0, 9.9, 9.5],
        highs=[10.0, 11.0, 11.2, 9.9, 9.8],
        lows=[10.0, 11.0, 10.8, 9.9, 9.4],
    )
    assert is_limit_up_locked(11.0, 11.0, 11.0, 10.0, 0.10) is True
    assert is_limit_down_locked(9.9, 9.9, 9.9, 11.0, 0.10) is True
    assert round_to_lot_size(255.0, 100) == 200.0
    assert round_to_lot_size(-155.0, 100, is_full_liquidation=True) == -155.0

    def sig_fn(d: StrategyData) -> pd.DataFrame:
        s = pd.DataFrame(0.0, index=d.dates, columns=d.symbols)
        s.iloc[0] = 1.0  # tries to buy day 1 (limit-up locked -> blocked!)
        s.iloc[1] = 1.0  # tries to buy day 2 (normal -> fills!)
        s.iloc[2] = 0.0  # tries to sell day 3 (limit-down locked -> blocked!)
        s.iloc[3] = 0.0  # tries to sell day 4 (normal -> fills!)
        return s

    engine = BacktestEngine(
        portfolio_config=PortfolioConfig(initial_cash=100_000.0),
        execution_config=ExecutionConfig(enforce_price_limits=True, enforce_lot_size=True),
        cost_config=CostConfig(market="CN", slippage_bps=0.0, cost_multiplier=0.0),
    )
    res = engine.run(FunctionStrategy(sig_fn), data)
    assert res.execution_stats["blocked"]["limit_up"] == 1
    assert res.execution_stats["blocked"]["limit_down"] == 1
    assert res.orders.iloc[0]["date"] == data.dates[2]
    assert res.orders.iloc[1]["date"] == data.dates[4]


def test_suspension_and_delisting_liquidation():
    data = _simple_single_stock_data(
        "600036.SH",
        opens=[10.0, 10.0, 10.0, 10.0, 10.0],
        closes=[10.0, 10.0, 10.0, 10.0, 10.0],
        volumes=[1e6, 0.0, 1e6, 1e6, 1e6],  # suspended on day 1
    )

    def always_long(d: StrategyData) -> pd.DataFrame:
        return pd.DataFrame(1.0, index=d.dates, columns=d.symbols)

    engine = BacktestEngine(
        portfolio_config=PortfolioConfig(initial_cash=50_000.0),
        execution_config=ExecutionConfig(enforce_suspensions=True, enforce_lot_size=True),
        cost_config=CostConfig(cost_multiplier=0.0, slippage_bps=0.0),
    )
    res = engine.run(
        FunctionStrategy(always_long),
        data,
        delist_dates={"600036.SH": data.dates[3]},
    )
    # Day 1 buy blocked by suspension; buys on day 2; forced liquidation on delist day 3
    assert res.execution_stats["blocked"]["suspended"] >= 1
    assert res.execution_stats["blocked"]["delist_liquidations"] == 1
    assert res.positions.iloc[3, 0] == pytest.approx(0.0)


def test_vectorbt_fast_mode_and_companion_conversion(multi_stock_strategy_data: StrategyData):
    strat = get_strategy("dual_ma", fast_window=10, slow_window=30)

    # 1. Realistic mode -> companion VectorBT Portfolio
    eng_real = BacktestEngine(
        portfolio_config=PortfolioConfig(initial_cash=1_000_000.0, rebalance_freq="weekly"),
        execution_config=ExecutionConfig(use_vectorbt_fast=False),
        cost_config=CostConfig(market="AUTO", slippage_bps=5.0),
    )
    res_real = eng_real.run(strat, multi_stock_strategy_data)
    pf = res_real.to_vectorbt_portfolio()
    assert pf is not None
    assert len(pf.value()) == len(multi_stock_strategy_data.dates)

    # 2. VectorBT fast mode directly
    eng_vbt = BacktestEngine(
        portfolio_config=PortfolioConfig(initial_cash=1_000_000.0, rebalance_freq="weekly"),
        execution_config=ExecutionConfig(use_vectorbt_fast=True),
        cost_config=CostConfig(market="AUTO", slippage_bps=5.0),
    )
    res_vbt = eng_vbt.run(strat, multi_stock_strategy_data)
    assert res_vbt.execution_stats["engine"] == "vectorbt_fast"
    assert res_vbt.vbt_portfolio is not None
    assert len(res_vbt.equity) == len(multi_stock_strategy_data.dates)
