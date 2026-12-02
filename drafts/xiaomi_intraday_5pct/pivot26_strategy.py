"""Xiaomi (1810.HK) Pivot-26 Strategy with Safety Buffer (-5% + -2% / +5% + 2%) & Uptrend Filter.

Rules:
- Pivot price: `pivot = 26.0` HKD (or optional causal dynamic pivot e.g. `SMA(60)` for long-horizon anti-anchoring test).
- Buy regime (price below pivot):
  * Mode `strict_7pct`: buy full target allocation when intraday drop hits `-(5% + 2%) = -7%` below reference
    (trigger <= pivot or ref < pivot).
  * Mode `two_tier_5_7`: staged safety-buffer orders — Tier 1 (50% capital) at `-5%`, Tier 2 (remaining 50% safety
    buffer) at `-7%`, both restricted to price below pivot (`< 26.0`).
- Sell regime (price above pivot + causal uptrend `prev_close > prev_sma20`):
  * Mode `strict_7pct`: sell 100% when intraday surge hits `+(5% + 2%) = +7%` above reference, price >= pivot,
    and prior close was in an uptrend (`close[t-1] > SMA(trend_window)[t-1]`).
  * Mode `two_tier_5_7`: staged exit — sell 50% at `+5%` and remaining 50% at `+7%` under the same above-pivot
    uptrend condition.
- Conservative anti-lookahead rules:
  * Uptrend condition strictly uses `t-1` close & `t-1` SMA (known before day t open).
  * Reference price is strictly known at/before day t open (`open[t]` or `close[t-1]`).
  * Gap-down buys fill at `min(open[t], trigger)`; gap-up sells fill at `max(open[t], trigger)`.
  * Never executes both buy and sell on the same daily bar.
  * Full HK market rules: 200-share board lot, 0.03% comm (min 3 HKD), 0.10% stamp duty both sides,
    0.0085% levies, 5 bps slippage.
"""

from __future__ import annotations

import math
from typing import Any, Literal

import numpy as np
import pandas as pd

from quantlab.backtest.costs import resolve_cost_schedule
from quantlab.backtest.engine import BacktestResult
from quantlab.config import CostConfig
from quantlab.data.symbols import get_symbol_info
from quantlab.strategies.base import StrategyData


def run_pivot_buffer_simulation(
    data: StrategyData,
    *,
    symbol: str = "1810.HK",
    pivot_price: float | None = 26.0,
    dynamic_pivot_window: int | None = None,
    base_pct: float = 0.05,
    buffer_pct: float = 0.02,
    order_mode: Literal["strict_7pct", "two_tier_5_7"] = "strict_7pct",
    reference: Literal["open", "prev_close"] = "prev_close",
    trend_window: int = 20,
    require_uptrend_for_sell: bool = True,
    initial_cash: float = 1_000_000.0,
    cash_buffer: float = 0.02,
    cost_config: CostConfig | None = None,
    eval_start_date: str | None = None,
) -> BacktestResult:
    """Simulate the Pivot + Safety-Buffer + Uptrend strategy on daily OHLCV with causal warmup.

    Pass `eval_start_date` with extra earlier warmup rows in `data` so `SMA(trend_window)` (and optional
    `dynamic_pivot_window`) are fully warmed up on day 1 of the evaluation window without any look-ahead!
    """
    cost_cfg = cost_config or CostConfig(
        market="HK",
        commission_rate=0.0003,
        min_commission=3.0,
        stamp_duty_buy=0.0010,
        stamp_duty_sell=0.0010,
        transfer_fee_rate=0.000085,
        slippage_bps=5.0,
    )
    info = get_symbol_info(symbol)
    sched = resolve_cost_schedule(symbol, cost_cfg)

    full_dates = data.dates
    full_close = data.close[symbol]
    # Strictly causal indicators shifted by 1 so day t only sees data up to day t-1 close
    sma_trend = full_close.rolling(trend_window, min_periods=trend_window).mean().shift(1)
    prev_close_s = full_close.shift(1)
    if dynamic_pivot_window is not None:
        pivot_s = full_close.rolling(dynamic_pivot_window, min_periods=dynamic_pivot_window).mean().shift(1)
    else:
        pivot_s = pd.Series(float(pivot_price or 26.0), index=full_dates)

    # Slice to evaluation window AFTER computing strictly causal warmup indicators
    if eval_start_date is not None:
        mask = full_dates >= pd.Timestamp(eval_start_date)
    else:
        mask = pd.Series(True, index=full_dates).to_numpy()

    dates = full_dates[mask]
    n = len(dates)
    adj_o = data.open[symbol].loc[dates].to_numpy(dtype=float)
    adj_h = data.high[symbol].loc[dates].to_numpy(dtype=float)
    adj_l = data.low[symbol].loc[dates].to_numpy(dtype=float)
    adj_c = data.close[symbol].loc[dates].to_numpy(dtype=float)
    adj_f = data.adj_factor[symbol].loc[dates].to_numpy(dtype=float)
    susp = data.is_suspended[symbol].loc[dates].to_numpy(dtype=bool)
    prev_c = prev_close_s.loc[dates].to_numpy(dtype=float)
    prev_sma = sma_trend.loc[dates].to_numpy(dtype=float)
    piv_arr = pivot_s.loc[dates].to_numpy(dtype=float)

    cash = float(initial_cash)
    units = 0.0
    avg_entry_px = 0.0
    entry_idx = -1
    entry_fees_acc = 0.0
    tier1_bought = False
    tier2_bought = False
    tier1_sold = False

    eq_arr = np.zeros(n, dtype=float)
    cash_arr = np.zeros(n, dtype=float)
    pos_arr = np.zeros(n, dtype=float)
    wt_arr = np.zeros(n, dtype=float)

    orders: list[dict[str, Any]] = []
    trades: list[dict[str, Any]] = []

    def _exec_buy(t_idx: int, exec_px: float, target_cash_frac: float, reason: str) -> bool:
        nonlocal cash, units, avg_entry_px, entry_idx, entry_fees_acc
        fill_px = sched.effective_price(exec_px, "buy")
        # Compute budget relative to current equity or remaining cash
        cur_eq = cash + units * exec_px
        budget = min(cash * (1.0 - cash_buffer), cur_eq * target_cash_frac * (1.0 - cash_buffer))
        var_rate = (
            sched.commission_rate + sched.stamp_duty_buy + sched.transfer_fee_rate
        ) * sched.cost_multiplier
        max_gross = max(
            0.0, (budget - sched.min_commission * sched.cost_multiplier) / (1.0 + var_rate)
        )
        buy_u_raw = max_gross / fill_px
        raw_px = exec_px / max(adj_f[t_idx], 1e-12)
        real_shares = float(math.floor(((buy_u_raw * exec_px) / raw_px) / info.lot_size) * info.lot_size)
        if real_shares <= 0:
            return False
        buy_u = (real_shares * raw_px) / exec_px
        gross_val = buy_u * fill_px
        fees = sched.calculate_fees(gross_val, "buy")
        outflow = gross_val + fees["total_fee"]
        if outflow > cash + 1e-6:
            return False

        cash -= outflow
        old_u = units
        new_u = old_u + buy_u
        if old_u <= 1e-9:
            avg_entry_px = fill_px
            entry_idx = t_idx
        else:
            avg_entry_px = (old_u * avg_entry_px + buy_u * fill_px) / new_u
        units = new_u
        entry_fees_acc += fees["total_fee"]

        orders.append(
            {
                "date": dates[t_idx],
                "symbol": symbol,
                "side": "buy",
                "units": float(buy_u),
                "real_shares": float(real_shares),
                "exec_price": float(exec_px),
                "fill_price": float(fill_px),
                "gross_value": float(gross_val),
                "commission": float(fees["commission"]),
                "stamp_duty": float(fees["stamp_duty"]),
                "transfer_fee": float(fees["transfer_fee"]),
                "total_fee": float(fees["total_fee"]),
                "slippage_cost": float(buy_u * max(0.0, fill_px - exec_px)),
                "market": "HK",
                "reason": reason,
            }
        )
        return True

    def _exec_sell(t_idx: int, exec_px: float, sell_fraction: float, reason: str) -> bool:
        nonlocal cash, units, avg_entry_px, entry_idx, entry_fees_acc
        if units <= 1e-9:
            return False
        is_full = sell_fraction >= 0.999
        raw_px = exec_px / max(adj_f[t_idx], 1e-12)
        req_u = units if is_full else units * sell_fraction
        real_shares_req = (req_u * exec_px) / raw_px
        if is_full:
            real_shares = real_shares_req
            sell_u = units
        else:
            real_shares = float(math.floor(real_shares_req / info.lot_size) * info.lot_size)
            if real_shares <= 0:
                return False
            sell_u = min(units, (real_shares * raw_px) / exec_px)

        fill_px = sched.effective_price(exec_px, "sell")
        gross_val = sell_u * fill_px
        fees = sched.calculate_fees(gross_val, "sell")
        cash += gross_val - fees["total_fee"]

        prop = min(1.0, sell_u / max(units, 1e-12))
        alloc_entry_fee = entry_fees_acc * prop
        gross_pnl = (fill_px - avg_entry_px) * sell_u
        tot_fees = alloc_entry_fee + fees["total_fee"]
        net_pnl = gross_pnl - tot_fees
        ret_pct = net_pnl / (avg_entry_px * sell_u) if avg_entry_px * sell_u > 0 else 0.0
        e_dt = dates[entry_idx] if entry_idx >= 0 else dates[t_idx]

        trades.append(
            {
                "symbol": symbol,
                "entry_date": e_dt,
                "exit_date": dates[t_idx],
                "holding_days": int((dates[t_idx] - e_dt).days),
                "entry_price": float(avg_entry_px),
                "exit_price": float(fill_px),
                "units": float(sell_u),
                "gross_pnl": float(gross_pnl),
                "fees": float(tot_fees),
                "net_pnl": float(net_pnl),
                "return_pct": float(ret_pct),
            }
        )
        orders.append(
            {
                "date": dates[t_idx],
                "symbol": symbol,
                "side": "sell",
                "units": float(sell_u),
                "real_shares": float(real_shares),
                "exec_price": float(exec_px),
                "fill_price": float(fill_px),
                "gross_value": float(gross_val),
                "commission": float(fees["commission"]),
                "stamp_duty": float(fees["stamp_duty"]),
                "transfer_fee": float(fees["transfer_fee"]),
                "total_fee": float(fees["total_fee"]),
                "slippage_cost": float(sell_u * max(0.0, exec_px - fill_px)),
                "market": "HK",
                "reason": reason,
            }
        )

        units = max(0.0, units - sell_u)
        entry_fees_acc = max(0.0, entry_fees_acc - alloc_entry_fee)
        if units <= 1e-9:
            units = 0.0
            avg_entry_px = 0.0
            entry_idx = -1
            entry_fees_acc = 0.0
        return True

    full_pct = base_pct + buffer_pct  # e.g. 0.05 + 0.02 = 0.07

    for t in range(n):
        if not susp[t] and np.isfinite(adj_o[t]) and np.isfinite(adj_c[t]) and np.isfinite(piv_arr[t]):
            ref_px = adj_o[t] if reference == "open" else prev_c[t]
            piv = piv_arr[t]

            if np.isfinite(ref_px) and ref_px > 0:
                in_uptrend = True
                if require_uptrend_for_sell:
                    in_uptrend = bool(np.isfinite(prev_sma[t]) and np.isfinite(prev_c[t]) and (prev_c[t] > prev_sma[t]))

                acted_buy = False

                # --- BUY SIDE: below pivot price ---
                if order_mode == "strict_7pct":
                    trig_buy = ref_px * (1.0 - full_pct)
                    exec_buy_px = min(adj_o[t], trig_buy)
                    if units <= 1e-9 and adj_l[t] <= trig_buy and exec_buy_px < piv:
                        if _exec_buy(t, exec_buy_px, 1.0, f"below_pivot_drop_{full_pct:.0%}"):
                            acted_buy = True
                else:
                    # Two-tier staged safety-buffer buys: Tier 1 at -5% (50%), Tier 2 at -7% (remaining 50%)
                    trig_b1 = ref_px * (1.0 - base_pct)
                    trig_b2 = ref_px * (1.0 - full_pct)
                    exec_b1 = min(adj_o[t], trig_b1)
                    exec_b2 = min(adj_o[t], trig_b2)
                    if (not tier1_bought) and adj_l[t] <= trig_b1 and exec_b1 < piv:
                        if _exec_buy(t, exec_b1, 0.50, f"below_pivot_tier1_drop_{base_pct:.0%}"):
                            tier1_bought = True
                            tier1_sold = False
                            acted_buy = True
                    if (not tier2_bought) and adj_l[t] <= trig_b2 and exec_b2 < piv:
                        if _exec_buy(t, exec_b2, 1.00, f"below_pivot_tier2_drop_{full_pct:.0%}"):
                            tier2_bought = True
                            tier1_sold = False
                            acted_buy = True

                # --- SELL SIDE: above pivot price + uptrend (never same day as buy) ---
                if (not acted_buy) and units > 1e-9 and in_uptrend:
                    if order_mode == "strict_7pct":
                        trig_sell = ref_px * (1.0 + full_pct)
                        exec_sell_px = max(adj_o[t], trig_sell)
                        if adj_h[t] >= trig_sell and exec_sell_px >= piv:
                            _exec_sell(t, exec_sell_px, 1.0, f"above_pivot_uptrend_surge_{full_pct:.0%}")
                    else:
                        trig_s1 = ref_px * (1.0 + base_pct)
                        trig_s2 = ref_px * (1.0 + full_pct)
                        exec_s1 = max(adj_o[t], trig_s1)
                        exec_s2 = max(adj_o[t], trig_s2)
                        # If +7% hit directly above pivot, liquidate remaining position cleanly
                        if adj_h[t] >= trig_s2 and exec_s2 >= piv:
                            if not tier1_sold and adj_h[t] >= trig_s1 and exec_s1 >= piv:
                                # Tier 1 fills at +5% (50%), Tier 2 fills at +7% (remaining 100%)
                                _exec_sell(t, exec_s1, 0.50, f"above_pivot_tier1_surge_{base_pct:.0%}")
                                _exec_sell(t, exec_s2, 1.00, f"above_pivot_tier2_surge_{full_pct:.0%}")
                            else:
                                _exec_sell(t, exec_s2, 1.00, f"above_pivot_tier2_surge_{full_pct:.0%}")
                            tier1_bought = False
                            tier2_bought = False
                            tier1_sold = False
                        elif (not tier1_sold) and adj_h[t] >= trig_s1 and exec_s1 >= piv:
                            if _exec_sell(t, exec_s1, 0.50, f"above_pivot_tier1_surge_{base_pct:.0%}"):
                                tier1_sold = True

        mtm = adj_c[t] if np.isfinite(adj_c[t]) else 0.0
        tot_eq = cash + units * mtm
        eq_arr[t] = tot_eq
        cash_arr[t] = cash
        pos_arr[t] = units
        wt_arr[t] = (units * mtm / tot_eq) if tot_eq > 0 else 0.0

    equity = pd.Series(eq_arr, index=dates, name="equity")
    returns = equity.pct_change().fillna(0.0).rename("returns")
    cash_s = pd.Series(cash_arr, index=dates, name="cash")
    pos_df = pd.DataFrame({symbol: pos_arr}, index=dates)
    wt_df = pd.DataFrame({symbol: wt_arr}, index=dates)

    orders_df = pd.DataFrame(
        orders,
        columns=[
            "date", "symbol", "side", "units", "real_shares", "exec_price", "fill_price",
            "gross_value", "commission", "stamp_duty", "transfer_fee", "total_fee",
            "slippage_cost", "market", "reason",
        ],
    )
    trades_df = pd.DataFrame(
        trades,
        columns=[
            "symbol", "entry_date", "exit_date", "holding_days", "entry_price",
            "exit_price", "units", "gross_pnl", "fees", "net_pnl", "return_pct",
        ],
    )

    bm_eq = None
    bm_ret = None
    if data.benchmark is not None and not data.benchmark.empty:
        bm = data.benchmark.reindex(dates).ffill().bfill()
        bm_eq = (bm / float(bm.iloc[0])) * initial_cash
        bm_ret = bm_eq.pct_change().fillna(0.0)

    piv_label = f"sma{dynamic_pivot_window}" if dynamic_pivot_window else f"fixed{pivot_price:g}"
    return BacktestResult(
        strategy_name=f"xiaomi_pivot_{piv_label}_{order_mode}_{reference}",
        params={
            "pivot_price": pivot_price,
            "dynamic_pivot_window": dynamic_pivot_window,
            "base_pct": base_pct,
            "buffer_pct": buffer_pct,
            "order_mode": order_mode,
            "reference": reference,
            "trend_window": trend_window,
            "require_uptrend_for_sell": require_uptrend_for_sell,
        },
        equity=equity,
        returns=returns,
        cash=cash_s,
        positions=pos_df,
        weights=wt_df,
        target_weights=wt_df,
        orders=orders_df,
        trades=trades_df,
        benchmark_equity=bm_eq,
        benchmark_returns=bm_ret,
        execution_stats={"engine": "pivot_buffer_sim", "order_count": len(orders_df), "closed_trade_count": len(trades_df)},
        close_prices=data.close.loc[dates],
    )
