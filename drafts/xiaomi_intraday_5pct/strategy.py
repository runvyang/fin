"""Xiaomi (1810.HK) Intraday -5% Buy / +5% Sell Strategy & Intraday Limit-Order Simulator.

Implements three strictly defined, leak-free variants for fair research comparison:
1. `xiaomi_drop_surge` (return_mode="open_to_close"):
   - Signal computed at EOD t from true intraday move `(close[t] / open[t] - 1)`:
     * Flat & intraday move <= -drop_pct -> buy at next session open (t+1 open)
     * Long & intraday move >= +surge_pct -> sell at next session open (t+1 open)
2. `xiaomi_drop_surge` (return_mode="close_to_close"):
   - Signal computed at EOD t from daily change `(close[t] / close[t-1] - 1)`:
     * Flat & daily move <= -drop_pct -> buy at next session open (t+1 open)
     * Long & daily move >= +surge_pct -> sell at next session open (t+1 open)
3. `run_intraday_limit_simulation(...)`:
   - Simulates resting intraday conditional limit/stop orders using daily OHLC:
     * Flat: resting buy trigger at `ref_price * (1 - drop_pct)`. Fills on day t if `low[t] <= trigger`,
       at `min(open[t], trigger)` (conservatively accounting for gap-down opens!).
     * Long: resting sell trigger at `ref_price * (1 + surge_pct)`. Fills on day t if `high[t] >= trigger`,
       at `max(open[t], trigger)` (accounting for gap-up opens!).
     * Conservative anti-lookahead rule: never allows both a buy and sell on the same daily bar
       (since daily OHLC does not reveal whether low or high occurred first).
     * Applies full HK market rules: 200-share board lot, 0.03% comm (min 3 HKD), 0.10% stamp duty
       both sides, 0.0085% levies, and 5 bps slippage.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from quantlab.backtest.costs import resolve_cost_schedule
from quantlab.backtest.engine import BacktestResult
from quantlab.config import CostConfig
from quantlab.data.symbols import get_symbol_info
from quantlab.strategies.base import BaseStrategy, StrategyData, StrategyOutput, strategy


@strategy("xiaomi_drop_surge")
class XiaomiDropSurgeStrategy(BaseStrategy):
    """Stateful contrarian/mean-reversion strategy: buy on >=drop_pct drop, sell on >=surge_pct surge.

    Signals are evaluated at end-of-day t and executed by BacktestEngine at t+1 open (zero look-ahead).
    """

    name = "xiaomi_drop_surge"
    default_params: dict[str, Any] = {
        "drop_pct": 0.05,
        "surge_pct": 0.05,
        "return_mode": "open_to_close",  # "open_to_close" (true intraday) or "close_to_close" (daily)
        "stop_loss_pct": None,  # Optional trailing/entry stop loss (None = pure rule as requested)
    }

    def validate_params(self) -> None:
        if float(self.params["drop_pct"]) <= 0 or float(self.params["surge_pct"]) <= 0:
            raise ValueError("drop_pct and surge_pct must be strictly positive")
        if self.params["return_mode"] not in ("open_to_close", "close_to_close"):
            raise ValueError("return_mode must be 'open_to_close' or 'close_to_close'")

    def generate_signals(self, data: StrategyData) -> StrategyOutput:
        drop_pct = float(self.params["drop_pct"])
        surge_pct = float(self.params["surge_pct"])
        mode = str(self.params["return_mode"])
        stop_loss = self.params.get("stop_loss_pct")

        if mode == "open_to_close":
            move_df = (data.close / data.open) - 1.0
        else:
            move_df = data.close.pct_change()

        signals = pd.DataFrame(0.0, index=data.dates, columns=data.symbols)

        for sym in data.symbols:
            mv = move_df[sym].to_numpy(dtype=float)
            cl = data.close[sym].to_numpy(dtype=float)
            pos = np.zeros(len(mv), dtype=float)
            holding = False
            entry_ref = 0.0

            for i in range(len(mv)):
                r = mv[i]
                if not np.isfinite(r):
                    pos[i] = 1.0 if holding else 0.0
                    continue

                if not holding:
                    if r <= -drop_pct:
                        holding = True
                        entry_ref = cl[i]
                else:
                    hit_surge = r >= surge_pct
                    hit_stop = (
                        stop_loss is not None
                        and entry_ref > 0
                        and (cl[i] / entry_ref - 1.0) <= -float(stop_loss)
                    )
                    if hit_surge or hit_stop:
                        holding = False
                        entry_ref = 0.0

                pos[i] = 1.0 if holding else 0.0

            signals[sym] = pos

        return StrategyOutput(
            signals=signals,
            signal_type="position",
            metadata={"params": dict(self.params)},
        )


def run_intraday_limit_simulation(
    data: StrategyData,
    *,
    symbol: str = "1810.HK",
    drop_pct: float = 0.05,
    surge_pct: float = 0.05,
    reference: str = "open",  # "open" (true intraday vs today's open) or "prev_close" (vs yesterday's close)
    initial_cash: float = 1_000_000.0,
    cash_buffer: float = 0.02,
    cost_config: CostConfig | None = None,
) -> BacktestResult:
    """Simulate resting intraday conditional orders (buy at -drop_pct, sell at +surge_pct) on daily OHLC.

    Conservative anti-leakage conventions:
    - Reference price is strictly known at or before market open (`open[t]` or `close[t-1]`).
    - Buy trigger = `ref * (1 - drop_pct)`. Fills on day t iff `low[t] <= buy_trigger` at
      `exec_price = min(open[t], buy_trigger)` (gap-down fills at open, not unrealistically better).
    - Sell trigger = `ref * (1 + surge_pct)`. Fills on day t iff `high[t] >= sell_trigger` at
      `exec_price = max(open[t], sell_trigger)` (gap-up fills at open).
    - Never buys AND sells on the same day (daily bars cannot prove which extreme occurred first).
    - Enforces exact HK board lot (200 shares for 1810.HK), commissions, two-sided stamp duty, levies, slippage.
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

    dates = data.dates
    n = len(dates)
    adj_o = data.open[symbol].to_numpy(dtype=float)
    adj_h = data.high[symbol].to_numpy(dtype=float)
    adj_l = data.low[symbol].to_numpy(dtype=float)
    adj_c = data.close[symbol].to_numpy(dtype=float)
    raw_c = data.raw_close[symbol].to_numpy(dtype=float)
    adj_f = data.adj_factor[symbol].to_numpy(dtype=float)
    susp = data.is_suspended[symbol].to_numpy(dtype=bool)

    cash = float(initial_cash)
    units = 0.0
    avg_entry_px = 0.0
    entry_idx = -1
    entry_fee = 0.0

    eq_arr = np.zeros(n, dtype=float)
    cash_arr = np.zeros(n, dtype=float)
    pos_arr = np.zeros(n, dtype=float)
    wt_arr = np.zeros(n, dtype=float)

    orders: list[dict[str, Any]] = []
    trades: list[dict[str, Any]] = []
    same_day_both_triggers = 0

    for t in range(n):
        dt = dates[t]
        if not susp[t] and np.isfinite(adj_o[t]) and np.isfinite(adj_c[t]) and adj_c[t] > 0:
            if reference == "open":
                ref_px = adj_o[t]
            else:
                ref_px = adj_c[t - 1] if t > 0 else np.nan

            if np.isfinite(ref_px) and ref_px > 0:
                buy_trig = ref_px * (1.0 - drop_pct)
                sell_trig = ref_px * (1.0 + surge_pct)
                hit_buy = adj_l[t] <= buy_trig
                hit_sell = adj_h[t] >= sell_trig

                if hit_buy and hit_sell:
                    same_day_both_triggers += 1

                if units <= 1e-9 and hit_buy:
                    # Execute BUY at min(open, trigger)
                    exec_px = min(adj_o[t], buy_trig)
                    fill_px = sched.effective_price(exec_px, "buy")
                    investable_cash = cash * (1.0 - cash_buffer)
                    var_rate = (
                        sched.commission_rate + sched.stamp_duty_buy + sched.transfer_fee_rate
                    ) * sched.cost_multiplier
                    max_gross = max(
                        0.0, (investable_cash - sched.min_commission * sched.cost_multiplier) / (1.0 + var_rate)
                    )
                    buy_u_raw = max_gross / fill_px
                    # Convert to real unadjusted shares and floor to HK board lot (200)
                    raw_px = exec_px / max(adj_f[t], 1e-12)
                    real_shares_est = (buy_u_raw * exec_px) / raw_px
                    real_shares = float(math.floor(real_shares_est / info.lot_size) * info.lot_size)
                    if real_shares > 0:
                        buy_u = (real_shares * raw_px) / exec_px
                        gross_val = buy_u * fill_px
                        fees = sched.calculate_fees(gross_val, "buy")
                        outflow = gross_val + fees["total_fee"]
                        if outflow <= cash + 1e-6:
                            cash -= outflow
                            units = buy_u
                            avg_entry_px = fill_px
                            entry_idx = t
                            entry_fee = fees["total_fee"]
                            orders.append(
                                {
                                    "date": dt,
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
                                    "reason": f"intraday_drop_{drop_pct:.0%}",
                                }
                            )

                elif units > 1e-9 and hit_sell:
                    # Execute SELL at max(open, trigger)
                    exec_px = max(adj_o[t], sell_trig)
                    fill_px = sched.effective_price(exec_px, "sell")
                    gross_val = units * fill_px
                    fees = sched.calculate_fees(gross_val, "sell")
                    cash += gross_val - fees["total_fee"]

                    gross_pnl = (fill_px - avg_entry_px) * units
                    tot_fees = entry_fee + fees["total_fee"]
                    net_pnl = gross_pnl - tot_fees
                    ret_pct = net_pnl / (avg_entry_px * units) if avg_entry_px * units > 0 else 0.0
                    e_dt = dates[entry_idx] if entry_idx >= 0 else dt

                    raw_px = exec_px / max(adj_f[t], 1e-12)
                    real_shares = (units * exec_px) / raw_px

                    trades.append(
                        {
                            "symbol": symbol,
                            "entry_date": e_dt,
                            "exit_date": dt,
                            "holding_days": int((dt - e_dt).days),
                            "entry_price": float(avg_entry_px),
                            "exit_price": float(fill_px),
                            "units": float(units),
                            "gross_pnl": float(gross_pnl),
                            "fees": float(tot_fees),
                            "net_pnl": float(net_pnl),
                            "return_pct": float(ret_pct),
                        }
                    )
                    orders.append(
                        {
                            "date": dt,
                            "symbol": symbol,
                            "side": "sell",
                            "units": float(units),
                            "real_shares": float(real_shares),
                            "exec_price": float(exec_px),
                            "fill_price": float(fill_px),
                            "gross_value": float(gross_val),
                            "commission": float(fees["commission"]),
                            "stamp_duty": float(fees["stamp_duty"]),
                            "transfer_fee": float(fees["transfer_fee"]),
                            "total_fee": float(fees["total_fee"]),
                            "slippage_cost": float(units * max(0.0, exec_px - fill_px)),
                            "market": "HK",
                            "reason": f"intraday_surge_{surge_pct:.0%}",
                        }
                    )
                    units = 0.0
                    avg_entry_px = 0.0
                    entry_idx = -1
                    entry_fee = 0.0

        mtm = adj_c[t] if np.isfinite(adj_c[t]) else (raw_c[t] if np.isfinite(raw_c[t]) else 0.0)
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

    return BacktestResult(
        strategy_name=f"xiaomi_intraday_limit_{reference}",
        params={"drop_pct": drop_pct, "surge_pct": surge_pct, "reference": reference},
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
        execution_stats={
            "engine": "intraday_limit_sim",
            "order_count": len(orders_df),
            "closed_trade_count": len(trades_df),
            "same_day_both_triggers_days": same_day_both_triggers,
        },
        close_prices=data.close,
    )
