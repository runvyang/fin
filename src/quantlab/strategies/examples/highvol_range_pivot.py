"""High-Volatility Sideways Dynamic-Pivot Strategy with 60-Day Top-3 Triggers & 30% Slope Safety Buffer.

Implements both:
1. `HighVolRangePivotStrategy` (`@strategy("highvol_range_pivot")`):
   Standard QuantLab `BaseStrategy` for daily `next_open` backtesting and `run_validation_suite`.
2. `run_highvol_range_limit_sim(...)`:
   Pre-market conditional limit-order simulator (single-stock and multi-stock portfolios) that places
   strictly causal limit orders at `top3_drop * (1 + buffer_ratio)` below the dynamic pivot and
   `top3_surge * (1 + buffer_ratio)` above the dynamic pivot, exiting unconditionally when a held stock
   leaves `HIGH_VOL + SIDEWAYS`.
"""

from __future__ import annotations

import math
from typing import Any, Literal

import numpy as np
import pandas as pd

from quantlab.backtest.constraints import is_limit_down_locked, is_limit_up_locked
from quantlab.backtest.costs import resolve_cost_schedule
from quantlab.backtest.engine import BacktestResult
from quantlab.config import CostConfig
from quantlab.data.symbols import get_symbol_info
from quantlab.strategies.base import BaseStrategy, StrategyData, StrategyOutput, strategy
from quantlab.strategies.regime_classifier import (
    StockRegimePanel,
    classify_stock_regimes,
)


def compute_effective_buffer_ratio(
    short_slope_z: float,
    side: Literal["buy", "sell"],
    *,
    base_buffer_ratio: float = 0.30,
    slope_adaptive: bool = False,
) -> float:
    """Compute safety buffer multiplier (default 0.30, optionally modulated by short-term slope)."""
    if not slope_adaptive or not np.isfinite(short_slope_z):
        return float(base_buffer_ratio)
    if side == "buy":
        # Steeper negative slope -> wider downward safety buffer in [0.5x, 1.5x] of base_buffer_ratio
        scale = float(np.clip(1.0 - 0.5 * short_slope_z, 0.5, 1.5))
    else:
        # Steeper positive slope -> wider upward safety buffer to avoid selling too early
        scale = float(np.clip(1.0 + 0.5 * short_slope_z, 0.5, 1.5))
    return float(base_buffer_ratio * scale)


@strategy("highvol_range_pivot")
class HighVolRangePivotStrategy(BaseStrategy):
    """High-volatility sideways mean-reversion around dynamic pivot with 60-day Top-3 extremes.

    Rules (strictly causal, signals at EOD t -> executed by BacktestEngine at t+1 open):
    - Regime filter: active ONLY when `HIGH_VOL + SIDEWAYS`.
    - Buy: flat & `HIGH_VOL + SIDEWAYS` & `close < pivot` & `daily_ret <= top3_drop(t-1) * eod_buffer_mult`.
    - Sell: holding & `HIGH_VOL + SIDEWAYS` & `close >= pivot` & `daily_ret >= top3_surge(t-1) * eod_buffer_mult`.
    - Risk/Regime exit: NO extra hard stop-loss; exits unconditionally whenever `not HIGH_VOL + SIDEWAYS`.
    """

    name = "highvol_range_pivot"
    default_params: dict[str, Any] = {
        "window": 60,
        "vol_mode": "auto",
        "vol_top_pct": 0.40,
        "min_high_vol_cs": 0.32,
        "min_high_vol_abs": 0.35,
        "min_box_width": 0.18,
        "er_trend_threshold": 0.25,
        "r2_trend_threshold": 0.45,
        "net_ret_trend_threshold": 0.12,
        "confirm_days": 3,
        "pivot_mode": "midpoint",
        "extreme_rank_k": 3,
        "slope_window": 10,
        "buffer_ratio": 0.30,
        "apply_buffer_in_eod": False,  # False: EOD top-3 confirms entry; True: require (1+buffer) at close too
        "slope_adaptive": False,
    }

    def validate_params(self) -> None:
        if int(self.params["window"]) < 10:
            raise ValueError("window must be >= 10")
        if int(self.params["extreme_rank_k"]) < 1:
            raise ValueError("extreme_rank_k must be >= 1")
        if float(self.params["buffer_ratio"]) < 0.0:
            raise ValueError("buffer_ratio must be >= 0")

    def compute_regime_panel(self, data: StrategyData) -> StockRegimePanel:
        return classify_stock_regimes(
            data,
            window=int(self.params["window"]),
            vol_mode=self.params["vol_mode"],
            vol_top_pct=float(self.params["vol_top_pct"]),
            min_high_vol_cs=float(self.params["min_high_vol_cs"]),
            min_high_vol_abs=float(self.params["min_high_vol_abs"]),
            min_box_width=float(self.params["min_box_width"]),
            er_trend_threshold=float(self.params["er_trend_threshold"]),
            r2_trend_threshold=float(self.params["r2_trend_threshold"]),
            net_ret_trend_threshold=float(self.params["net_ret_trend_threshold"]),
            confirm_days=int(self.params["confirm_days"]),
            pivot_mode=self.params["pivot_mode"],
            extreme_rank_k=int(self.params["extreme_rank_k"]),
            slope_window=int(self.params["slope_window"]),
        )

    def generate_signals(self, data: StrategyData) -> StrategyOutput:
        panel = self.compute_regime_panel(data)
        daily_ret = data.close.pct_change(fill_method=None)

        # Prior-day thresholds so day t's return is judged strictly against the previous 60 days
        prev_drop = panel.top_k_drop.shift(1)
        prev_surge = panel.top_k_surge.shift(1)
        prev_slope = panel.short_slope_z.shift(1)

        apply_buf = bool(self.params["apply_buffer_in_eod"])
        buf_ratio = float(self.params["buffer_ratio"])
        slope_adapt = bool(self.params["slope_adaptive"])

        signals = pd.DataFrame(0.0, index=data.dates, columns=data.symbols)

        for sym in data.symbols:
            hv_sw = panel.is_highvol_sideways[sym].to_numpy(dtype=bool)
            c = data.close[sym].to_numpy(dtype=float)
            piv = panel.pivot[sym].to_numpy(dtype=float)
            ret = daily_ret[sym].to_numpy(dtype=float)
            d_thr = prev_drop[sym].to_numpy(dtype=float)
            u_thr = prev_surge[sym].to_numpy(dtype=float)
            slp = prev_slope[sym].to_numpy(dtype=float)

            pos = np.zeros(len(c), dtype=float)
            holding = False

            for i in range(len(c)):
                if not hv_sw[i]:
                    # Unconditional regime exit whenever前置条件不满足
                    holding = False
                    pos[i] = 0.0
                    continue

                if not (np.isfinite(c[i]) and np.isfinite(piv[i]) and np.isfinite(ret[i])):
                    pos[i] = 1.0 if holding else 0.0
                    continue

                if not holding:
                    if c[i] < piv[i] and np.isfinite(d_thr[i]) and d_thr[i] < 0:
                        eff_b = (
                            compute_effective_buffer_ratio(
                                slp[i], "buy", base_buffer_ratio=buf_ratio, slope_adaptive=slope_adapt
                            )
                            if apply_buf
                            else 0.0
                        )
                        if ret[i] <= d_thr[i] * (1.0 + eff_b):
                            holding = True
                else:
                    if c[i] >= piv[i] and np.isfinite(u_thr[i]) and u_thr[i] > 0:
                        eff_s = (
                            compute_effective_buffer_ratio(
                                slp[i], "sell", base_buffer_ratio=buf_ratio, slope_adaptive=slope_adapt
                            )
                            if apply_buf
                            else 0.0
                        )
                        if ret[i] >= u_thr[i] * (1.0 + eff_s):
                            holding = False

                pos[i] = 1.0 if holding else 0.0

            signals[sym] = pos

        if data.universe_mask is not None:
            signals = signals.where(data.universe_mask, 0.0)

        return StrategyOutput(
            signals=signals,
            signal_type="position",
            metadata={"params": dict(self.params)},
        )


def run_highvol_range_limit_sim(
    data: StrategyData,
    *,
    regime_panel: StockRegimePanel | None = None,
    window: int = 60,
    vol_mode: Literal["auto", "cross_sectional", "absolute"] = "auto",
    vol_top_pct: float = 0.40,
    min_high_vol_cs: float = 0.32,
    min_high_vol_abs: float = 0.35,
    min_box_width: float = 0.18,
    er_trend_threshold: float = 0.25,
    r2_trend_threshold: float = 0.45,
    net_ret_trend_threshold: float = 0.12,
    confirm_days: int = 3,
    pivot_mode: Literal["midpoint", "sma", "median"] = "midpoint",
    extreme_rank_k: int = 3,
    slope_window: int = 10,
    buffer_ratio: float = 0.30,
    slope_adaptive: bool = False,
    reference: Literal["prev_close", "open"] = "prev_close",
    clip_to_price_limit: bool = False,
    max_positions: int = 10,
    initial_cash: float = 1_000_000.0,
    cash_buffer: float = 0.02,
    cost_config: CostConfig | None = None,
    eval_start_date: str | None = None,
) -> tuple[BacktestResult, StockRegimePanel]:
    """Pre-market conditional limit-order simulator for High-Vol Sideways Pivot strategy.

    Zero look-ahead guarantee:
    - On session `t`, regime eligibility (`HIGH_VOL + SIDEWAYS`), dynamic pivot `pivot[t-1]`,
      60-day Top-3 drop `d3[t-1]`, Top-3 surge `u3[t-1]`, and short slope `slope_z[t-1]` are all
      computed strictly from data `<= t-1`.
    - Buy limit order: active when `HIGH_VOL + SIDEWAYS` at `t-1` and `exec_buy < pivot[t-1]`
      at `ref * (1 + d3[t-1] * (1 + eff_buffer))`.
    - Sell limit order: active when holding & `HIGH_VOL + SIDEWAYS` at `t-1` and `exec_sell >= pivot[t-1]`
      at `ref * (1 + u3[t-1] * (1 + eff_buffer))`.
    - Regime-exit liquidation: if holding and `not HIGH_VOL + SIDEWAYS` at `t-1`, sells at `open[t]`
      (respecting suspensions and CN limit-down locks).
    - Never buys and sells the same symbol on the same daily bar.
    """
    panel = regime_panel or classify_stock_regimes(
        data,
        window=window,
        vol_mode=vol_mode,
        vol_top_pct=vol_top_pct,
        min_high_vol_cs=min_high_vol_cs,
        min_high_vol_abs=min_high_vol_abs,
        min_box_width=min_box_width,
        er_trend_threshold=er_trend_threshold,
        r2_trend_threshold=r2_trend_threshold,
        net_ret_trend_threshold=net_ret_trend_threshold,
        confirm_days=confirm_days,
        pivot_mode=pivot_mode,
        extreme_rank_k=extreme_rank_k,
        slope_window=slope_window,
    )

    cost_cfg = cost_config or CostConfig(market="AUTO", slippage_bps=5.0)
    symbols = data.symbols
    n_syms = len(symbols)
    full_dates = data.dates

    # Shift all decision inputs by 1 bar so session t ONLY sees information known before open[t]
    hv_sw_prev = panel.is_highvol_sideways.shift(1, fill_value=False).astype(bool)
    piv_prev = panel.pivot.shift(1)
    d3_prev = panel.top_k_drop.shift(1)
    u3_prev = panel.top_k_surge.shift(1)
    slp_prev = panel.short_slope_z.shift(1)
    prev_close_df = data.close.shift(1)

    if eval_start_date is not None:
        mask = full_dates >= pd.Timestamp(eval_start_date)
    else:
        mask = np.ones(len(full_dates), dtype=bool)
    dates = full_dates[mask]
    n_dates = len(dates)

    adj_o = data.open.loc[dates].to_numpy(dtype=float)
    adj_h = data.high.loc[dates].to_numpy(dtype=float)
    adj_l = data.low.loc[dates].to_numpy(dtype=float)
    adj_c = data.close.loc[dates].to_numpy(dtype=float)
    adj_f = data.adj_factor.loc[dates].to_numpy(dtype=float)
    susp = data.is_suspended.reindex(index=dates, columns=symbols).fillna(True).to_numpy(dtype=bool)
    univ = (
        data.universe_mask.reindex(index=dates, columns=symbols).fillna(False).to_numpy(dtype=bool)
        if data.universe_mask is not None
        else np.ones((n_dates, n_syms), dtype=bool)
    )

    hv_arr = hv_sw_prev.loc[dates].to_numpy(dtype=bool)
    piv_arr = piv_prev.loc[dates].to_numpy(dtype=float)
    d3_arr = d3_prev.loc[dates].to_numpy(dtype=float)
    u3_arr = u3_prev.loc[dates].to_numpy(dtype=float)
    slp_arr = slp_prev.loc[dates].to_numpy(dtype=float)
    prev_c_arr = prev_close_df.loc[dates].to_numpy(dtype=float)

    sym_infos = [get_symbol_info(s) for s in symbols]
    cost_scheds = [resolve_cost_schedule(s, cost_cfg) for s in symbols]

    effective_slots = max(1, min(int(max_positions), n_syms))
    cash = float(initial_cash)
    units = np.zeros(n_syms, dtype=float)
    avg_entry_px = np.zeros(n_syms, dtype=float)
    entry_idx = np.full(n_syms, -1, dtype=int)
    entry_fees_acc = np.zeros(n_syms, dtype=float)
    last_mark = np.full(n_syms, np.nan, dtype=float)

    eq_arr = np.zeros(n_dates, dtype=float)
    cash_arr = np.zeros(n_dates, dtype=float)
    pos_arr = np.zeros((n_dates, n_syms), dtype=float)
    wt_arr = np.zeros((n_dates, n_syms), dtype=float)

    order_records: list[dict[str, Any]] = []
    trade_records: list[dict[str, Any]] = []
    stats_counts = {
        "regime_exits": 0,
        "target_sells": 0,
        "target_buys": 0,
        "clipped_by_price_limit_buy": 0,
        "clipped_by_price_limit_sell": 0,
        "blocked_suspended": 0,
        "blocked_limit_down": 0,
        "blocked_limit_up": 0,
        "blocked_max_positions": 0,
    }

    for t in range(n_dates):
        dt = dates[t]
        held_today_before_buys = units > 1e-9

        # --- PHASE 1: SELLS (Regime-Exit at open[t] OR Target Surge Limit Sell) ---
        for j in range(n_syms):
            if not held_today_before_buys[j]:
                continue
            info = sym_infos[j]
            sched = cost_scheds[j]

            if susp[t, j] or not np.isfinite(adj_o[t, j]) or adj_o[t, j] <= 0:
                if not hv_arr[t, j]:
                    stats_counts["blocked_suspended"] += 1
                continue

            sell_exec_px: float | None = None
            sell_reason = ""

            if not hv_arr[t, j]:
                # Regime exit at open[t]
                if info.price_limit is not None and is_limit_down_locked(
                    adj_o[t, j], adj_h[t, j], adj_l[t, j], prev_c_arr[t, j], info.price_limit
                ):
                    stats_counts["blocked_limit_down"] += 1
                    continue
                sell_exec_px = adj_o[t, j]
                sell_reason = "regime_exit"
            else:
                # Target surge limit sell above dynamic pivot
                ref_px = prev_c_arr[t, j] if reference == "prev_close" else adj_o[t, j]
                u3 = u3_arr[t, j]
                piv = piv_arr[t, j]
                if np.isfinite(ref_px) and ref_px > 0 and np.isfinite(u3) and u3 > 0 and np.isfinite(piv):
                    eff_buf = compute_effective_buffer_ratio(
                        slp_arr[t, j], "sell", base_buffer_ratio=buffer_ratio, slope_adaptive=slope_adaptive
                    )
                    req_surge = u3 * (1.0 + eff_buf)
                    if info.price_limit is not None and req_surge > info.price_limit:
                        stats_counts["clipped_by_price_limit_sell"] += 1
                        if clip_to_price_limit:
                            req_surge = max(0.01, info.price_limit - 0.005)
                        else:
                            req_surge = np.nan
                    if np.isfinite(req_surge):
                        trig_s = ref_px * (1.0 + req_surge)
                        if adj_h[t, j] >= trig_s:
                            cand_px = max(adj_o[t, j], trig_s)
                            if cand_px >= piv:
                                sell_exec_px = cand_px
                                sell_reason = "target_surge_sell"

            if sell_exec_px is not None:
                sell_u = units[j]
                fill_px = sched.effective_price(sell_exec_px, "sell")
                gross_val = sell_u * fill_px
                fees = sched.calculate_fees(gross_val, "sell")
                cash += gross_val - fees["total_fee"]

                gross_pnl = (fill_px - avg_entry_px[j]) * sell_u
                tot_fees = entry_fees_acc[j] + fees["total_fee"]
                net_pnl = gross_pnl - tot_fees
                cost_basis = avg_entry_px[j] * sell_u
                ret_pct = net_pnl / cost_basis if cost_basis > 0 else 0.0
                e_dt = dates[entry_idx[j]] if entry_idx[j] >= 0 else dt

                raw_px = sell_exec_px / max(adj_f[t, j], 1e-12)
                real_shares = (sell_u * sell_exec_px) / raw_px

                trade_records.append(
                    {
                        "symbol": info.symbol,
                        "entry_date": e_dt,
                        "exit_date": dt,
                        "holding_days": int((dt - e_dt).days),
                        "entry_price": float(avg_entry_px[j]),
                        "exit_price": float(fill_px),
                        "units": float(sell_u),
                        "gross_pnl": float(gross_pnl),
                        "fees": float(tot_fees),
                        "net_pnl": float(net_pnl),
                        "return_pct": float(ret_pct),
                        "exit_reason": sell_reason,
                    }
                )
                order_records.append(
                    {
                        "date": dt,
                        "symbol": info.symbol,
                        "side": "sell",
                        "units": float(sell_u),
                        "real_shares": float(real_shares),
                        "exec_price": float(sell_exec_px),
                        "fill_price": float(fill_px),
                        "gross_value": float(gross_val),
                        "commission": float(fees["commission"]),
                        "stamp_duty": float(fees["stamp_duty"]),
                        "transfer_fee": float(fees["transfer_fee"]),
                        "total_fee": float(fees["total_fee"]),
                        "slippage_cost": float(sell_u * max(0.0, sell_exec_px - fill_px)),
                        "market": info.market,
                        "reason": sell_reason,
                    }
                )
                if sell_reason == "regime_exit":
                    stats_counts["regime_exits"] += 1
                else:
                    stats_counts["target_sells"] += 1

                units[j] = 0.0
                avg_entry_px[j] = 0.0
                entry_idx[j] = -1
                entry_fees_acc[j] = 0.0

        # --- PHASE 2: BUYS (Only for flat symbols that were NOT sold today & are HIGH_VOL + SIDEWAYS) ---
        buy_candidates: list[tuple[float, int, float]] = []
        for j in range(n_syms):
            if held_today_before_buys[j] or units[j] > 1e-9:
                continue
            if not (hv_arr[t, j] and univ[t, j]):
                continue
            if susp[t, j] or not np.isfinite(adj_o[t, j]) or adj_o[t, j] <= 0:
                continue

            info = sym_infos[j]
            ref_px = prev_c_arr[t, j] if reference == "prev_close" else adj_o[t, j]
            d3 = d3_arr[t, j]
            piv = piv_arr[t, j]
            if not (np.isfinite(ref_px) and ref_px > 0 and np.isfinite(d3) and d3 < 0 and np.isfinite(piv)):
                continue

            eff_buf = compute_effective_buffer_ratio(
                slp_arr[t, j], "buy", base_buffer_ratio=buffer_ratio, slope_adaptive=slope_adaptive
            )
            req_drop = d3 * (1.0 + eff_buf)  # negative, e.g. -0.08 * 1.30 = -0.104

            if info.price_limit is not None and abs(req_drop) > info.price_limit:
                stats_counts["clipped_by_price_limit_buy"] += 1
                if clip_to_price_limit:
                    req_drop = -(max(0.01, info.price_limit - 0.005))
                else:
                    continue

            trig_b = ref_px * (1.0 + req_drop)
            if adj_l[t, j] <= trig_b:
                cand_px = min(adj_o[t, j], trig_b)
                if cand_px < piv:
                    if info.price_limit is not None and is_limit_up_locked(
                        adj_o[t, j], adj_h[t, j], adj_l[t, j], prev_c_arr[t, j], info.price_limit
                    ):
                        stats_counts["blocked_limit_up"] += 1
                        continue
                    # Prioritize deeper discount below pivot when multiple signals fire simultaneously
                    discount_score = (piv - cand_px) / piv
                    buy_candidates.append((discount_score, j, cand_px))

        if buy_candidates and cash > 0:
            buy_candidates.sort(key=lambda x: -x[0])
            cur_held = int(np.sum(units > 1e-9))
            mark_now = np.where(np.isfinite(adj_o[t]), adj_o[t], last_mark)
            mark_now = np.where(np.isfinite(mark_now), mark_now, 0.0)
            est_eq = cash + float(np.sum(units * mark_now))
            slot_budget = (est_eq * (1.0 - cash_buffer)) / float(effective_slots)

            for _, j, buy_exec_px in buy_candidates:
                if cur_held >= effective_slots:
                    stats_counts["blocked_max_positions"] += 1
                    continue
                info = sym_infos[j]
                sched = cost_scheds[j]
                fill_px = sched.effective_price(buy_exec_px, "buy")
                budget = min(cash * (1.0 - cash_buffer if effective_slots == 1 else 0.999), slot_budget)
                var_rate = (
                    sched.commission_rate + sched.stamp_duty_buy + sched.transfer_fee_rate
                ) * sched.cost_multiplier
                max_gross = max(
                    0.0, (budget - sched.min_commission * sched.cost_multiplier) / (1.0 + var_rate)
                )
                buy_u_raw = max_gross / fill_px
                raw_px = buy_exec_px / max(adj_f[t, j], 1e-12)
                real_shares = float(math.floor(((buy_u_raw * buy_exec_px) / raw_px) / info.lot_size) * info.lot_size)
                if real_shares <= 0:
                    continue
                buy_u = (real_shares * raw_px) / buy_exec_px
                gross_val = buy_u * fill_px
                fees = sched.calculate_fees(gross_val, "buy")
                outflow = gross_val + fees["total_fee"]
                if outflow > cash + 1e-6:
                    continue

                cash -= outflow
                units[j] = buy_u
                avg_entry_px[j] = fill_px
                entry_idx[j] = t
                entry_fees_acc[j] = fees["total_fee"]
                cur_held += 1
                stats_counts["target_buys"] += 1

                order_records.append(
                    {
                        "date": dt,
                        "symbol": info.symbol,
                        "side": "buy",
                        "units": float(buy_u),
                        "real_shares": float(real_shares),
                        "exec_price": float(buy_exec_px),
                        "fill_price": float(fill_px),
                        "gross_value": float(gross_val),
                        "commission": float(fees["commission"]),
                        "stamp_duty": float(fees["stamp_duty"]),
                        "transfer_fee": float(fees["transfer_fee"]),
                        "total_fee": float(fees["total_fee"]),
                        "slippage_cost": float(buy_u * max(0.0, fill_px - buy_exec_px)),
                        "market": info.market,
                        "reason": "target_drop_buy",
                    }
                )

        # --- END-OF-DAY MARK-TO-MARKET ---
        for j in range(n_syms):
            if np.isfinite(adj_c[t, j]) and adj_c[t, j] > 0:
                last_mark[j] = adj_c[t, j]
        mtm_px = np.where(np.isfinite(last_mark), last_mark, 0.0)
        pos_vals = units * mtm_px
        tot_eq = cash + float(np.sum(pos_vals))
        eq_arr[t] = tot_eq
        cash_arr[t] = cash
        pos_arr[t] = units
        if tot_eq > 0:
            wt_arr[t] = pos_vals / tot_eq

    equity = pd.Series(eq_arr, index=dates, name="equity")
    returns = equity.pct_change().fillna(0.0).rename("returns")
    cash_s = pd.Series(cash_arr, index=dates, name="cash")
    pos_df = pd.DataFrame(pos_arr, index=dates, columns=symbols)
    wt_df = pd.DataFrame(wt_arr, index=dates, columns=symbols)

    orders_df = pd.DataFrame(
        order_records,
        columns=[
            "date", "symbol", "side", "units", "real_shares", "exec_price", "fill_price",
            "gross_value", "commission", "stamp_duty", "transfer_fee", "total_fee",
            "slippage_cost", "market", "reason",
        ],
    )
    trades_df = pd.DataFrame(
        trade_records,
        columns=[
            "symbol", "entry_date", "exit_date", "holding_days", "entry_price",
            "exit_price", "units", "gross_pnl", "fees", "net_pnl", "return_pct", "exit_reason",
        ],
    )

    bm_eq = None
    bm_ret = None
    if data.benchmark is not None and not data.benchmark.empty:
        bm = data.benchmark.reindex(dates).ffill().bfill()
        if not bm.isna().all() and float(bm.iloc[0]) > 0:
            bm_eq = (bm / float(bm.iloc[0])) * initial_cash
            bm_ret = bm_eq.pct_change().fillna(0.0)

    res = BacktestResult(
        strategy_name=f"highvol_range_limit_{'slope' if slope_adaptive else 'fixed'}{int(buffer_ratio * 100)}",
        params={
            "window": window,
            "extreme_rank_k": extreme_rank_k,
            "buffer_ratio": buffer_ratio,
            "slope_adaptive": slope_adaptive,
            "reference": reference,
            "clip_to_price_limit": clip_to_price_limit,
            "pivot_mode": pivot_mode,
            "max_positions": effective_slots,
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
        execution_stats={"engine": "highvol_range_limit_sim", **stats_counts},
        close_prices=data.close.loc[dates],
    )
    return res, panel
