"""Core backtesting engine with next-session execution, A-share/HK constraints, and VectorBT support."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from quantlab.backtest.constraints import (
    is_limit_down_locked,
    is_limit_up_locked,
    round_to_lot_size,
)
from quantlab.backtest.costs import MarketCostSchedule, resolve_cost_schedule
from quantlab.config import CostConfig, ExecutionConfig, PortfolioConfig
from quantlab.data.symbols import SymbolInfo, get_symbol_info
from quantlab.portfolio.construction import PortfolioConstructor, PortfolioTargets
from quantlab.strategies.base import BaseStrategy, StrategyData, StrategyOutput


@dataclass
class BacktestResult:
    """Complete output of a single backtest run."""

    strategy_name: str
    params: dict[str, Any]
    equity: pd.Series
    returns: pd.Series
    cash: pd.Series
    positions: pd.DataFrame  # Adjusted units held per symbol at EOD
    weights: pd.DataFrame  # Actual portfolio weights at EOD
    target_weights: pd.DataFrame  # Desired weights computed at EOD t (executed t+1)
    orders: pd.DataFrame  # Itemized order fills
    trades: pd.DataFrame  # Closed round-trip trades (average-cost accounting)
    benchmark_equity: pd.Series | None = None
    benchmark_returns: pd.Series | None = None
    execution_stats: dict[str, Any] = field(default_factory=dict)
    close_prices: pd.DataFrame | None = None
    vbt_portfolio: Any = None  # Populated in VectorBT fast mode or via to_vectorbt_portfolio()

    def to_vectorbt_portfolio(self, init_cash: float | None = None) -> Any:
        """Build a native VectorBT Portfolio object from the executed order ledger."""
        if self.vbt_portfolio is not None:
            return self.vbt_portfolio
        import vectorbt as vbt

        if self.close_prices is None:
            raise ValueError("close_prices not available to construct VectorBT Portfolio")

        close = self.close_prices.ffill().bfill()
        size_df = pd.DataFrame(0.0, index=close.index, columns=close.columns)
        price_df = close.copy()
        fixed_fee_df = pd.DataFrame(0.0, index=close.index, columns=close.columns)

        if not self.orders.empty:
            for row in self.orders.itertuples(index=False):
                dt = pd.Timestamp(row.date)
                sym = row.symbol
                signed_units = row.units if row.side == "buy" else -row.units
                if dt in size_df.index and sym in size_df.columns:
                    size_df.loc[dt, sym] += signed_units
                    price_df.loc[dt, sym] = row.fill_price
                    fixed_fee_df.loc[dt, sym] += row.total_fee

        cash0 = float(init_cash if init_cash is not None else self.equity.iloc[0])
        pf = vbt.Portfolio.from_orders(
            close=close,
            size=size_df,
            size_type="amount",
            price=price_df,
            fixed_fees=fixed_fee_df,
            init_cash=cash0,
            cash_sharing=True,
            group_by=True,
            call_seq="auto",
            freq="1D",
        )
        self.vbt_portfolio = pf
        return pf


def _select_execution_prices(data: StrategyData, mode: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (adj_exec_price, raw_exec_price) matrices for the configured execution price."""
    if mode == "next_open":
        return data.open, data.raw_open
    if mode == "next_close":
        return data.close, data.raw_close
    if mode == "vwap_approx":
        adj = (data.open + data.high + data.low + data.close) / 4.0
        raw = (data.raw_open + data.raw_high + data.raw_low + data.raw_close) / 4.0
        return adj, raw
    raise ValueError(f"Unsupported execution_price mode: {mode!r}")


class BacktestEngine:
    """Realistic multi-asset daily/weekly backtesting engine for A-share and HK markets.

    Key anti-leakage & realism guarantees:
    1. Strictly next-session execution: signals/target weights at close of day t execute at day t+1.
    2. Market-specific transaction costs: commissions (with minimum fee), asymmetric CN/HK stamp duty,
       transfer/regulatory levies, and adverse slippage.
    3. A-share & HK constraints: 100-share / HK board lot rounding (in unadjusted share terms),
       daily price-limit lock detection (一字涨停/跌停), suspension handling, T+1 enforcement,
       and forced liquidation on delisting / last valid bar.
    4. Optional VectorBT fast mode (`use_vectorbt_fast=True`) for high-speed vectorized sweeps.
    """

    def __init__(
        self,
        portfolio_config: PortfolioConfig | None = None,
        execution_config: ExecutionConfig | None = None,
        cost_config: CostConfig | None = None,
    ) -> None:
        self.portfolio_config = portfolio_config or PortfolioConfig()
        self.execution_config = execution_config or ExecutionConfig()
        self.cost_config = cost_config or CostConfig()
        self.constructor = PortfolioConstructor(self.portfolio_config)

    def run(
        self,
        strategy: BaseStrategy,
        data: StrategyData,
        *,
        delist_dates: dict[str, pd.Timestamp] | None = None,
    ) -> BacktestResult:
        """Execute an end-to-end backtest for `strategy` on `data`."""
        output: StrategyOutput = strategy.generate_signals(data)
        targets: PortfolioTargets = self.constructor.construct(
            output,
            data,
            allow_short=self.execution_config.allow_short,
        )

        if self.execution_config.use_vectorbt_fast:
            return self._run_vectorbt_fast(strategy, data, targets)
        return self._run_realistic(strategy, data, targets, delist_dates=delist_dates or {})

    def _run_vectorbt_fast(
        self,
        strategy: BaseStrategy,
        data: StrategyData,
        targets: PortfolioTargets,
    ) -> BacktestResult:
        """Ultra-fast vectorized backtest using VectorBT Portfolio.from_orders."""
        import vectorbt as vbt

        close = data.close.ffill().bfill()
        adj_exec, _ = _select_execution_prices(data, self.execution_config.execution_price)
        exec_px = adj_exec.ffill().bfill()

        # STRICT NEXT-SESSION SHIFT: signal at EOD t -> execute on day t+1
        shifted_w = targets.weights.shift(1).fillna(0.0)
        shifted_rebal = targets.rebalance_mask.shift(1, fill_value=False).astype(bool)

        # Only submit orders on rebalance days (or when target goes to 0)
        order_w = shifted_w.where(shifted_rebal | (shifted_w == 0.0), np.nan)
        order_w.iloc[0] = 0.0

        # Compute per-symbol approximate one-way fee & slippage broadcast to close shape
        fee_map = {s: resolve_cost_schedule(s, self.cost_config).approximate_one_way_rate() for s in data.symbols}
        slip_map = {s: resolve_cost_schedule(s, self.cost_config).slippage_rate() for s in data.symbols}
        fee_df = pd.DataFrame({s: fee_map[s] for s in data.symbols}, index=close.index)
        slip_df = pd.DataFrame({s: slip_map[s] for s in data.symbols}, index=close.index)

        pf = vbt.Portfolio.from_orders(
            close=close,
            size=order_w,
            size_type="targetpercent",
            price=exec_px,
            fees=fee_df,
            slippage=slip_df,
            init_cash=self.portfolio_config.initial_cash,
            cash_sharing=True,
            group_by=True,
            call_seq="auto",
            freq="1D",
        )

        equity = pf.value()
        if isinstance(equity, pd.DataFrame):
            equity = equity.iloc[:, 0]
        equity.name = "equity"
        returns = equity.pct_change().fillna(0.0)
        returns.name = "returns"

        cash = pf.cash()
        if isinstance(cash, pd.DataFrame):
            cash = cash.iloc[:, 0]
        cash.name = "cash"

        positions = pf.assets()
        if isinstance(positions, pd.Series):
            positions = positions.to_frame(name=data.symbols[0])
        pos_val = positions * close
        weights = pos_val.div(equity.replace(0.0, np.nan), axis=0).fillna(0.0)

        # Extract orders & trades from VectorBT records
        orders_df = pd.DataFrame(
            columns=[
                "date", "symbol", "side", "units", "real_shares", "exec_price", "fill_price",
                "gross_value", "commission", "stamp_duty", "transfer_fee", "total_fee",
                "slippage_cost", "market", "reason",
            ]
        )
        try:
            ord_rec = pf.orders.records_readable
            if not ord_rec.empty:
                orders_df = pd.DataFrame(
                    {
                        "date": pd.to_datetime(ord_rec["Timestamp"]),
                        "symbol": ord_rec["Column"].astype(str),
                        "side": ord_rec["Side"].str.lower(),
                        "units": ord_rec["Size"].astype(float),
                        "real_shares": ord_rec["Size"].astype(float),
                        "exec_price": ord_rec["Price"].astype(float),
                        "fill_price": ord_rec["Price"].astype(float),
                        "gross_value": (ord_rec["Size"] * ord_rec["Price"]).astype(float),
                        "commission": ord_rec["Fees"].astype(float),
                        "stamp_duty": 0.0,
                        "transfer_fee": 0.0,
                        "total_fee": ord_rec["Fees"].astype(float),
                        "slippage_cost": 0.0,
                        "market": "VBT",
                        "reason": "rebalance",
                    }
                )
        except Exception:
            pass

        trades_df = pd.DataFrame(
            columns=[
                "symbol", "entry_date", "exit_date", "holding_days", "entry_price",
                "exit_price", "units", "gross_pnl", "fees", "net_pnl", "return_pct",
            ]
        )
        try:
            tr_rec = pf.trades.records_readable
            if not tr_rec.empty:
                closed = tr_rec[tr_rec["Status"] == "Closed"] if "Status" in tr_rec.columns else tr_rec
                if not closed.empty:
                    entry_dt = pd.to_datetime(closed["Entry Timestamp"])
                    exit_dt = pd.to_datetime(closed["Exit Timestamp"])
                    trades_df = pd.DataFrame(
                        {
                            "symbol": closed["Column"].astype(str),
                            "entry_date": entry_dt,
                            "exit_date": exit_dt,
                            "holding_days": (exit_dt - entry_dt).dt.days,
                            "entry_price": closed["Avg Entry Price"].astype(float),
                            "exit_price": closed["Avg Exit Price"].astype(float),
                            "units": closed["Size"].astype(float),
                            "gross_pnl": (closed["PnL"] + closed["Entry Fees"] + closed["Exit Fees"]).astype(float),
                            "fees": (closed["Entry Fees"] + closed["Exit Fees"]).astype(float),
                            "net_pnl": closed["PnL"].astype(float),
                            "return_pct": closed["Return"].astype(float),
                        }
                    ).reset_index(drop=True)
        except Exception:
            pass

        bm_eq, bm_ret = self._align_benchmark(data.benchmark, equity.index, self.portfolio_config.initial_cash)
        return BacktestResult(
            strategy_name=strategy.name,
            params=dict(strategy.params),
            equity=equity,
            returns=returns,
            cash=cash,
            positions=positions,
            weights=weights,
            target_weights=targets.weights,
            orders=orders_df,
            trades=trades_df,
            benchmark_equity=bm_eq,
            benchmark_returns=bm_ret,
            execution_stats={"engine": "vectorbt_fast", "order_count": len(orders_df)},
            close_prices=close,
            vbt_portfolio=pf,
        )

    def _run_realistic(
        self,
        strategy: BaseStrategy,
        data: StrategyData,
        targets: PortfolioTargets,
        *,
        delist_dates: dict[str, pd.Timestamp],
    ) -> BacktestResult:
        """Full A-share & HK constraint-aware portfolio simulation with exact order/trade ledgers."""
        dates = data.dates
        symbols = data.symbols
        n_dates = len(dates)
        n_syms = len(symbols)

        exec_cfg = self.execution_config
        adj_exec_df, raw_exec_df = _select_execution_prices(data, exec_cfg.execution_price)

        # Pre-extract NumPy arrays for high speed
        adj_close = data.close.to_numpy(dtype=float)
        adj_open = data.open.to_numpy(dtype=float)
        adj_high = data.high.to_numpy(dtype=float)
        adj_low = data.low.to_numpy(dtype=float)
        adj_exec = adj_exec_df.to_numpy(dtype=float)
        raw_exec = raw_exec_df.to_numpy(dtype=float)
        susp = data.is_suspended.reindex(index=dates, columns=symbols).fillna(True).to_numpy(dtype=bool)

        # Last valid trading bar index per symbol (for delisting / end-of-series exit handling)
        last_valid_idx = np.full(n_syms, -1, dtype=int)
        for j, sym in enumerate(symbols):
            valid_bars = np.where(np.isfinite(adj_close[:, j]) & (~susp[:, j]))[0]
            if len(valid_bars) > 0:
                last_valid_idx[j] = int(valid_bars[-1])
            if sym in delist_dates:
                d_idx = np.where(dates <= delist_dates[sym])[0]
                if len(d_idx) > 0:
                    last_valid_idx[j] = min(last_valid_idx[j], int(d_idx[-1]))

        # Resolve per-symbol metadata and cost schedules
        sym_infos: list[SymbolInfo] = [
            get_symbol_info(sym, lot_size_override=exec_cfg.lot_size_overrides.get(sym))
            for sym in symbols
        ]
        cost_schedules: list[MarketCostSchedule] = [
            resolve_cost_schedule(sym, self.cost_config) for sym in symbols
        ]

        # STRICT NEXT-SESSION EXECUTION: target weights computed at EOD t-1 execute on day t
        tgt_w = targets.weights.reindex(index=dates, columns=symbols).fillna(0.0).to_numpy(dtype=float)
        rebal_flags = targets.rebalance_mask.reindex(dates).fillna(False).to_numpy(dtype=bool)

        cash = float(self.portfolio_config.initial_cash)
        units = np.zeros(n_syms, dtype=float)
        avg_entry_price = np.zeros(n_syms, dtype=float)
        entry_date_idx = np.full(n_syms, -1, dtype=int)
        entry_fees_acc = np.zeros(n_syms, dtype=float)
        last_mark_price = np.full(n_syms, np.nan, dtype=float)

        equity_arr = np.zeros(n_dates, dtype=float)
        cash_arr = np.zeros(n_dates, dtype=float)
        pos_arr = np.zeros((n_dates, n_syms), dtype=float)
        wt_arr = np.zeros((n_dates, n_syms), dtype=float)

        order_records: list[dict[str, Any]] = []
        trade_records: list[dict[str, Any]] = []

        blocked_counts = {
            "suspended": 0,
            "limit_up": 0,
            "limit_down": 0,
            "lot_size_zero": 0,
            "t_plus_1": 0,
            "delist_liquidations": 0,
        }

        for t in range(n_dates):
            dt = dates[t]

            # Update reference prices for mark-to-market before execution (using prev close or today open)
            prev_close = last_mark_price.copy()

            # T+1: units held coming into session t are sellable today
            sellable_units = units.copy()
            bought_today = np.zeros(n_syms, dtype=float)

            # Determine if we trade on session t based on yesterday's EOD decision (t - 1)
            if t > 0:
                desired_w = tgt_w[t - 1].copy()
                is_rebal_day = bool(rebal_flags[t - 1])

                # Check if any symbol is on/past its delisting date -> forbid new buys & force exit
                forced_exit = np.zeros(n_syms, dtype=bool)
                for j, sym in enumerate(symbols):
                    if sym in delist_dates and t >= last_valid_idx[j] and last_valid_idx[j] >= 0:
                        desired_w[j] = 0.0
                        if units[j] > 0:
                            forced_exit[j] = True

                # Estimate pre-trade portfolio equity at session t execution prices
                mark_exec = np.where(np.isfinite(adj_exec[t]), adj_exec[t], prev_close)
                mark_exec = np.where(np.isfinite(mark_exec), mark_exec, 0.0)
                pre_equity = cash + float(np.sum(units * mark_exec))

                # Compute desired delta units for symbols needing action
                # On non-rebalance days, only act if forced_exit or target weight explicitly dropped to 0
                pending_sells: list[tuple[int, float, bool, str]] = []
                pending_buys: list[tuple[int, float]] = []

                for j in range(n_syms):
                    should_trade = is_rebal_day or forced_exit[j] or (units[j] > 1e-9 and desired_w[j] <= 1e-12)
                    if not should_trade:
                        continue

                    px_adj = adj_exec[t, j]
                    px_raw = raw_exec[t, j]
                    if not np.isfinite(px_adj) or px_adj <= 0 or not np.isfinite(px_raw) or px_raw <= 0:
                        if units[j] > 0 or desired_w[j] > 0:
                            blocked_counts["suspended"] += 1
                        continue

                    if exec_cfg.enforce_suspensions and susp[t, j]:
                        if abs(desired_w[j] * pre_equity - units[j] * px_adj) > 1e-6:
                            blocked_counts["suspended"] += 1
                        continue

                    target_val = desired_w[j] * pre_equity
                    current_val = units[j] * px_adj
                    delta_val = target_val - current_val

                    # Ignore tiny drift (< 1e-6 of equity) unless full exit
                    if abs(delta_val) < 1e-6 * max(pre_equity, 1.0) and desired_w[j] > 0:
                        continue

                    if delta_val < 0 and units[j] > 1e-9:
                        is_full_exit = desired_w[j] <= 1e-12 or forced_exit[j]
                        sell_units = units[j] if is_full_exit else min(units[j], abs(delta_val) / px_adj)
                        reason = "delist_liquidation" if forced_exit[j] else ("exit" if is_full_exit else "rebalance")
                        pending_sells.append((j, sell_units, is_full_exit, reason))
                    elif delta_val > 0:
                        buy_units = delta_val / px_adj
                        pending_buys.append((j, buy_units))

                # --- PHASE A: Execute SELL orders first to free cash ---
                for j, req_units, is_full_exit, reason in pending_sells:
                    info = sym_infos[j]
                    sched = cost_schedules[j]
                    px_adj = adj_exec[t, j]
                    px_raw = raw_exec[t, j]

                    # Price limit check (limit-down lock prevents selling at open)
                    if exec_cfg.enforce_price_limits and info.price_limit is not None:
                        if is_limit_down_locked(
                            adj_open[t, j], adj_high[t, j], adj_low[t, j], prev_close[j], info.price_limit
                        ):
                            blocked_counts["limit_down"] += 1
                            continue

                    # T+1 check
                    max_sell = sellable_units[j] if (exec_cfg.enforce_t_plus_1 and info.t_plus_1) else units[j]
                    if max_sell <= 1e-9:
                        blocked_counts["t_plus_1"] += 1
                        continue
                    sell_u = min(req_units, max_sell)

                    # Lot size rounding in REAL (unadjusted) share terms
                    real_shares_req = (sell_u * px_adj) / px_raw
                    if exec_cfg.enforce_lot_size and info.lot_size > 1:
                        real_shares = abs(
                            round_to_lot_size(-real_shares_req, info.lot_size, is_full_liquidation=is_full_exit)
                        )
                        if real_shares <= 0:
                            blocked_counts["lot_size_zero"] += 1
                            continue
                        sell_u = min(max_sell, (real_shares * px_raw) / px_adj)
                    else:
                        real_shares = real_shares_req

                    fill_px = sched.effective_price(px_adj, "sell")
                    gross_val = sell_u * fill_px
                    fees = sched.calculate_fees(gross_val, "sell")
                    slip_cost = sell_u * max(0.0, px_adj - fill_px)

                    cash += gross_val - fees["total_fee"]

                    # Record closed trade PnL (proportional average cost)
                    prop = min(1.0, sell_u / max(units[j], 1e-12))
                    alloc_entry_fee = entry_fees_acc[j] * prop
                    entry_px = avg_entry_price[j]
                    gross_pnl = (fill_px - entry_px) * sell_u
                    total_tr_fees = alloc_entry_fee + fees["total_fee"]
                    net_pnl = gross_pnl - total_tr_fees
                    cost_basis = entry_px * sell_u
                    ret_pct = net_pnl / cost_basis if cost_basis > 0 else 0.0
                    e_idx = entry_date_idx[j]
                    e_dt = dates[e_idx] if e_idx >= 0 else dt

                    trade_records.append(
                        {
                            "symbol": info.symbol,
                            "entry_date": e_dt,
                            "exit_date": dt,
                            "holding_days": int((dt - e_dt).days),
                            "entry_price": float(entry_px),
                            "exit_price": float(fill_px),
                            "units": float(sell_u),
                            "gross_pnl": float(gross_pnl),
                            "fees": float(total_tr_fees),
                            "net_pnl": float(net_pnl),
                            "return_pct": float(ret_pct),
                        }
                    )

                    units[j] = max(0.0, units[j] - sell_u)
                    sellable_units[j] = max(0.0, sellable_units[j] - sell_u)
                    entry_fees_acc[j] = max(0.0, entry_fees_acc[j] - alloc_entry_fee)
                    if units[j] <= 1e-9:
                        units[j] = 0.0
                        avg_entry_price[j] = 0.0
                        entry_date_idx[j] = -1
                        entry_fees_acc[j] = 0.0

                    if reason == "delist_liquidation":
                        blocked_counts["delist_liquidations"] += 1

                    order_records.append(
                        {
                            "date": dt,
                            "symbol": info.symbol,
                            "side": "sell",
                            "units": float(sell_u),
                            "real_shares": float(real_shares),
                            "exec_price": float(px_adj),
                            "fill_price": float(fill_px),
                            "gross_value": float(gross_val),
                            "commission": float(fees["commission"]),
                            "stamp_duty": float(fees["stamp_duty"]),
                            "transfer_fee": float(fees["transfer_fee"]),
                            "total_fee": float(fees["total_fee"]),
                            "slippage_cost": float(slip_cost),
                            "market": info.market,
                            "reason": reason,
                        }
                    )

                # --- PHASE B: Execute BUY orders with available cash ---
                if pending_buys and cash > 0:
                    # Scale buy requests if total needed exceeds available cash
                    total_req_notional = 0.0
                    buy_estimates: list[tuple[int, float, float, float]] = []
                    for j, req_units in pending_buys:
                        info = sym_infos[j]
                        sched = cost_schedules[j]
                        px_adj = adj_exec[t, j]
                        px_raw = raw_exec[t, j]

                        if exec_cfg.enforce_price_limits and info.price_limit is not None:
                            if is_limit_up_locked(
                                adj_open[t, j], adj_high[t, j], adj_low[t, j], prev_close[j], info.price_limit
                            ):
                                blocked_counts["limit_up"] += 1
                                continue

                        fill_px = sched.effective_price(px_adj, "buy")
                        est_cost = req_units * fill_px * (
                            1.0
                            + (sched.commission_rate + sched.stamp_duty_buy + sched.transfer_fee_rate)
                            * sched.cost_multiplier
                        ) + sched.min_commission * sched.cost_multiplier
                        total_req_notional += est_cost
                        buy_estimates.append((j, req_units, px_adj, px_raw))

                    cash_scale = min(1.0, (cash * 0.9999) / total_req_notional) if total_req_notional > 0 else 0.0

                    for j, req_units, px_adj, px_raw in buy_estimates:
                        info = sym_infos[j]
                        sched = cost_schedules[j]
                        buy_u = req_units * cash_scale
                        fill_px = sched.effective_price(px_adj, "buy")

                        # Cap by remaining cash (accounting for proportional fees + min fee)
                        var_rate = (
                            sched.commission_rate + sched.stamp_duty_buy + sched.transfer_fee_rate
                        ) * sched.cost_multiplier
                        max_affordable_gross = max(
                            0.0, (cash - sched.min_commission * sched.cost_multiplier) / (1.0 + var_rate)
                        )
                        buy_u = min(buy_u, max_affordable_gross / fill_px)

                        if buy_u <= 1e-9:
                            continue

                        # Lot size rounding in REAL (unadjusted) share terms
                        real_shares_req = (buy_u * px_adj) / px_raw
                        if exec_cfg.enforce_lot_size and info.lot_size > 1:
                            real_shares = round_to_lot_size(real_shares_req, info.lot_size, is_full_liquidation=False)
                            if real_shares <= 0:
                                blocked_counts["lot_size_zero"] += 1
                                continue
                            buy_u = (real_shares * px_raw) / px_adj
                        else:
                            real_shares = real_shares_req

                        gross_val = buy_u * fill_px
                        fees = sched.calculate_fees(gross_val, "buy")
                        total_outflow = gross_val + fees["total_fee"]

                        # Final safety check so cash never goes negative due to rounding
                        if total_outflow > cash + 1e-6:
                            if exec_cfg.enforce_lot_size and info.lot_size > 1:
                                while real_shares >= info.lot_size and total_outflow > cash + 1e-6:
                                    real_shares -= info.lot_size
                                    buy_u = (real_shares * px_raw) / px_adj
                                    gross_val = buy_u * fill_px
                                    fees = sched.calculate_fees(gross_val, "buy")
                                    total_outflow = gross_val + fees["total_fee"]
                                if real_shares <= 0:
                                    blocked_counts["lot_size_zero"] += 1
                                    continue
                            else:
                                buy_u = max(0.0, (cash - fees["total_fee"]) / fill_px)
                                gross_val = buy_u * fill_px
                                fees = sched.calculate_fees(gross_val, "buy")
                                total_outflow = gross_val + fees["total_fee"]
                                if buy_u <= 1e-9:
                                    continue

                        slip_cost = buy_u * max(0.0, fill_px - px_adj)
                        cash -= total_outflow

                        # Update average cost basis
                        old_u = units[j]
                        new_u = old_u + buy_u
                        if old_u <= 1e-9:
                            avg_entry_price[j] = fill_px
                            entry_date_idx[j] = t
                        else:
                            avg_entry_price[j] = (old_u * avg_entry_price[j] + buy_u * fill_px) / new_u
                        units[j] = new_u
                        bought_today[j] += buy_u
                        entry_fees_acc[j] += fees["total_fee"]

                        order_records.append(
                            {
                                "date": dt,
                                "symbol": info.symbol,
                                "side": "buy",
                                "units": float(buy_u),
                                "real_shares": float(real_shares),
                                "exec_price": float(px_adj),
                                "fill_price": float(fill_px),
                                "gross_value": float(gross_val),
                                "commission": float(fees["commission"]),
                                "stamp_duty": float(fees["stamp_duty"]),
                                "transfer_fee": float(fees["transfer_fee"]),
                                "total_fee": float(fees["total_fee"]),
                                "slippage_cost": float(slip_cost),
                                "market": info.market,
                                "reason": "rebalance",
                            }
                        )

            # --- END-OF-DAY MARK-TO-MARKET ---
            for j in range(n_syms):
                if np.isfinite(adj_close[t, j]) and adj_close[t, j] > 0:
                    last_mark_price[j] = adj_close[t, j]

            mtm_prices = np.where(np.isfinite(last_mark_price), last_mark_price, 0.0)
            pos_values = units * mtm_prices
            total_eq = cash + float(np.sum(pos_values))

            equity_arr[t] = total_eq
            cash_arr[t] = cash
            pos_arr[t] = units
            if total_eq > 0:
                wt_arr[t] = pos_values / total_eq

        equity = pd.Series(equity_arr, index=dates, name="equity")
        returns = equity.pct_change().fillna(0.0)
        returns.name = "returns"
        cash_s = pd.Series(cash_arr, index=dates, name="cash")
        positions_df = pd.DataFrame(pos_arr, index=dates, columns=symbols)
        weights_df = pd.DataFrame(wt_arr, index=dates, columns=symbols)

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
                "exit_price", "units", "gross_pnl", "fees", "net_pnl", "return_pct",
            ],
        )

        bm_eq, bm_ret = self._align_benchmark(data.benchmark, dates, self.portfolio_config.initial_cash)

        total_fees = float(orders_df["total_fee"].sum()) if not orders_df.empty else 0.0
        total_slip = float(orders_df["slippage_cost"].sum()) if not orders_df.empty else 0.0

        return BacktestResult(
            strategy_name=strategy.name,
            params=dict(strategy.params),
            equity=equity,
            returns=returns,
            cash=cash_s,
            positions=positions_df,
            weights=weights_df,
            target_weights=targets.weights,
            orders=orders_df,
            trades=trades_df,
            benchmark_equity=bm_eq,
            benchmark_returns=bm_ret,
            execution_stats={
                "engine": "realistic",
                "order_count": len(orders_df),
                "closed_trade_count": len(trades_df),
                "total_fees": total_fees,
                "total_slippage": total_slip,
                "blocked": blocked_counts,
            },
            close_prices=data.close,
        )

    @staticmethod
    def _align_benchmark(
        benchmark: pd.Series | None,
        dates: pd.DatetimeIndex,
        initial_cash: float,
    ) -> tuple[pd.Series | None, pd.Series | None]:
        if benchmark is None or benchmark.empty:
            return None, None
        bm = benchmark.reindex(dates).ffill().bfill()
        if bm.isna().all() or float(bm.iloc[0]) <= 0:
            return None, None
        bm_eq = (bm / float(bm.iloc[0])) * initial_cash
        bm_eq.name = "benchmark_equity"
        bm_ret = bm_eq.pct_change().fillna(0.0)
        bm_ret.name = "benchmark_returns"
        return bm_eq, bm_ret
