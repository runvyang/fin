"""Run Pivot-26 + Safety Buffer (-5%+-2% / +5%+2%) + Uptrend verification across 4M, 1Y, and Full 7Y windows."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DRAFT_DIR = Path(__file__).resolve().parent
OUT_DIR = DRAFT_DIR / "outputs_pivot26"
OUT_DIR.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(DRAFT_DIR))

from pivot26_strategy import run_pivot_buffer_simulation  # noqa: E402
from strategy import run_intraday_limit_simulation  # noqa: E402

from quantlab.analytics.metrics import compute_metrics  # noqa: E402
from quantlab.analytics.plots import generate_html_report, plot_experiment_comparison  # noqa: E402
from quantlab.backtest.costs import resolve_cost_schedule  # noqa: E402
from quantlab.backtest.engine import BacktestEngine  # noqa: E402
from quantlab.config import load_config  # noqa: E402
from quantlab.data.storage import LocalDataStore  # noqa: E402
from quantlab.runner import build_strategy_data  # noqa: E402
from quantlab.strategies.base import FunctionStrategy  # noqa: E402


def run_window(label: str, warmup_start: str, eval_start: str, end_date: str) -> dict:
    cfg = load_config(DRAFT_DIR / "config.yaml")
    cfg.data_dir = str(ROOT / "data")
    cfg.start_date = warmup_start
    cfg.end_date = end_date
    store = LocalDataStore(cfg.data_dir)
    data_full, _, _ = build_strategy_data(cfg, store=store)
    data_eval = data_full.slice_dates(eval_start, end_date)
    engine = BacktestEngine(cfg.portfolio, cfg.execution, cfg.costs)

    sched = resolve_cost_schedule("1810.HK", cfg.costs)
    resolved_costs = {
        "HK": {
            "market": sched.market,
            "commission_rate": sched.commission_rate,
            "min_commission": sched.min_commission,
            "stamp_duty_buy": sched.stamp_duty_buy,
            "stamp_duty_sell": sched.stamp_duty_sell,
            "transfer_fee_rate": sched.transfer_fee_rate,
            "slippage_bps": sched.slippage_bps,
            "cost_multiplier": sched.cost_multiplier,
        }
    }

    runs = {
        "P1_Pivot26_Strict7_vsPrevClose": run_pivot_buffer_simulation(
            data_full, pivot_price=26.0, base_pct=0.05, buffer_pct=0.02,
            order_mode="strict_7pct", reference="prev_close", trend_window=20,
            require_uptrend_for_sell=True, cost_config=cfg.costs, eval_start_date=eval_start,
        ),
        "P2_Pivot26_Strict7_vsOpen": run_pivot_buffer_simulation(
            data_full, pivot_price=26.0, base_pct=0.05, buffer_pct=0.02,
            order_mode="strict_7pct", reference="open", trend_window=20,
            require_uptrend_for_sell=True, cost_config=cfg.costs, eval_start_date=eval_start,
        ),
        "P3_Pivot26_TwoTier5and7_vsPrevClose": run_pivot_buffer_simulation(
            data_full, pivot_price=26.0, base_pct=0.05, buffer_pct=0.02,
            order_mode="two_tier_5_7", reference="prev_close", trend_window=20,
            require_uptrend_for_sell=True, cost_config=cfg.costs, eval_start_date=eval_start,
        ),
        "P4_Pivot26_TwoTier5and7_vsOpen": run_pivot_buffer_simulation(
            data_full, pivot_price=26.0, base_pct=0.05, buffer_pct=0.02,
            order_mode="two_tier_5_7", reference="open", trend_window=20,
            require_uptrend_for_sell=True, cost_config=cfg.costs, eval_start_date=eval_start,
        ),
        "D1_DynamicSMA60_TwoTier5and7_vsPrevClose": run_pivot_buffer_simulation(
            data_full, pivot_price=None, dynamic_pivot_window=60, base_pct=0.05, buffer_pct=0.02,
            order_mode="two_tier_5_7", reference="prev_close", trend_window=20,
            require_uptrend_for_sell=True, cost_config=cfg.costs, eval_start_date=eval_start,
        ),
        "D2_DynamicSMA60_Strict7_vsPrevClose": run_pivot_buffer_simulation(
            data_full, pivot_price=None, dynamic_pivot_window=60, base_pct=0.05, buffer_pct=0.02,
            order_mode="strict_7pct", reference="prev_close", trend_window=20,
            require_uptrend_for_sell=True, cost_config=cfg.costs, eval_start_date=eval_start,
        ),
        "Old_B2_Plain5pct_vsPrevClose": run_intraday_limit_simulation(
            data_eval, symbol="1810.HK", drop_pct=0.05, surge_pct=0.05, reference="prev_close", cost_config=cfg.costs
        ),
        "Baseline_BuyAndHold_1810HK": engine.run(
            FunctionStrategy(lambda d: pd.DataFrame(1.0, index=d.dates, columns=d.symbols), name="buy_and_hold_1810"),
            data_eval,
        ),
    }

    rows = []
    curves = {}
    orders_dump = {}
    for name, res in runs.items():
        m = compute_metrics(res)
        rows.append({"variant": name, **m})
        curves[name] = res.equity
        orders_dump[name] = {
            "orders": res.orders.to_dict(orient="records"),
            "trades": res.trades.to_dict(orient="records"),
        }
        if name in ("P1_Pivot26_Strict7_vsPrevClose", "P3_Pivot26_TwoTier5and7_vsPrevClose", "P4_Pivot26_TwoTier5and7_vsOpen", "D1_DynamicSMA60_TwoTier5and7_vsPrevClose"):
            generate_html_report(
                res, m, OUT_DIR / f"report_{label}_{name}.html",
                title=f"Xiaomi 1810.HK ({label}) — {name}", resolved_costs=resolved_costs,
            )

    if runs["P1_Pivot26_Strict7_vsPrevClose"].benchmark_equity is not None:
        curves["Benchmark_HSI"] = runs["P1_Pivot26_Strict7_vsPrevClose"].benchmark_equity

    fig = plot_experiment_comparison(curves)
    fig.update_layout(title=f"Xiaomi (1810.HK) Pivot-26 Strategy Comparison — {label}")
    fig.write_html(str(OUT_DIR / f"comparison_{label}.html"))

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / f"comparison_{label}.csv", index=False)

    print(f"\n================ {label} ({eval_start} .. {end_date}) ================")
    cols = ["variant", "total_return", "cagr", "sharpe", "max_drawdown", "win_rate", "closed_trades", "order_count", "avg_exposure", "total_costs"]
    print(df[cols].to_string(index=False))

    if label == "4M":
        for k in ("P1_Pivot26_Strict7_vsPrevClose", "P3_Pivot26_TwoTier5and7_vsPrevClose", "P4_Pivot26_TwoTier5and7_vsOpen"):
            r = runs[k]
            print(f"\n--- 4M {k} ORDERS ({len(r.orders)}) ---")
            if not r.orders.empty:
                print(r.orders[["date", "side", "real_shares", "exec_price", "fill_price", "total_fee", "reason"]].to_string(index=False))
            if not r.trades.empty:
                print(f"--- 4M {k} CLOSED TRADES ({len(r.trades)}) ---")
                print(r.trades[["entry_date", "exit_date", "holding_days", "entry_price", "exit_price", "net_pnl", "return_pct"]].to_string(index=False))

    return {"summary": rows, "details": orders_dump}


def main() -> None:
    res_4m = run_window("4M", "2026-04-01", "2026-08-01", "2026-12-01")
    res_1y = run_window("1Y", "2025-08-01", "2025-12-01", "2026-12-01")
    res_7y = run_window("7Y", "2019-08-01", "2020-01-02", "2026-12-01")
    (OUT_DIR / "pivot26_summary.json").write_text(
        json.dumps({"4M": res_4m["summary"], "1Y": res_1y["summary"], "7Y": res_7y["summary"]}, indent=2, default=str),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
