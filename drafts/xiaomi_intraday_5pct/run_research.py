"""End-to-end research & validation pipeline for Xiaomi (1810.HK) -5% Buy / +5% Sell strategy.

Runs:
1. Data quality audit on 1810.HK and event-frequency statistics (how often +/-5% occurs).
2. Four execution/definition variants + Buy-and-Hold 1810.HK + HSI benchmark comparison:
   - Variant A1: True intraday (Close/Open - 1 <= -5% / >= +5%), EOD signal -> next_open fill
   - Variant A2: Daily change (Close/PrevClose - 1 <= -5% / >= +5%), EOD signal -> next_open fill
   - Variant B1: Intraday conditional limit order vs today's Open (low <= open*0.95 / high >= open*1.05)
   - Variant B2: Intraday conditional limit order vs PrevClose (low <= prev_c*0.95 / high >= prev_c*1.05)
   - Baseline: Buy-and-Hold 1810.HK (with identical HK costs)
3. Full statistical validation suite on the strict next_open strategy (IS/OOS, Walk-Forward,
   6x6 parameter sensitivity grid [3%..8%], Cost Sensitivity, Block Bootstrap, Permutation,
   Newey-West HAC, PSR, Deflated Sharpe Ratio, CSCV PBO, Market Regime Analysis).
4. Saves interactive Plotly HTML reports, comparison chart, trades CSV, and summary JSON in drafts/xiaomi_intraday_5pct/outputs/.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

# Allow running directly as a script from repo root
ROOT = Path(__file__).resolve().parents[2]
DRAFT_DIR = Path(__file__).resolve().parent
OUT_DIR = DRAFT_DIR / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(DRAFT_DIR))

from strategy import XiaomiDropSurgeStrategy, run_intraday_limit_simulation  # noqa: E402

from quantlab.analytics.metrics import compute_metrics  # noqa: E402
from quantlab.analytics.plots import (  # noqa: E402
    generate_html_report,
    plot_cost_sensitivity,
    plot_experiment_comparison,
    plot_parameter_heatmap,
    plot_regime_performance,
)
from quantlab.backtest.costs import resolve_cost_schedule  # noqa: E402
from quantlab.backtest.engine import BacktestEngine  # noqa: E402
from quantlab.config import load_config  # noqa: E402
from quantlab.data.quality import check_ohlcv_quality  # noqa: E402
from quantlab.data.storage import LocalDataStore  # noqa: E402
from quantlab.runner import build_strategy_data, run_validation_suite  # noqa: E402
from quantlab.strategies.base import FunctionStrategy  # noqa: E402


def main() -> None:
    cfg = load_config(DRAFT_DIR / "config.yaml")
    cfg.data_dir = str(ROOT / "data")
    store = LocalDataStore(cfg.data_dir)

    # 1. Data quality & event frequency audit
    df_1810 = store.load_symbol("1810.HK", start_date=cfg.start_date, end_date=cfg.end_date)
    qrep = check_ohlcv_quality(df_1810, "1810.HK")
    oc_ret = (df_1810["adj_close"] / df_1810["adj_open"]) - 1.0
    cc_ret = df_1810["adj_close"].pct_change()
    low_vs_open = (df_1810["adj_low"] / df_1810["adj_open"]) - 1.0
    high_vs_open = (df_1810["adj_high"] / df_1810["adj_open"]) - 1.0
    low_vs_prev = (df_1810["adj_low"] / df_1810["adj_close"].shift(1)) - 1.0
    high_vs_prev = (df_1810["adj_high"] / df_1810["adj_close"].shift(1)) - 1.0

    event_stats = {
        "rows": int(len(df_1810)),
        "start_date": df_1810["date"].min().strftime("%Y-%m-%d"),
        "end_date": df_1810["date"].max().strftime("%Y-%m-%d"),
        "quality_passed": qrep.passed,
        "days_oc_drop_5pct": int((oc_ret <= -0.05).sum()),
        "days_oc_surge_5pct": int((oc_ret >= 0.05).sum()),
        "days_cc_drop_5pct": int((cc_ret <= -0.05).sum()),
        "days_cc_surge_5pct": int((cc_ret >= 0.05).sum()),
        "days_low_vs_open_drop_5pct": int((low_vs_open <= -0.05).sum()),
        "days_high_vs_open_surge_5pct": int((high_vs_open >= 0.05).sum()),
        "days_low_vs_prev_drop_5pct": int((low_vs_prev <= -0.05).sum()),
        "days_high_vs_prev_surge_5pct": int((high_vs_prev >= 0.05).sum()),
    }

    data, _, _ = build_strategy_data(cfg, store=store)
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

    # 2. Run all 4 strategy variants + Buy & Hold 1810.HK
    strat_oc = XiaomiDropSurgeStrategy(drop_pct=0.05, surge_pct=0.05, return_mode="open_to_close")
    res_oc = engine.run(strat_oc, data)

    strat_cc = XiaomiDropSurgeStrategy(drop_pct=0.05, surge_pct=0.05, return_mode="close_to_close")
    res_cc = engine.run(strat_cc, data)

    res_lim_open = run_intraday_limit_simulation(
        data, symbol="1810.HK", drop_pct=0.05, surge_pct=0.05, reference="open", cost_config=cfg.costs
    )
    res_lim_prev = run_intraday_limit_simulation(
        data, symbol="1810.HK", drop_pct=0.05, surge_pct=0.05, reference="prev_close", cost_config=cfg.costs
    )

    bh_strat = FunctionStrategy(
        lambda d: pd.DataFrame(1.0, index=d.dates, columns=d.symbols), name="buy_and_hold_1810"
    )
    res_bh = engine.run(bh_strat, data)

    variants = {
        "A1_EOD_OpenToClose_NextOpen": res_oc,
        "A2_EOD_CloseToClose_NextOpen": res_cc,
        "B1_IntradayLimit_vsOpen": res_lim_open,
        "B2_IntradayLimit_vsPrevClose": res_lim_prev,
        "Baseline_BuyAndHold_1810HK": res_bh,
    }

    comparison_rows = []
    equity_curves = {}
    for label, res in variants.items():
        m = compute_metrics(res)
        comparison_rows.append({"variant": label, **m})
        equity_curves[label] = res.equity

    if res_oc.benchmark_equity is not None:
        equity_curves["Benchmark_HSI"] = res_oc.benchmark_equity

    cmp_df = pd.DataFrame(comparison_rows)
    cmp_df.to_csv(OUT_DIR / "variants_comparison.csv", index=False)

    # Save trade logs for inspection
    res_oc.trades.to_csv(OUT_DIR / "trades_A1_open_to_close.csv", index=False)
    res_cc.trades.to_csv(OUT_DIR / "trades_A2_close_to_close.csv", index=False)
    res_lim_open.trades.to_csv(OUT_DIR / "trades_B1_intraday_limit_open.csv", index=False)
    res_lim_prev.trades.to_csv(OUT_DIR / "trades_B2_intraday_limit_prevclose.csv", index=False)

    # 3. Full validation suite on A1 (strict intraday open_to_close -> next_open) AND A2 (close_to_close -> next_open)
    val_oc = run_validation_suite(cfg, strategy=strat_oc, store=store)

    cfg_cc = cfg.model_copy(deep=True)
    cfg_cc.strategy.params["return_mode"] = "close_to_close"
    val_cc = run_validation_suite(cfg_cc, strategy=strat_cc, store=store)

    # 4. Generate interactive Plotly HTML reports
    extra_figs_a1 = []
    if val_oc.sweep is not None:
        extra_figs_a1.append(
            ("Parameter Sensitivity Heatmap (Sharpe)", plot_parameter_heatmap(val_oc.sweep.summary, "drop_pct", "surge_pct", metric="sharpe"))
        )
    if val_oc.validation and "cost_sensitivity" in val_oc.validation:
        extra_figs_a1.append(
            ("Transaction Cost Sensitivity", plot_cost_sensitivity(pd.DataFrame(val_oc.validation["cost_sensitivity"]["levels"])))
        )
    if val_oc.validation and "regimes" in val_oc.validation:
        extra_figs_a1.append(
            ("Market Regime Analysis", plot_regime_performance(pd.DataFrame(val_oc.validation["regimes"])))
        )

    generate_html_report(
        res_oc,
        val_oc.metrics,
        OUT_DIR / "report_A1_open_to_close.html",
        title="Xiaomi (1810.HK) — A1: Intraday Open->Close ±5% (Next-Open Fill)",
        extra_figures=extra_figs_a1,
        resolved_costs=resolved_costs,
    )
    generate_html_report(
        res_cc,
        val_cc.metrics,
        OUT_DIR / "report_A2_close_to_close.html",
        title="Xiaomi (1810.HK) — A2: Daily Close->Close ±5% (Next-Open Fill)",
        resolved_costs=resolved_costs,
    )
    generate_html_report(
        res_lim_open,
        compute_metrics(res_lim_open),
        OUT_DIR / "report_B1_intraday_limit_open.html",
        title="Xiaomi (1810.HK) — B1: Intraday Limit ±5% vs Open",
        resolved_costs=resolved_costs,
    )
    generate_html_report(
        res_lim_prev,
        compute_metrics(res_lim_prev),
        OUT_DIR / "report_B2_intraday_limit_prevclose.html",
        title="Xiaomi (1810.HK) — B2: Intraday Limit ±5% vs PrevClose",
        resolved_costs=resolved_costs,
    )

    fig_cmp = plot_experiment_comparison(equity_curves)
    fig_cmp.update_layout(title="Xiaomi (1810.HK) ±5% Strategy Variants vs Buy-and-Hold & HSI")
    fig_cmp.write_html(str(OUT_DIR / "variants_comparison.html"))

    # 5. Also run a quick parameter grid for B1 (intraday limit vs open) for honest comparison
    b1_grid_rows = []
    for dp in [0.03, 0.04, 0.05, 0.06, 0.07, 0.08]:
        for sp in [0.03, 0.04, 0.05, 0.06, 0.07, 0.08]:
            r = run_intraday_limit_simulation(
                data, symbol="1810.HK", drop_pct=dp, surge_pct=sp, reference="open", cost_config=cfg.costs
            )
            m = compute_metrics(r)
            b1_grid_rows.append({"drop_pct": dp, "surge_pct": sp, "cagr": m["cagr"], "sharpe": m["sharpe"], "max_drawdown": m["max_drawdown"], "closed_trades": m["closed_trades"], "win_rate": m["win_rate"]})
    b1_grid_df = pd.DataFrame(b1_grid_rows).sort_values("sharpe", ascending=False)
    b1_grid_df.to_csv(OUT_DIR / "b1_intraday_limit_grid.csv", index=False)

    summary_payload = {
        "event_stats": event_stats,
        "resolved_costs": resolved_costs,
        "variants_comparison": comparison_rows,
        "validation_A1_open_to_close": val_oc.validation,
        "validation_A2_close_to_close": val_cc.validation,
        "top5_grid_A1": val_oc.sweep.summary[["drop_pct", "surge_pct", "total_return", "cagr", "sharpe", "max_drawdown", "win_rate", "closed_trades"]].head(5).to_dict(orient="records") if val_oc.sweep else [],
        "top5_grid_A2": val_cc.sweep.summary[["drop_pct", "surge_pct", "total_return", "cagr", "sharpe", "max_drawdown", "win_rate", "closed_trades"]].head(5).to_dict(orient="records") if val_cc.sweep else [],
        "top5_grid_B1": b1_grid_df.head(5).to_dict(orient="records"),
        "b1_same_day_both_triggers": res_lim_open.execution_stats["same_day_both_triggers_days"],
        "b2_same_day_both_triggers": res_lim_prev.execution_stats["same_day_both_triggers_days"],
    }
    (OUT_DIR / "research_summary.json").write_text(
        json.dumps(summary_payload, indent=2, default=str), encoding="utf-8"
    )

    print("=== EVENT FREQUENCY (1810.HK) ===")
    print(json.dumps(event_stats, indent=2))
    print("\n=== VARIANTS COMPARISON ===")
    cols = ["variant", "total_return", "cagr", "sharpe", "max_drawdown", "win_rate", "profit_factor", "closed_trades", "avg_exposure", "total_costs", "cost_drag_pct"]
    print(cmp_df[cols].to_string(index=False))


if __name__ == "__main__":
    main()
