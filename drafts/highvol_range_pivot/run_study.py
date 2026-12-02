"""End-to-end empirical study for the 2D Regime (High-Vol Sideways) Dynamic-Pivot Top-3 + 30% Safety-Buffer Strategy.

Evaluates:
1. 2x3 Volatility x Trend regime distribution across full CSI 300 (300 CN stocks) and HK universe.
2. Portfolio-level comparison across CSI 300 and HK:
   - Mode A1: Pre-market limit orders with fixed 30% safety buffer (strict price limits)
   - Mode A2: Pre-market limit orders with slope-adaptive safety buffer (around 30%)
   - Mode A3: Pre-market limit orders with CN main-board limit clipping (for CN comparison)
   - Mode B: Standard QuantLab `next_open` engine (`HighVolRangePivotStrategy`)
3. Spotlight single-stock deep dives with interactive Regime + Dynamic Pivot + Trades Plotly charts
   (`1810.HK` Xiaomi, `9988.HK` Alibaba, `300033.SZ` Flush, `300014.SZ` EVE Energy).
4. Full statistical validation (Newey-West, Bootstrap, Permutation, PSR, Cost Sensitivity, Regimes)
   on the best portfolio runs.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from quantlab.analytics.metrics import compute_metrics
from quantlab.analytics.plots import (
    generate_html_report,
    plot_experiment_comparison,
    plot_stock_regime_and_trades,
)
from quantlab.backtest.costs import resolve_cost_schedule
from quantlab.backtest.engine import BacktestEngine
from quantlab.config import CostConfig, load_config
from quantlab.data.storage import LocalDataStore
from quantlab.runner import build_strategy_data
from quantlab.strategies.examples.highvol_range_pivot import (
    HighVolRangePivotStrategy,
    run_highvol_range_limit_sim,
)
from quantlab.strategies.regime_classifier import (
    classify_stock_regimes,
    summarize_regime_distribution,
)
from quantlab.validation.regimes import analyze_market_regimes
from quantlab.validation.statistics import (
    block_bootstrap_metrics,
    newey_west_tstat,
    permutation_test_returns,
    probabilistic_sharpe_ratio,
)

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).resolve().parent / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _resolved_costs_dict(symbol: str, cost_cfg: CostConfig) -> dict[str, dict]:
    sched = resolve_cost_schedule(symbol, cost_cfg)
    return {
        sched.market: {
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


def _stat_diag(returns: pd.Series) -> dict:
    return {
        "newey_west": newey_west_tstat(returns),
        "bootstrap": block_bootstrap_metrics(returns, n_samples=500, block_size=10, seed=42),
        "permutation": permutation_test_returns(returns, n_samples=300, seed=42),
        "psr": probabilistic_sharpe_ratio(returns),
    }


def run_portfolio_study(name: str, config_path: Path, max_positions: int) -> dict:
    cfg = load_config(config_path)
    cfg.data_dir = str(ROOT / "data")
    store = LocalDataStore(cfg.data_dir)
    data, _, symbols = build_strategy_data(cfg, store=store)

    p = cfg.strategy.params
    panel = classify_stock_regimes(
        data,
        window=int(p.get("window", 60)),
        vol_mode=p.get("vol_mode", "auto"),
        vol_top_pct=float(p.get("vol_top_pct", 0.40)),
        min_high_vol_cs=float(p.get("min_high_vol_cs", 0.32)),
        min_high_vol_abs=float(p.get("min_high_vol_abs", 0.35)),
        min_box_width=float(p.get("min_box_width", 0.18)),
        er_trend_threshold=float(p.get("er_trend_threshold", 0.25)),
        r2_trend_threshold=float(p.get("r2_trend_threshold", 0.45)),
        net_ret_trend_threshold=float(p.get("net_ret_trend_threshold", 0.12)),
        confirm_days=int(p.get("confirm_days", 3)),
        pivot_mode=p.get("pivot_mode", "midpoint"),
        extreme_rank_k=int(p.get("extreme_rank_k", 3)),
    )
    dist_df = summarize_regime_distribution(panel)

    # Top stocks by time spent in HIGH_VOL + SIDEWAYS
    hv_share = panel.is_highvol_sideways.mean().sort_values(ascending=False)

    # Mode A1: Limit order, fixed 30% safety buffer, strict price limits
    res_a1, _ = run_highvol_range_limit_sim(
        data,
        regime_panel=panel,
        buffer_ratio=0.30,
        slope_adaptive=False,
        clip_to_price_limit=False,
        max_positions=max_positions,
        initial_cash=cfg.portfolio.initial_cash,
        cost_config=cfg.costs,
    )
    # Mode A2: Limit order, slope-adaptive safety buffer (~30%), strict price limits
    res_a2, _ = run_highvol_range_limit_sim(
        data,
        regime_panel=panel,
        buffer_ratio=0.30,
        slope_adaptive=True,
        clip_to_price_limit=False,
        max_positions=max_positions,
        initial_cash=cfg.portfolio.initial_cash,
        cost_config=cfg.costs,
    )
    # Mode A3: Limit order, fixed 30% buffer, clipped inside CN price limit board
    res_a3, _ = run_highvol_range_limit_sim(
        data,
        regime_panel=panel,
        buffer_ratio=0.30,
        slope_adaptive=False,
        clip_to_price_limit=True,
        max_positions=max_positions,
        initial_cash=cfg.portfolio.initial_cash,
        cost_config=cfg.costs,
    )
    # Mode B: Standard QuantLab next_open engine
    engine = BacktestEngine(cfg.portfolio, cfg.execution, cfg.costs)
    strat_b = HighVolRangePivotStrategy(**cfg.strategy.params)
    res_b = engine.run(strat_b, data)

    runs = {
        f"{name}_A1_LimitFixed30_Strict": res_a1,
        f"{name}_A2_LimitSlope30_Strict": res_a2,
        f"{name}_A3_LimitFixed30_Clipped": res_a3,
        f"{name}_B_EOD_NextOpen": res_b,
    }

    rows = []
    curves = {}
    rc = _resolved_costs_dict(symbols[0], cfg.costs)
    for rname, res in runs.items():
        m = compute_metrics(res)
        rows.append({"variant": rname, **m, "exec_stats": res.execution_stats})
        curves[rname] = res.equity

    if res_a1.benchmark_equity is not None:
        curves[f"{name}_Benchmark"] = res_a1.benchmark_equity

    # Generate HTML reports for A1 (primary fixed 30%), A2 (slope 30%), and B (next_open)
    for tag, res in [("A1_Fixed30", res_a1), ("A2_Slope30", res_a2), ("B_NextOpen", res_b)]:
        m = compute_metrics(res)
        generate_html_report(
            res, m, OUT_DIR / f"report_{name}_{tag}.html",
            title=f"{name} High-Vol Sideways Pivot — {tag}", resolved_costs=rc,
        )

    fig_cmp = plot_experiment_comparison(curves)
    fig_cmp.update_layout(title=f"{name} High-Vol Sideways Pivot — Variants Comparison")
    fig_cmp.write_html(str(OUT_DIR / f"comparison_{name}.html"))

    df_rows = pd.DataFrame([{k: v for k, v in r.items() if k != "exec_stats"} for r in rows])
    df_rows.to_csv(OUT_DIR / f"comparison_{name}.csv", index=False)

    print(f"\n================ {name} PORTFOLIO ({len(symbols)} symbols) ================")
    print("Regime Distribution:")
    print(dist_df.to_string(index=False))
    print("\nTop 8 HIGH_VOL+SIDEWAYS stocks:")
    print(hv_share.head(8).to_string())
    cols = ["variant", "total_return", "cagr", "sharpe", "max_drawdown", "win_rate", "profit_factor", "closed_trades", "avg_exposure", "total_costs"]
    print("\nPerformance Comparison:")
    print(df_rows[cols].to_string(index=False))
    print("\nA1 Limit Execution Stats:", res_a1.execution_stats)
    print("A2 Slope Execution Stats:", res_a2.execution_stats)
    print("A3 Clipped Execution Stats:", res_a3.execution_stats)

    market_px = data.benchmark if data.benchmark is not None else data.close.mean(axis=1)
    return {
        "n_symbols": len(symbols),
        "regime_distribution": dist_df.to_dict(orient="records"),
        "top_hv_sideways_stocks": {k: float(v) for k, v in hv_share.head(10).items()},
        "variants": rows,
        "stats_A1": _stat_diag(res_a1.returns),
        "stats_A2": _stat_diag(res_a2.returns),
        "stats_B": _stat_diag(res_b.returns),
        "regimes_A1": analyze_market_regimes(res_a1.returns, market_px).to_dict(orient="records"),
    }


def run_single_stock_spotlights(symbols: list[str]) -> list[dict]:
    store = LocalDataStore(ROOT / "data")
    out_rows = []
    for sym in symbols:
        is_hk = sym.endswith(".HK")
        cost_cfg = CostConfig(
            market="HK" if is_hk else "CN",
            commission_rate=0.0003 if is_hk else 0.00025,
            min_commission=3.0 if is_hk else 5.0,
            stamp_duty_buy=0.0010 if is_hk else 0.0,
            stamp_duty_sell=0.0010 if is_hk else 0.0005,
            transfer_fee_rate=0.000085 if is_hk else 0.00001,
            slippage_bps=5.0,
        )
        cfg = load_config(ROOT / ("configs/hk_highvol_range_pivot.yaml" if is_hk else "configs/cn_highvol_range_pivot.yaml"))
        cfg.data_dir = str(ROOT / "data")
        cfg.universe = None
        cfg.symbols = [sym]
        data, _, _ = build_strategy_data(cfg, store=store)

        res_lim, panel = run_highvol_range_limit_sim(
            data,
            window=60,
            vol_mode="absolute",
            min_high_vol_abs=0.35,
            min_box_width=0.18,
            buffer_ratio=0.30,
            slope_adaptive=True,
            clip_to_price_limit=False,
            max_positions=1,
            initial_cash=1_000_000.0,
            cost_config=cost_cfg,
        )
        m = compute_metrics(res_lim)
        fig = plot_stock_regime_and_trades(
            data.close[sym],
            panel,
            res_lim.orders,
            sym,
            title=f"{sym} — High-Vol Sideways (Shaded), Dynamic Pivot & Top-3 + 30% Buffer Trades",
        )
        rc = _resolved_costs_dict(sym, cost_cfg)
        generate_html_report(
            res_lim,
            m,
            OUT_DIR / f"spotlight_{sym}.html",
            title=f"Spotlight {sym} — High-Vol Sideways Pivot (Slope 30% Buffer)",
            extra_figures=[("Regime, Dynamic Pivot & Executed Trades", fig)],
            resolved_costs=rc,
        )
        out_rows.append(
            {
                "symbol": sym,
                "hv_sideways_pct": float(panel.is_highvol_sideways[sym].mean()),
                **m,
                "exec_stats": res_lim.execution_stats,
            }
        )
    sp_df = pd.DataFrame([{k: v for k, v in r.items() if k != "exec_stats"} for r in out_rows])
    print("\n================ SINGLE-STOCK SPOTLIGHTS (Slope 30% Limit Sim) ================")
    cols = ["symbol", "hv_sideways_pct", "total_return", "cagr", "sharpe", "max_drawdown", "win_rate", "closed_trades", "total_costs"]
    print(sp_df[cols].to_string(index=False))
    return out_rows


def main() -> None:
    cn_res = run_portfolio_study("CSI300", ROOT / "configs/cn_highvol_range_pivot.yaml", max_positions=10)
    hk_res = run_portfolio_study("HK", ROOT / "configs/hk_highvol_range_pivot.yaml", max_positions=4)
    spotlights = run_single_stock_spotlights(["1810.HK", "9988.HK", "300033.SZ", "300014.SZ"])

    (OUT_DIR / "study_summary.json").write_text(
        json.dumps({"CSI300": cn_res, "HK": hk_res, "spotlights": spotlights}, indent=2, default=str),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
