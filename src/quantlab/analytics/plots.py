"""Interactive Plotly visualizations and standalone HTML report generator."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from quantlab.analytics.metrics import (
    drawdown_series,
    monthly_returns_table,
    rolling_metrics,
)

if TYPE_CHECKING:
    from quantlab.backtest.engine import BacktestResult


def plot_equity_and_drawdown(result: BacktestResult, title: str | None = None) -> go.Figure:
    """Plot cumulative equity curve (with optional benchmark) and underwater drawdown."""
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.06,
        row_heights=[0.7, 0.3],
        subplot_titles=("Portfolio Equity Curve", "Drawdown (%)"),
    )

    eq_norm = result.equity / float(result.equity.iloc[0])
    fig.add_trace(
        go.Scatter(x=eq_norm.index, y=eq_norm.values, name=result.strategy_name, line=dict(color="#1f77b4", width=2)),
        row=1,
        col=1,
    )

    if result.benchmark_equity is not None:
        bm_norm = result.benchmark_equity / float(result.benchmark_equity.iloc[0])
        fig.add_trace(
            go.Scatter(
                x=bm_norm.index,
                y=bm_norm.values,
                name="Benchmark",
                line=dict(color="#7f7f7f", width=1.6, dash="dash"),
            ),
            row=1,
            col=1,
        )

    dd = drawdown_series(result.equity) * 100.0
    fig.add_trace(
        go.Scatter(
            x=dd.index,
            y=dd.values,
            name="Drawdown",
            fill="tozeroy",
            line=dict(color="#d62728", width=1.2),
            fillcolor="rgba(214, 39, 40, 0.25)",
        ),
        row=2,
        col=1,
    )

    fig.update_yaxes(title_text="Normalized Equity", row=1, col=1)
    fig.update_yaxes(title_text="DD (%)", row=2, col=1)
    fig.update_layout(
        title=title or f"Backtest Performance — {result.strategy_name}",
        template="plotly_white",
        height=620,
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def plot_monthly_returns_heatmap(result: BacktestResult) -> go.Figure:
    """Plot Year x Month returns heatmap."""
    tbl = monthly_returns_table(result.returns)
    if tbl.empty:
        return go.Figure()

    z = tbl.values * 100.0
    text = np.where(np.isnan(z), "", np.vectorize(lambda v: f"{v:.1f}%")(np.nan_to_num(z)))
    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=list(tbl.columns),
            y=[str(y) for y in tbl.index],
            text=text,
            texttemplate="%{text}",
            colorscale="RdYlGn",
            zmid=0.0,
            colorbar=dict(title="Return %"),
        )
    )
    fig.update_layout(
        title="Monthly & Annual Returns (%)",
        template="plotly_white",
        height=max(300, 55 * len(tbl) + 120),
        yaxis=dict(autorange="reversed"),
    )
    return fig


def plot_rolling_performance(result: BacktestResult, window: int = 63) -> go.Figure:
    """Plot rolling Sharpe ratio and gross market exposure."""
    rm = rolling_metrics(result.returns, result.benchmark_returns, window=window)
    gross_exp = result.weights.abs().sum(axis=1) * 100.0

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        subplot_titles=(f"Rolling {window}d Sharpe Ratio", "Gross Market Exposure (%)"),
    )

    fig.add_trace(
        go.Scatter(x=rm.index, y=rm["rolling_sharpe"], name="Rolling Sharpe", line=dict(color="#2ca02c")),
        row=1,
        col=1,
    )
    fig.add_hline(y=0.0, line_dash="dot", line_color="gray", row=1, col=1)

    fig.add_trace(
        go.Scatter(
            x=gross_exp.index,
            y=gross_exp.values,
            name="Exposure (%)",
            fill="tozeroy",
            line=dict(color="#9467bd"),
            fillcolor="rgba(148, 103, 189, 0.2)",
        ),
        row=2,
        col=1,
    )

    fig.update_yaxes(title_text="Sharpe", row=1, col=1)
    fig.update_yaxes(title_text="Exposure (%)", range=[0, 110], row=2, col=1)
    fig.update_layout(title="Rolling Performance & Market Exposure", template="plotly_white", height=520)
    return fig


def plot_trade_distribution(result: BacktestResult) -> go.Figure:
    """Plot histogram of closed round-trip trade returns."""
    if result.trades.empty:
        fig = go.Figure()
        fig.update_layout(title="Closed Trade Return Distribution (No closed trades)", template="plotly_white")
        return fig

    rets = result.trades["return_pct"] * 100.0
    fig = go.Figure(
        data=[
            go.Histogram(
                x=rets,
                nbinsx=min(30, max(10, len(rets) // 2)),
                marker_color="#1f77b4",
                opacity=0.8,
                name="Trade Return (%)",
            )
        ]
    )
    fig.add_vline(x=0.0, line_dash="dash", line_color="#d62728")
    fig.update_layout(
        title=f"Closed Trade Return Distribution (n={len(rets)})",
        xaxis_title="Net Trade Return (%)",
        yaxis_title="Count",
        template="plotly_white",
        height=380,
    )
    return fig


def plot_parameter_heatmap(
    sweep_summary: pd.DataFrame,
    x_param: str,
    y_param: str,
    metric: str = "sharpe",
) -> go.Figure:
    """Plot 2D parameter sensitivity heatmap for robustness inspection."""
    piv = sweep_summary.pivot_table(index=y_param, columns=x_param, values=metric, aggfunc="mean")
    fig = go.Figure(
        data=go.Heatmap(
            z=piv.values,
            x=[str(c) for c in piv.columns],
            y=[str(r) for r in piv.index],
            colorscale="Viridis",
            colorbar=dict(title=metric),
        )
    )
    fig.update_layout(
        title=f"Parameter Sensitivity Heatmap ({metric})",
        xaxis_title=x_param,
        yaxis_title=y_param,
        template="plotly_white",
        height=450,
    )
    return fig


def plot_cost_sensitivity(cost_df: pd.DataFrame) -> go.Figure:
    """Plot Sharpe and CAGR across transaction-cost multipliers."""
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(
        go.Scatter(x=cost_df["cost_multiplier"], y=cost_df["sharpe"], mode="lines+markers", name="Sharpe"),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=cost_df["cost_multiplier"],
            y=cost_df["cagr"] * 100.0,
            mode="lines+markers",
            name="CAGR (%)",
            line=dict(dash="dash"),
        ),
        secondary_y=True,
    )
    fig.add_hline(y=0.0, line_dash="dot", line_color="gray")
    fig.update_xaxes(title_text="Transaction Cost Multiplier (1.0x = Baseline)")
    fig.update_yaxes(title_text="Sharpe Ratio", secondary_y=False)
    fig.update_yaxes(title_text="CAGR (%)", secondary_y=True)
    fig.update_layout(title="Transaction Cost Sensitivity", template="plotly_white", height=400)
    return fig


def plot_regime_performance(regime_df: pd.DataFrame) -> go.Figure:
    """Bar chart comparing annualized return and Sharpe across market regimes."""
    fig = go.Figure()
    fig.add_trace(
        go.Bar(name="Sharpe", x=regime_df["regime"], y=regime_df["sharpe"], marker_color="#1f77b4")
    )
    fig.add_trace(
        go.Bar(
            name="Ann. Return (%)",
            x=regime_df["regime"],
            y=regime_df["ann_return"] * 100.0,
            marker_color="#2ca02c",
        )
    )
    fig.update_layout(
        barmode="group",
        title="Performance by Market Regime",
        template="plotly_white",
        height=400,
    )
    return fig


def plot_experiment_comparison(equity_curves: dict[str, pd.Series]) -> go.Figure:
    """Overlay normalized equity curves across multiple experiments."""
    fig = go.Figure()
    for label, eq in equity_curves.items():
        if eq.empty:
            continue
        norm = eq / float(eq.iloc[0])
        fig.add_trace(go.Scatter(x=norm.index, y=norm.values, name=label, mode="lines"))
    fig.update_layout(
        title="Experiment Comparison — Normalized Equity Curves",
        xaxis_title="Date",
        yaxis_title="Normalized Equity",
        template="plotly_white",
        height=500,
        hovermode="x unified",
    )
    return fig


def plot_stock_regime_and_trades(
    close: pd.Series,
    regime_panel: Any,
    orders: pd.DataFrame,
    symbol: str,
    title: str | None = None,
) -> go.Figure:
    """Plot a single stock's price, dynamic pivot/box, HIGH_VOL+SIDEWAYS shading, and buy/sell markers."""
    dates = close.index
    fig = go.Figure()

    # Shade contiguous HIGH_VOL + SIDEWAYS activation windows
    hv_sw = regime_panel.is_highvol_sideways[symbol].reindex(dates).fillna(False).to_numpy(dtype=bool)
    in_seg = False
    seg_start = None
    for i, flag in enumerate(hv_sw):
        if flag and not in_seg:
            seg_start = dates[i]
            in_seg = True
        elif (not flag) and in_seg:
            fig.add_vrect(
                x0=seg_start,
                x1=dates[i - 1],
                fillcolor="rgba(255, 193, 7, 0.16)",
                line_width=0,
                layer="below",
            )
            in_seg = False
    if in_seg and seg_start is not None:
        fig.add_vrect(
            x0=seg_start,
            x1=dates[-1],
            fillcolor="rgba(255, 193, 7, 0.16)",
            line_width=0,
            layer="below",
        )

    # Box High / Low & Dynamic Pivot
    box_h = regime_panel.box_high[symbol].reindex(dates)
    box_l = regime_panel.box_low[symbol].reindex(dates)
    piv = regime_panel.pivot[symbol].reindex(dates)

    fig.add_trace(
        go.Scatter(x=dates, y=box_h, name="Box High (60d)", line={"color": "rgba(150,150,150,0.45)", "dash": "dot", "width": 1})
    )
    fig.add_trace(
        go.Scatter(x=dates, y=box_l, name="Box Low (60d)", line={"color": "rgba(150,150,150,0.45)", "dash": "dot", "width": 1})
    )
    fig.add_trace(
        go.Scatter(x=dates, y=piv, name="Dynamic Pivot", line={"color": "#ff7f0e", "dash": "dash", "width": 1.6})
    )
    fig.add_trace(
        go.Scatter(x=dates, y=close.values, name=f"{symbol} Close", line={"color": "#1f77b4", "width": 1.8})
    )

    if orders is not None and not orders.empty:
        sym_ord = orders[orders["symbol"] == symbol]
        buys = sym_ord[sym_ord["side"] == "buy"]
        sells_target = sym_ord[(sym_ord["side"] == "sell") & (sym_ord["reason"] != "regime_exit")]
        sells_regime = sym_ord[(sym_ord["side"] == "sell") & (sym_ord["reason"] == "regime_exit")]

        if not buys.empty:
            fig.add_trace(
                go.Scatter(
                    x=pd.to_datetime(buys["date"]),
                    y=buys["fill_price"],
                    mode="markers",
                    name="Buy (Drop Trigger)",
                    marker={"symbol": "triangle-up", "size": 11, "color": "#2ca02c", "line": {"width": 1, "color": "#0b4f15"}},
                )
            )
        if not sells_target.empty:
            fig.add_trace(
                go.Scatter(
                    x=pd.to_datetime(sells_target["date"]),
                    y=sells_target["fill_price"],
                    mode="markers",
                    name="Sell (Surge Target)",
                    marker={"symbol": "triangle-down", "size": 11, "color": "#d62728", "line": {"width": 1, "color": "#610b0b"}},
                )
            )
        if not sells_regime.empty:
            fig.add_trace(
                go.Scatter(
                    x=pd.to_datetime(sells_regime["date"]),
                    y=sells_regime["fill_price"],
                    mode="markers",
                    name="Sell (Regime Exit)",
                    marker={"symbol": "x", "size": 10, "color": "#9467bd"},
                )
            )

    fig.update_layout(
        title=title or f"{symbol} — High-Vol Sideways Regime (Shaded), Dynamic Pivot & Executed Trades",
        xaxis_title="Date",
        yaxis_title="Adjusted Price",
        template="plotly_white",
        height=520,
        hovermode="x unified",
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1},
    )
    return fig


def generate_html_report(
    result: BacktestResult,
    metrics: dict[str, Any],
    output_path: str | Path,
    *,
    title: str | None = None,
    extra_figures: list[tuple[str, go.Figure]] | None = None,
    resolved_costs: dict[str, dict[str, Any]] | None = None,
) -> Path:
    """Assemble an interactive standalone HTML performance report with cost & fee breakdown."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    figs: list[tuple[str, go.Figure]] = [
        ("Equity & Drawdown", plot_equity_and_drawdown(result, title=title)),
        ("Monthly Returns", plot_monthly_returns_heatmap(result)),
        ("Rolling Performance & Exposure", plot_rolling_performance(result)),
        ("Trade Return Distribution", plot_trade_distribution(result)),
    ]
    if extra_figures:
        figs.extend(extra_figures)

    def _fmt(key: str, val: Any) -> str:
        if not isinstance(val, (int, float)):
            return str(val)
        pct_keys = {
            "total_return", "cagr", "annual_volatility", "max_drawdown", "win_rate",
            "avg_trade_return", "avg_exposure", "time_in_market", "benchmark_total_return",
            "benchmark_cagr", "excess_return", "excess_cagr", "alpha", "tracking_error",
            "cost_drag_pct",
        }
        if key in pct_keys:
            return f"{val:.2%}"
        if key in ("closed_trades", "order_count", "max_dd_duration"):
            return f"{val:.0f}"
        if key in (
            "total_commission",
            "total_stamp_duty",
            "total_transfer_fee",
            "total_fees",
            "total_slippage",
            "total_costs",
        ):
            return f"{val:,.2f}"
        return f"{val:.3f}"

    kpi_keys = [
        ("Total Return", "total_return"),
        ("CAGR", "cagr"),
        ("Sharpe", "sharpe"),
        ("Sortino", "sortino"),
        ("Max Drawdown", "max_drawdown"),
        ("Calmar", "calmar"),
        ("Win Rate", "win_rate"),
        ("Total Costs", "total_costs"),
        ("Cost Drag", "cost_drag_pct"),
        ("Turnover (Ann.)", "annual_turnover"),
    ]
    kpi_html = "".join(
        f'<div class="kpi"><div class="kpi-label">{label}</div><div class="kpi-val">{_fmt(k, metrics.get(k, 0.0))}</div></div>'
        for label, k in kpi_keys
    )

    # Transaction Cost & Fee Schedule section
    cost_section_html = ""
    cost_rate_rows = ""
    if resolved_costs:
        for mkt, sched in resolved_costs.items():
            ccy = "CNY" if mkt == "CN" else "HKD"
            cost_rate_rows += (
                f"<tr><td>{mkt}</td>"
                f"<td>{sched['commission_rate']:.4%} (min {sched['min_commission']:.1f} {ccy})</td>"
                f"<td>Buy {sched['stamp_duty_buy']:.4%} / Sell {sched['stamp_duty_sell']:.4%}</td>"
                f"<td>{sched['transfer_fee_rate']:.5%}</td>"
                f"<td>{sched['slippage_bps']:.1f} bps</td>"
                f"<td>{sched['cost_multiplier']:.2f}x</td></tr>"
            )

    cost_breakdown_html = (
        f"<table><thead><tr><th>Cost Item</th><th style='text-align:right'>Amount</th></tr></thead><tbody>"
        f"<tr><td>Commission (佣金)</td><td style='text-align:right'>{_fmt('total_commission', metrics.get('total_commission', 0.0))}</td></tr>"
        f"<tr><td>Stamp Duty (印花税)</td><td style='text-align:right'>{_fmt('total_stamp_duty', metrics.get('total_stamp_duty', 0.0))}</td></tr>"
        f"<tr><td>Transfer / Regulatory Fees (过户/征费)</td><td style='text-align:right'>{_fmt('total_transfer_fee', metrics.get('total_transfer_fee', 0.0))}</td></tr>"
        f"<tr><td>Slippage Estimate (滑点)</td><td style='text-align:right'>{_fmt('total_slippage', metrics.get('total_slippage', 0.0))}</td></tr>"
        f"<tr><th>Total Friction Costs (总交易成本)</th><th style='text-align:right'>{_fmt('total_costs', metrics.get('total_costs', 0.0))} ({_fmt('cost_drag_pct', metrics.get('cost_drag_pct', 0.0))} of init cash)</th></tr>"
        f"</tbody></table>"
    )
    rate_table_html = (
        f"<table><thead><tr><th>Market</th><th>Commission</th><th>Stamp Duty</th><th>Transfer/Levy</th><th>Slippage</th><th>Multiplier</th></tr></thead><tbody>{cost_rate_rows}</tbody></table>"
        if cost_rate_rows
        else ""
    )
    cost_section_html = f"""
  <section>
    <h2>Transaction Cost &amp; Fee Assumptions (佣金、税费与滑点明细)</h2>
    {rate_table_html}
    <div style="margin-top: 14px;">{cost_breakdown_html}</div>
  </section>"""

    rows_html = "".join(
        f"<tr><td>{k}</td><td style='text-align:right'>{_fmt(k, v)}</td></tr>"
        for k, v in metrics.items()
    )

    charts_html_parts: list[str] = []
    for idx, (sec_title, fig) in enumerate(figs):
        include_js = "cdn" if idx == 0 else False
        chart_div = fig.to_html(full_html=False, include_plotlyjs=include_js)
        charts_html_parts.append(f"<section><h2>{sec_title}</h2>{chart_div}</section>")

    page_title = title or f"QuantLab Report — {result.strategy_name}"
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>{page_title}</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; margin: 24px auto; max-width: 1200px; color: #222; background: #fafafa; padding: 0 20px; }}
  h1 {{ margin-bottom: 4px; }}
  .subtitle {{ color: #666; margin-bottom: 20px; font-size: 14px; }}
  .kpi-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(140px, 1fr)); gap: 12px; margin-bottom: 24px; }}
  .kpi {{ background: white; border: 1px solid #e5e7eb; border-radius: 8px; padding: 14px; box-shadow: 0 1px 2px rgba(0,0,0,0.03); }}
  .kpi-label {{ font-size: 12px; color: #6b7280; text-transform: uppercase; letter-spacing: 0.03em; }}
  .kpi-val {{ font-size: 22px; font-weight: 600; margin-top: 4px; color: #111827; }}
  section {{ background: white; border: 1px solid #e5e7eb; border-radius: 8px; padding: 18px; margin-bottom: 20px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 14px; }}
  td, th {{ padding: 6px 10px; border-bottom: 1px solid #eee; }}
  th {{ text-align: left; background: #f9fafb; }}
</style>
</head>
<body>
  <h1>{page_title}</h1>
  <div class="subtitle">Parameters: {result.params} | Period: {result.equity.index.min().strftime('%Y-%m-%d')} to {result.equity.index.max().strftime('%Y-%m-%d')}</div>
  <div class="kpi-grid">{kpi_html}</div>
  {cost_section_html}
  {''.join(charts_html_parts)}
  <section>
    <h2>Full Metrics Summary</h2>
    <table style="max-width: 640px;"><thead><tr><th>Metric</th><th style="text-align:right">Value</th></tr></thead><tbody>{rows_html}</tbody></table>
  </section>
</body>
</html>"""

    out.write_text(html, encoding="utf-8")
    return out
