"""Performance analytics and Plotly visualization reports."""

from quantlab.analytics.metrics import (
    compute_benchmark_metrics,
    compute_metrics,
    compute_return_metrics,
    drawdown_durations,
    drawdown_series,
    format_metrics_summary,
    monthly_returns_table,
    rolling_metrics,
)
from quantlab.analytics.plots import (
    generate_html_report,
    plot_cost_sensitivity,
    plot_equity_and_drawdown,
    plot_experiment_comparison,
    plot_monthly_returns_heatmap,
    plot_parameter_heatmap,
    plot_regime_performance,
    plot_rolling_performance,
    plot_stock_regime_and_trades,
    plot_trade_distribution,
)

__all__ = [
    "compute_benchmark_metrics",
    "compute_metrics",
    "compute_return_metrics",
    "drawdown_durations",
    "drawdown_series",
    "format_metrics_summary",
    "generate_html_report",
    "monthly_returns_table",
    "plot_cost_sensitivity",
    "plot_equity_and_drawdown",
    "plot_experiment_comparison",
    "plot_monthly_returns_heatmap",
    "plot_parameter_heatmap",
    "plot_regime_performance",
    "plot_rolling_performance",
    "plot_stock_regime_and_trades",
    "plot_trade_distribution",
    "rolling_metrics",
]
