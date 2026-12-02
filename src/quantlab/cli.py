"""Command-line interface for QuantLab."""

from __future__ import annotations

from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from quantlab.analytics.metrics import format_metrics_summary
from quantlab.analytics.plots import plot_experiment_comparison
from quantlab.backtest.engine import BacktestEngine
from quantlab.backtest.sweep import run_parameter_sweep
from quantlab.config import load_config
from quantlab.data.constituents import sync_cn_index_universe, sync_hsi_universe
from quantlab.data.fundamentals import PointInTimeFundamentalsStore
from quantlab.data.storage import LocalDataStore
from quantlab.data.universe import load_universe
from quantlab.experiments.tracker import ExperimentTracker
from quantlab.runner import build_strategy_data, run_experiment, run_validation_suite
from quantlab.strategies.base import get_strategy, list_strategies

app = typer.Typer(name="quantlab", help="Personal quantitative research platform for A-share and HK markets.")
data_app = typer.Typer(help="Download, update, inspect, and validate local Parquet market data.")
exp_app = typer.Typer(help="List, inspect, and compare reproducible backtest experiments.")
strat_app = typer.Typer(help="Inspect registered strategies.")

app.add_typer(data_app, name="data")
app.add_typer(exp_app, name="experiments")
app.add_typer(strat_app, name="strategies")

console = Console()


@data_app.command("sync-universe")
def data_sync_universe(
    index_name: str = typer.Argument(..., help="Index universe to sync: csi300, csi500, or hsi"),
    pit_start_year: int | None = typer.Option(
        None,
        "--pit-start-year",
        help="Optional start year (e.g. 2020) to fetch historical point-in-time constituent snapshots (CN only)",
    ),
    data_dir: str = typer.Option("data", "--data-dir", help="Local data directory"),
) -> None:
    """Sync CSI 300, CSI 500, or Hang Seng constituent lists into data/universes/*.yaml."""
    univ_dir = Path(data_dir) / "universes"
    idx_l = index_name.lower()
    if idx_l in ("csi300", "csi500"):
        u, out_p = sync_cn_index_universe(idx_l, universes_dir=univ_dir, pit_start_year=pit_start_year)
    elif idx_l == "hsi":
        u, out_p = sync_hsi_universe(universes_dir=univ_dir)
    else:
        console.print("[red]Unsupported universe. Choose 'csi300', 'csi500', or 'hsi'.[/red]")
        raise typer.Exit(code=1)

    console.print(f"[green]Synced {u.name}:[/green] {len(u.all_symbols)} unique symbols -> {out_p}")
    console.print(f"Description: {u.description}")


@data_app.command("download")
def data_download(
    symbols: list[str] = typer.Option(None, "--symbol", "-s", help="Symbols to download (e.g. 600519.SH, 0700.HK)"),
    universe: str | None = typer.Option(None, "--universe", "-u", help="Universe YAML name or path"),
    start: str = typer.Option("2020-01-01", "--start", help="Start date YYYY-MM-DD"),
    end: str | None = typer.Option(None, "--end", help="End date YYYY-MM-DD (default: today)"),
    source: str | None = typer.Option(None, "--source", help="Preferred provider: akshare, baostock, yfinance"),
    full: bool = typer.Option(False, "--full", help="Force full re-download instead of incremental update"),
    batch_size: int = typer.Option(50, "--batch-size", help="Manifest checkpoint batch size"),
    continue_on_error: bool = typer.Option(
        True, "--continue-on-error/--fail-fast", help="Continue batch if individual symbols fail"
    ),
    data_dir: str = typer.Option("data", "--data-dir", help="Local data directory"),
) -> None:
    """Download or incrementally update daily OHLCV data into local Parquet files in batches."""
    store = LocalDataStore(data_dir)
    target_syms: list[str] = list(symbols or [])
    if universe:
        u = load_universe(universe, Path(data_dir) / "universes")
        target_syms.extend(u.all_symbols)
        if u.benchmark:
            target_syms.append(u.benchmark)

    if not target_syms:
        console.print("[red]Provide at least one --symbol or --universe.[/red]")
        raise typer.Exit(code=1)

    preferred = [source] if source else None
    total_n = len(dict.fromkeys(target_syms))

    def _cb(idx: int, total: int, sym: str, status: str) -> None:
        if total > 20 and (idx == 1 or idx % 25 == 0 or idx == total or status.startswith("failed")):
            console.print(f"  [{idx}/{total}] {sym}: {status}")

    reports = store.download_or_update(
        target_syms,
        start_date=start,
        end_date=end,
        incremental=not full,
        preferred_sources=preferred,
        batch_size=batch_size,
        continue_on_error=continue_on_error,
        progress_callback=_cb,
    )

    passed_n = sum(1 for r in reports.values() if r.passed)
    console.print(
        f"\n[bold green]Download Complete:[/bold green] {len(reports)}/{total_n} symbols processed, "
        f"{passed_n} PASS, {len(reports) - passed_n} FAIL."
    )
    if len(reports) <= 30:
        table = Table(title="Data Download & Quality Summary")
        table.add_column("Symbol")
        table.add_column("Rows", justify="right")
        table.add_column("Range")
        table.add_column("Quality")
        table.add_column("Notes")
        for sym, rep in reports.items():
            status = "[green]PASS[/green]" if rep.passed else "[red]FAIL[/red]"
            notes = "; ".join(f"{i.severity}:{i.check}({i.count})" for i in rep.issues) or "Clean"
            table.add_row(sym, str(rep.rows), f"{rep.start_date}..{rep.end_date}", status, notes)
        console.print(table)


@data_app.command("download-fundamentals")
def data_download_fundamentals(
    symbols: list[str] = typer.Option(None, "--symbol", "-s", help="CN stock symbols (e.g. 600036.SH)"),
    universe: str | None = typer.Option(None, "--universe", "-u", help="Universe YAML name or path"),
    start_year: int = typer.Option(2019, "--start-year", help="First fiscal year to fetch"),
    end_year: int | None = typer.Option(None, "--end-year", help="Last fiscal year (default: current year)"),
    skip_existing: bool = typer.Option(False, "--skip-existing", help="Skip symbols already stored locally"),
    limit: int | None = typer.Option(None, "--limit", help="Optional limit on number of symbols to fetch"),
    data_dir: str = typer.Option("data", "--data-dir", help="Local data directory"),
) -> None:
    """Download verified filing-date (pubDate) quarterly fundamentals (ROE, EPS, SUE) & daily PE/PB from Baostock."""
    target_syms: list[str] = list(symbols or [])
    if universe:
        u = load_universe(universe, Path(data_dir) / "universes")
        target_syms.extend(u.all_symbols)
    if limit is not None:
        target_syms = target_syms[:limit]
    if not target_syms:
        console.print("[red]Provide at least one --symbol or --universe.[/red]")
        raise typer.Exit(code=1)

    fstore = PointInTimeFundamentalsStore(data_dir)

    def _cb(idx: int, total: int, sym: str, status: str) -> None:
        if total <= 25 or idx == 1 or idx % 10 == 0 or idx == total:
            console.print(f"  [{idx}/{total}] {sym}: {status}")

    summary = fstore.download_cn_pit_baostock(
        target_syms,
        start_year=start_year,
        end_year=end_year,
        skip_existing=skip_existing,
        progress_callback=_cb,
    )
    ok_n = sum(1 for v in summary.values() if v.get("status") in ("ok", "cached"))
    console.print(
        f"\n[bold green]PIT Fundamentals Download Complete:[/bold green] {ok_n}/{len(summary)} CN stocks populated "
        f"with verified historical filing dates (pubDate)."
    )


@data_app.command("check")
def data_check(
    data_dir: str = typer.Option("data", "--data-dir", help="Local data directory"),
) -> None:
    """Run data quality validation across all stored Parquet symbols."""
    store = LocalDataStore(data_dir)
    reports = store.check_all()
    if not reports:
        console.print("[yellow]No local data found.[/yellow]")
        return

    table = Table(title=f"Local Data Quality Report ({len(reports)} symbols)")
    table.add_column("Symbol")
    table.add_column("Rows", justify="right")
    table.add_column("Start")
    table.add_column("End")
    table.add_column("Status")
    table.add_column("Findings")

    for sym, rep in reports.items():
        status = "[green]PASS[/green]" if rep.passed else "[red]FAIL[/red]"
        notes = "; ".join(f"{i.severity}:{i.check}({i.count})" for i in rep.issues) or "Clean"
        table.add_row(sym, str(rep.rows), str(rep.start_date), str(rep.end_date), status, notes)
    console.print(table)


@data_app.command("list")
def data_list(
    data_dir: str = typer.Option("data", "--data-dir", help="Local data directory"),
) -> None:
    """List symbols stored in the local Parquet data store."""
    store = LocalDataStore(data_dir)
    ver = store.get_dataset_version()
    console.print(f"Dataset Version: [bold]{ver['version_hash']}[/bold] ({ver['symbol_count']} symbols)")
    table = Table()
    table.add_column("Symbol")
    table.add_column("Rows", justify="right")
    table.add_column("Range")
    table.add_column("Source")
    table.add_column("SHA256")
    for sym, info in ver["symbols"].items():
        table.add_row(
            sym,
            str(info.get("rows", "")),
            f"{info.get('start_date')}..{info.get('end_date')}",
            str(info.get("source", "")),
            str(info.get("sha256", "")),
        )
    console.print(table)


@strat_app.command("list")
def strategies_list() -> None:
    """List built-in registered strategies."""
    for name in list_strategies():
        console.print(f"- {name}")


@app.command("run")
def cmd_run(
    config_path: Path = typer.Argument(..., help="Path to experiment YAML configuration"),
    no_save: bool = typer.Option(False, "--no-save", help="Do not persist run to experiment tracker"),
) -> None:
    """Run an end-to-end backtest from a YAML configuration."""
    cfg = load_config(config_path)
    if no_save:
        cfg.save_experiment = False

    outcome = run_experiment(cfg)
    console.print(f"\n[bold green]Backtest Complete:[/bold green] {cfg.name} ({outcome.result.strategy_name})")
    console.print(format_metrics_summary(outcome.metrics))
    if outcome.run_id:
        console.print(f"\nSaved experiment: [bold]{outcome.run_id}[/bold]")
        console.print(f"Report: {Path(cfg.experiments_dir) / outcome.run_id / 'report.html'}")


@app.command("sweep")
def cmd_sweep(
    config_path: Path = typer.Argument(..., help="Path to YAML config containing `validation.param_grid`"),
    sort_by: str = typer.Option("sharpe", "--sort-by", help="Metric to rank trials by"),
    top: int = typer.Option(10, "--top", help="Number of top trials to display"),
) -> None:
    """Run a parameter grid search defined in a YAML configuration."""
    cfg = load_config(config_path)
    if not cfg.validation.param_grid:
        console.print("[red]Config must define validation.param_grid for parameter sweep.[/red]")
        raise typer.Exit(code=1)

    data, _, _ = build_strategy_data(cfg)
    strat = get_strategy(cfg.strategy.name, **cfg.strategy.params)
    engine = BacktestEngine(cfg.portfolio, cfg.execution, cfg.costs)
    sweep = run_parameter_sweep(strat, data, cfg.validation.param_grid, engine, sort_by=sort_by, store_all_results=False)

    console.print(f"\n[bold]Parameter Sweep ({len(sweep.summary)} valid trials, sorted by {sort_by})[/bold]")
    cols = ["trial_id", *sweep.param_names, "total_return", "cagr", "sharpe", "max_drawdown", "calmar"]
    disp = sweep.summary[[c for c in cols if c in sweep.summary.columns]].head(top)
    console.print(disp.to_string(index=False))
    console.print(f"\nBest parameters: [green]{sweep.best_params}[/green]")


@app.command("validate")
def cmd_validate(
    config_path: Path = typer.Argument(..., help="Path to experiment YAML configuration"),
) -> None:
    """Run full statistical & robustness validation suite (IS/OOS, Walk-Forward, Bootstrap, DSR, PBO, Cost, Regimes)."""
    cfg = load_config(config_path)
    outcome = run_validation_suite(cfg)
    val = outcome.validation or {}

    console.print(f"\n[bold green]Validation Complete:[/bold green] {cfg.name}")
    console.print(format_metrics_summary(outcome.metrics))

    console.print("\n[bold]Key Validation Diagnostics:[/bold]")
    nw = val.get("newey_west", {})
    console.print(f"- Newey-West HAC t-stat: {nw.get('t_stat', 0):.3f} (p={nw.get('p_value', 1):.4f})")
    boot = val.get("bootstrap", {})
    if "sharpe" in boot:
        console.print(
            f"- Block Bootstrap Sharpe 95% CI: [{boot['sharpe']['ci95_low']:.3f}, {boot['sharpe']['ci95_high']:.3f}] "
            f"(P(SR>0)={boot.get('prob_positive_sharpe', 0):.1%})"
        )
    perm = val.get("permutation", {})
    console.print(f"- Monte Carlo Permutation p-value: {perm.get('p_value', 1):.4f}")
    psr = val.get("psr", {})
    console.print(f"- Probabilistic Sharpe Ratio (PSR): {psr.get('psr', 0):.2%}")
    dsr = val.get("deflated_sharpe", {})
    console.print(
        f"- Deflated Sharpe Ratio (DSR, N={int(dsr.get('n_trials', 1))}): {dsr.get('dsr', 0):.2%} "
        f"(null E_max_SR={dsr.get('expected_max_sharpe_null', 0):.3f})"
    )
    if "cscv_pbo" in val and "pbo" in val["cscv_pbo"]:
        console.print(f"- CSCV Probability of Backtest Overfitting (PBO): {val['cscv_pbo']['pbo']:.2%}")
    if "is_oos" in val and "oos_sharpe" in val["is_oos"]:
        io = val["is_oos"]
        console.print(
            f"- IS vs OOS Sharpe: {io['is_sharpe']:.3f} -> {io['oos_sharpe']:.3f} "
            f"(ratio={io['sharpe_degradation']:.2f})"
        )
    if "walk_forward" in val and "oos_metrics" in val["walk_forward"]:
        wf = val["walk_forward"]
        console.print(
            f"- Walk-Forward ({wf['n_folds']} folds): OOS Sharpe={wf['oos_metrics']['sharpe']:.3f}, "
            f"OOS CAGR={wf['oos_metrics']['cagr']:.2%}, WFE(Sharpe)={wf['wfe_sharpe']:.2f}"
        )
    if "cost_sensitivity" in val:
        cs = val["cost_sensitivity"]
        console.print(
            f"- Cost Sensitivity Breakeven Multiplier (Sharpe): {cs.get('breakeven_multiplier_sharpe')}"
        )

    if outcome.run_id:
        console.print(f"\nSaved validation experiment: [bold]{outcome.run_id}[/bold]")
        console.print(f"Report: {Path(cfg.experiments_dir) / outcome.run_id / 'report.html'}")


@exp_app.command("list")
def exp_list(
    strategy: str | None = typer.Option(None, "--strategy", help="Filter by strategy name"),
    limit: int = typer.Option(20, "--limit", help="Max rows"),
    experiments_dir: str = typer.Option("experiments", "--experiments-dir"),
) -> None:
    """List recorded experiments from the local SQLite registry."""
    tracker = ExperimentTracker(experiments_dir)
    df = tracker.list_experiments(strategy=strategy, limit=limit)
    if df.empty:
        console.print("[yellow]No experiments recorded yet.[/yellow]")
        return
    console.print(df.to_string(index=False))


@exp_app.command("compare")
def exp_compare(
    run_ids: list[str] = typer.Argument(..., help="Two or more experiment run IDs to compare"),
    experiments_dir: str = typer.Option("experiments", "--experiments-dir"),
    output_html: Path | None = typer.Option(None, "--output-html", help="Optional Plotly overlay chart HTML path"),
) -> None:
    """Compare recorded experiments side-by-side."""
    tracker = ExperimentTracker(experiments_dir)
    df, curves = tracker.compare_experiments(run_ids)
    cols = ["name", "strategy", "period", "total_return", "cagr", "sharpe", "sortino", "max_drawdown", "calmar", "annual_turnover"]
    console.print(df[[c for c in cols if c in df.columns]].to_string())
    if output_html is not None:
        fig = plot_experiment_comparison(curves)
        output_html.parent.mkdir(parents=True, exist_ok=True)
        fig.write_html(str(output_html))
        console.print(f"Saved comparison chart to {output_html}")


if __name__ == "__main__":
    app()
