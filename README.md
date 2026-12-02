# QuantLab — Personal Quant Research Platform (A-Share & Hong Kong)

A lightweight, 100% local quantitative research, backtesting, and statistical validation platform for **A-share (CN)** and **Hong Kong (HK)** equity markets, built with Python, `uv`, Parquet, Pandas/Polars, VectorBT, SciPy, Plotly, and JupyterLab.

---

## Features

- **Data Management**:
  - Multi-source daily OHLCV & index downloader with automatic fallback: **AKShare** (primary) → **Baostock** (CN backup) → **yfinance** (HK/CN backup).
  - Separate local Parquet layers (`data/raw/` and `data/processed/`) with backward adjustment factors (`adj_factor`), incremental updates (with automatic corporate-action shift detection), automated data quality checks, and deterministic SHA256 dataset versioning.
  - Point-in-time (PIT) stock universes (`data/universes/*.yaml`) with membership dates & delisting awareness, plus a leak-free PIT fundamentals store (`announce_date <= trade_date`).
- **Flexible Strategy Development**:
  - **Python Functions** (`@ql.strategy` decorator) for quick signals & factors.
  - **Python Classes** (`ql.BaseStrategy`) for stateful strategies with stops/filters.
  - **Jupyter Notebooks** (`notebooks/`) for interactive exploration and Plotly charts.
  - **YAML Configuration-Driven Experiments** (`configs/*.yaml`) to vary parameters, sizing, rebalancing, and costs without touching code.
- **Realistic Backtesting (CN & HK)**:
  - Strict **next-session execution** (`t` EOD signal → `t+1` open fill) preventing look-ahead bias.
  - Market-specific cost models: CN A-share (0.025% comm, min 5 CNY, 0.05% sell-only stamp duty, 0.001% transfer fee) and HK (0.03% comm, min 3 HKD, 0.10% stamp duty both sides, 0.0085% levies) + configurable slippage.
  - Market constraints: 100-share / HK board-lot rounding, A-share price limits (`+/-10%`, `+/-20%`, `+/-30%`, `+/-5%`), T+1 settlement rule, suspension handling, and delisting liquidation.
  - Native **VectorBT** integration (`result.to_vectorbt_portfolio()` and `use_vectorbt_fast: true`).
- **Validation & Overfitting Prevention**:
  - Chronological **IS/OOS split** with embargo & causal indicator warmup.
  - Rolling & expanding **Walk-Forward validation** with Walk-Forward Efficiency (WFE).
  - **Parameter sensitivity & plateau stability** + **Transaction-cost breakeven sensitivity**.
  - **Circular block bootstrap** 95% confidence intervals, **Monte Carlo permutation test**, **Newey-West HAC t-stat**, **Probabilistic Sharpe Ratio (PSR)**, **Deflated Sharpe Ratio (DSR)**, **CSCV Probability of Backtest Overfitting (PBO)**, and **Benjamini-Hochberg / Holm / Bonferroni** multiple-testing corrections.
  - **Market regime decomposition** (Bull / Bear / Sideways & Low / High Volatility).
- **Analytics, Interactive Reports & Experiment Tracking**:
  - Full performance suite (CAGR, Sharpe, Sortino, MaxDD & duration, Calmar, win rate, profit factor, turnover, exposure, Alpha/Beta/IR/Tracking Error, monthly returns, rolling metrics).
  - Standalone interactive **Plotly HTML reports** (`report.html`) per run.
  - Local SQLite experiment registry (`experiments/registry.db`) recording git commit, strategy code hash, dataset version, config, metrics, and validation outputs with side-by-side comparison.

---

## Installation

Requires macOS / Linux with [`uv`](https://docs.astral.sh/uv/) installed.

```bash
# 1. Sync environment (automatically provisions native Python 3.11 via uv)
uv sync --extra dev

# 2. Verify CLI installation
uv run quantlab strategies list
```

---

## Quick Start (Reproducible End-to-End Workflow)

### 1. Download Sample or Full Index Data & PIT Fundamentals

```bash
# Sync full CSI 300 / CSI 500 / Hang Seng constituent lists
uv run quantlab data sync-universe csi300
uv run quantlab data sync-universe csi500
uv run quantlab data sync-universe hsi

# Download full CSI 300 daily OHLCV in incremental batches (or starter cn_core / hk_core)
uv run quantlab data download --universe csi300 --start 2020-01-01 --source baostock --batch-size 50
uv run quantlab data download --universe hk_core --start 2020-01-01

# Download verified filing-date (pubDate) PIT fundamentals (ROE, EPS, SUE) & daily PE/PB
uv run quantlab data download-fundamentals --universe cn_core --start-year 2019

# Inspect dataset version & run automated data quality checks
uv run quantlab data list
uv run quantlab data check
```

### 2. Run Backtests from YAML Configs

```bash
# Single-stock A-share Dual MA (Function strategy, explicit CN fees)
uv run quantlab run configs/cn_single_dual_ma.yaml

# Single-stock HK Tencent Volatility-Filtered Breakout Trend (Class strategy, explicit HK fees)
uv run quantlab run configs/hk_single_trend.yaml

# Multi-stock A-share PIT Value + Quality + Earnings Surprise + Momentum portfolio
uv run quantlab run configs/cn_value_quality_pit.yaml

# Full CSI 300 monthly cross-sectional multi-factor portfolio
uv run quantlab run configs/csi300_multifactor.yaml
```

Each run prints the metrics summary and writes a reproducible artifact bundle under `experiments/<run_id>/`, including an interactive Plotly `report.html`.

### 3. Parameter Grid Search & Full Validation Suite

```bash
# Parameter grid sweep
uv run quantlab sweep configs/cn_validation_suite.yaml

# Full validation suite (IS/OOS, Walk-Forward, Bootstrap, DSR, CSCV PBO, Cost Sensitivity, Regimes)
uv run quantlab validate configs/cn_validation_suite.yaml
```

### 4. Compare Recorded Experiments

```bash
uv run quantlab experiments list
uv run quantlab experiments compare <run_id_1> <run_id_2> --output-html experiments/compare.html
```

### 5. Interactive Research in JupyterLab

```bash
uv run jupyter lab
```

Open `notebooks/01_quick_start_single_stock.ipynb` or `notebooks/02_multi_stock_factor_and_validation.ipynb`.

---

## Running Tests

```bash
uv run pytest
```

---

## Documentation

- [Architecture & Design Trade-offs](docs/architecture.md)
- [Data Sources, Assumptions, and Known Limitations](docs/data_limitations.md)
