# Build a Personal Quant Research Platform

## 1. Objective

Build a lightweight quantitative research and backtesting system for A-share and Hong Kong stock markets.

The system will run locally on my MacBook.

Primary use cases:
- Daily and weekly trading strategies.
- Individual stock and multi-stock portfolio research.
- Flexible strategy development and experimentation.
- Reliable backtesting and statistical validation.
- Minimal infrastructure and data costs.

This is a personal quantitative research platform, not a production trading system.

Prioritize a working MVP over sophisticated architecture.

## 2. Core Technology Direction

Use the following as the preferred technology stack:

- **Language:** Python
- **Environment:** uv
- **Market data:** AKShare, with Baostock / yfinance as supplementary sources
- **Data storage:** Local Parquet files
- **Data processing:** Pandas / Polars
- **Backtesting:** VectorBT Open Source
- **Statistics:** NumPy / SciPy / scikit-learn
- **Visualization:** Plotly
- **Research:** JupyterLab
- **Experiment tracking:** Lightweight local tracking initially

Keep the entire system local.

Avoid cloud infrastructure, paid dependencies, and unnecessary services.

You may adjust individual technology choices if there is a compelling technical reason, but explain the trade-offs before changing major components.

## 3. Strategy Development Experience

Strategy development flexibility is a core requirement.

Support multiple ways to develop strategies:

1. **Python Functions:** For simple signals and factor calculations.
2. **Python Classes:** For complex strategies with state, parameters, entry/exit rules, and portfolio logic.
3. **Jupyter Notebooks:** For interactive research, experimentation, and visualization.
4. **Configuration-driven experiments:** Use YAML or Python configurations to adjust parameters, position sizing, rebalance frequency, and execution assumptions without modifying strategy code.

Provide a unified strategy interface so different strategies can share the same backtesting and validation infrastructure.

Keep strategy logic independent of the underlying backtesting engine as much as practical.

Do not build a custom strategy DSL or visual drag-and-drop editor.

## 4. Functional Requirements

### Data Management
- Support A-share and Hong Kong stock daily market data.
- Support historical index data and configurable stock universes.
- Store data locally in Parquet.
- Support incremental updates and data quality checks.
- Preserve raw data and processed data separately.
- Consider corporate actions, adjustment factors, delisted securities, and historical constituents.
- Support point-in-time fundamentals in future iterations.
- Clearly document data-source limitations.

### Strategy Research
- Support single-stock and multi-stock strategies.
- Support cross-sectional factor ranking.
- Support daily and weekly rebalancing.
- Support configurable portfolio construction and position sizing.
- Allow parameter experimentation and grid search.

### Backtesting
- Simulate realistic trading execution.
- Support next-session execution.
- Include commissions, taxes, and slippage.
- Account for important A-share and Hong Kong trading constraints.
- Generate portfolio equity curves and trade records.
- Support benchmark comparisons.

### Validation
Validation is one of the most important capabilities.

Support:
- In-sample / out-of-sample testing.
- Walk-forward validation.
- Parameter sensitivity and robustness analysis.
- Transaction-cost sensitivity.
- Bootstrap and statistical significance analysis.
- Multiple-testing and backtest-overfitting awareness.
- Market regime analysis.

Avoid look-ahead bias, survivorship bias, and data leakage.

### Analytics
Calculate and visualize:
- CAGR and total return.
- Sharpe and Sortino.
- Maximum drawdown and drawdown duration.
- Calmar ratio.
- Win rate and profit factor.
- Turnover and market exposure.
- Benchmark-relative performance.
- Monthly returns and rolling performance.

### Experiment Management
Every experiment should be reproducible.

Record:
- Strategy and code version.
- Data version.
- Parameters.
- Execution and transaction-cost assumptions.
- Backtest period.
- Validation configuration.
- Performance metrics.

Support comparison between experiments.

## 5. Implementation Priorities

Build incrementally:

**Phase 1 — Working MVP**
- Set up the local environment.
- Download a small sample of A-share and Hong Kong daily data.
- Store and validate the data.
- Implement one simple Python strategy.
- Run an end-to-end backtest.
- Include basic transaction costs.
- Generate performance metrics and visualizations.
- Save reproducible experiment results.

**Phase 2 — Research**
- Add multiple strategy examples.
- Support multi-stock portfolios.
- Add parameter search.
- Add benchmark comparisons.
- Support Notebook-based research.

**Phase 3 — Validation**
- Add out-of-sample testing.
- Add walk-forward validation.
- Add parameter robustness.
- Add statistical significance and overfitting analysis.

**Phase 4 — Data Quality**
- Improve historical universe coverage.
- Add point-in-time fundamentals.
- Improve corporate action and market-specific execution handling.

## 6. Engineering Principles

- Keep the architecture simple and modular.
- Separate strategy logic, portfolio construction, execution, and validation.
- Make it easy to add new strategies.
- Prefer local, reproducible workflows.
- Document assumptions and limitations.
- Add tests for critical financial calculations.
- Do not over-engineer before the first complete backtest works.

## 7. First Delivery

Deliver a runnable local MVP, not just an architecture proposal.

Include:
- Repository and installation instructions.
- Working data acquisition.
- At least one example strategy.
- Complete backtest execution.
- Performance report and equity curve.
- Basic tests.
- Documentation explaining how to reproduce the results.

Report completed functionality, tested commands, known limitations, and recommended next steps.
