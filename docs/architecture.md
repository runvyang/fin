# QuantLab Architecture

QuantLab is structured around clean separation between **Data**, **Strategy Logic**, **Portfolio Construction**, **Execution/Backtesting**, **Analytics**, **Validation**, and **Experiment Tracking**.

```
src/quantlab/
├── config.py                  # Pydantic ExperimentConfig + YAML loader/saver
├── runner.py                  # End-to-end run_experiment() and run_validation_suite()
├── cli.py                     # Typer CLI (`quantlab`)
├── data/
│   ├── symbols.py             # Canonical tickers (600519.SH, 0700.HK, HSI.HK) & market rules
│   ├── providers.py           # AKShare (primary), Baostock, yfinance fallback chain
│   ├── storage.py             # Local Parquet store (raw/ vs processed/), incremental updates, SHA256 versions
│   ├── quality.py             # Automated OHLCV quality validator
│   ├── universe.py            # Point-in-time universe membership & delisting dates
│   └── fundamentals.py        # Point-in-time (PIT) fundamentals store & leak-free merge_asof
├── strategies/
│   ├── base.py                # Unified StrategyData, StrategyOutput, BaseStrategy, FunctionStrategy, @strategy
│   ├── signals.py             # Strictly causal Pandas & Polars signal/factor helpers
│   └── examples/              # dual_ma, rsi_mean_reversion, trend_filter, multifactor_cs
├── portfolio/
│   └── construction.py        # Rebalancing (daily/weekly/monthly), top-N, equal/inv-vol/signal/rank sizing, vol targeting
├── backtest/
│   ├── costs.py               # CN & HK commissions, min fee, asymmetric stamp duty, levies, slippage
│   ├── constraints.py         # Lot rounding, price limits, T+1, suspensions
│   ├── engine.py              # Next-session BacktestEngine (realistic mode + VectorBT fast mode & VBT export)
│   └── sweep.py               # Parameter grid search producing full trial returns matrix
├── analytics/
│   ├── metrics.py             # CAGR, Sharpe, Sortino, MaxDD/duration, Calmar, turnover, Alpha/Beta/IR, monthly/rolling
│   └── plots.py               # Plotly charts + standalone HTML dashboard generator
├── validation/
│   ├── splits.py              # Leak-free IS/OOS split and rolling/expanding Walk-Forward (WFE)
│   ├── sensitivity.py         # Parameter plateau stability & transaction-cost breakeven
│   ├── statistics.py          # Block bootstrap CIs, permutation test, Newey-West, PSR, DSR, CSCV PBO, BH/Holm
│   └── regimes.py             # Causal Bull/Bear/Sideways and Low/High volatility regime breakdown
└── experiments/
    └── tracker.py             # Local SQLite registry + per-run Parquet/JSON/YAML/HTML artifacts & comparison
```

## Key Design Decisions & Trade-offs

1. **Dual Backtest Execution Modes (Realistic + VectorBT)**:
   - VectorBT open source (`vectorbt.Portfolio.from_orders`) excels at vectorized speed and portfolio analytics, but does not natively enforce A-share asymmetric stamp duty (sell-only), minimum CNY/HKD commission floors, real-share board-lot rounding under adjusted prices, or locked limit-up/limit-down fills.
   - QuantLab therefore uses a dedicated, fast NumPy-backed **realistic execution engine** as default, while (a) allowing `result.to_vectorbt_portfolio()` to wrap exact executed orders into a native `vectorbt.Portfolio`, and (b) offering `execution.use_vectorbt_fast: true` for Numba-accelerated VectorBT sweeps.
2. **Adjusted-Space Accounting with Real-Share Lot Sizing**:
   - Portfolio mark-to-market accounting runs in split/dividend-adjusted price space (`adj_open`, `adj_close`) so total-return compounding across dividends and splits is exact.
   - Board lot rounding converts order notional to unadjusted shares (`notional / raw_price`), floors to `lot_size` (100 shares for CN, ticker-specific board lot for HK), and converts back — preserving realistic capital granularity (e.g. high-priced stocks like Moutai).
3. **Plotly 5.x Pin for VectorBT Compatibility**:
   - `vectorbt==1.0.0` registers a Plotly layout template referencing `scattermapbox`, which was removed in Plotly 7.x. Pinning `plotly>=5.20.0,<6.0.0` guarantees both VectorBT and all Plotly interactive HTML/Jupyter charts work cleanly together.
