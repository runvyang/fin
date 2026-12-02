# Data Sources, Assumptions, and Known Limitations

This document explicitly records the limitations of free local market data sources and backtesting approximations used in QuantLab so research conclusions remain grounded and honest.

## 1. Free Market Data Source Limitations

QuantLab supports **AKShare** (primary), **Baostock** (A-share backup), and **yfinance** (HK and A-share backup).

| Aspect | AKShare | Baostock | yfinance |
| --- | --- | --- | --- |
| **A-share coverage** | Broad (Eastmoney/Sina); subject to occasional rate limits or IP throttling | Reliable historical A-share OHLCV & indices back to 1990s | Good for large-cap `.SS`/`.SZ` stocks; occasional missing small caps |
| **Hong Kong coverage** | Supported via Eastmoney (`stock_hk_hist`) | Not supported | Very reliable for `.HK` stocks and `^HSI` |
| **Adjustment factors** | Computed as `hfq_close / raw_close` | Computed as `hfq_close / raw_close` | Computed as `Adj Close / Close` |
| **Delisted securities** | Incomplete / frequently removed from public endpoints | Partial historical coverage | Frequently purged after delisting |
| **Historical index constituents** | Point-in-time constituent history is limited | Available for CSI 300/500 snapshots | Not available |
| **Point-in-time filing dates** | Often provides fiscal `report_date`, not exact filing timestamp | Quarterly snapshots with publication date on selected tables | Trailing/summary only |

### Practical Implications for Research

1. **Survivorship Bias**:
   - Using today's list of blue-chip stocks (e.g., `cn_core.yaml`, `hk_core.yaml`) over historical dates introduces survivorship bias.
   - QuantLab supports date-aware universe membership intervals (`effective_from`, `effective_to`, `is_delisted`, `delist_date`) in `quantlab.data.universe.Universe`, and forces liquidation on `delist_date`. However, acquiring complete historical delisted OHLCV archives from free feeds remains a manual curation step.
2. **Corporate Actions & Adjustment Factors**:
   - Raw OHLCV is stored untouched in `data/raw/`, and processed Parquet files in `data/processed/` retain both raw prices and `adj_factor` (`adj_open`, `adj_high`, `adj_low`, `adj_close`).
   - Incremental updates overlap by 1 bar and automatically trigger a full symbol re-fetch if an adjustment factor discontinuity (new dividend/split) is detected.
   - Minor numerical differences (<0.1%) can exist across providers due to dividend reinvestment date conventions. Never mix different providers inside the same symbol history without a full re-download (`quantlab data download --full`).
3. **Point-in-Time (PIT) Fundamentals**:
   - `PointInTimeFundamentalsStore` strictly aligns fundamental fields using `announce_date <= trade_date` via backward `merge_asof`.
   - When free endpoints lack an exact `announce_date`, `fetch_cn_indicators_akshare` adds a conservative publication lag (default 45 calendar days) and flags `is_estimated_announce_date=True`. For production-grade fundamental factor research, replace estimated dates with verified filing dates.

## 2. Execution & Market-Microstructure Approximations

1. **Next-Session Execution**:
   - Signals computed at day $t$ close are strictly shifted to execute on day $t+1$ (default: `next_open`). This eliminates same-bar close look-ahead bias, though it does not model opening call-auction queue priority or partial fills.
2. **A-Share Price Limits (`+/-10%`, `+/-20%`, `+/-30%`, `+/-5%`)**:
   - Daily OHLC bars cannot distinguish intraday limit touches from brief liquidity windows. QuantLab conservatively blocks buys on locked limit-up opens ("一字涨停": `open >= limit_up` and `open == low`) and blocks sells on locked limit-down opens ("一字跌停": `open <= limit_down` and `open == high`).
   - Historical ST status transitions (`+/-5%` limit) are not auto-detected from free daily OHLC feeds unless supplied via symbol metadata.
3. **Board Lots & Odd Lots**:
   - Buy orders are floored to real unadjusted share multiples (`100` for A-shares, ticker-specific board lot map for HK). Full exit sells are allowed to liquidate odd lots cleanly.
   - HK board lot sizes can change over time after share consolidations/splits; `DEFAULT_HK_LOT_SIZES` covers major blue chips and can be overridden via `execution.lot_size_overrides`.
4. **Cross-Market Currency & Holidays**:
   - Single-market portfolios (`cn_core` in CNY, `hk_core` in HKD) require no FX conversion.
   - Mixed CN+HK portfolios currently aggregate nominal returns without dynamic CNY/HKD FX hedging, and treat exchange-specific holidays as non-tradable (`is_suspended=True`) for the closed market while carrying positions forward at last mark price.
5. **Liquidity & Market Impact**:
   - Slippage is modeled as configurable basis points (`slippage_bps`) scaled by `cost_multiplier`. Volume-participation caps and square-root market-impact models are not yet enabled; keep position sizes small relative to daily turnover when researching mid/small caps.
