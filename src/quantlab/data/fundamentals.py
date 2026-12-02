"""Point-in-time (PIT) fundamentals storage, verified filing-date ingestion, and leak-free alignment."""

from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from quantlab.data.symbols import get_symbol_info, normalize_symbol

logger = logging.getLogger(__name__)

REQUIRED_PIT_COLS = ["symbol", "report_date", "announce_date"]


def _to_float(val: Any) -> float:
    if val is None or val == "":
        return float("nan")
    try:
        return float(val)
    except (TypeError, ValueError):
        return float("nan")


def compute_pit_earnings_surprise(df: pd.DataFrame) -> pd.DataFrame:
    """Derive strictly causal quarterly earnings surprise & quality-momentum columns.

    Given chronologically sorted quarterly filings (ordered by `report_date` and known only on
    `announce_date`):
    - `eps_surprise`: sequential change in TTM EPS (`eps_ttm(q) - eps_ttm(q-1)`), which equals
      `(EPS_q - EPS_{q-4})`, i.e., YoY quarterly EPS surprise!
    - `sue`: Standardized Unexpected Earnings = `eps_surprise / trailing_4q_std(eps_surprise)`.
    - `roe_change`: quarter-over-quarter change in ROE.
    """
    out = df.sort_values(["report_date", "announce_date"]).reset_index(drop=True).copy()
    if "eps_ttm" in out.columns:
        eps_diff = out["eps_ttm"].diff()
        eps_std = eps_diff.rolling(4, min_periods=2).std(ddof=1).replace(0.0, np.nan)
        out["eps_surprise"] = eps_diff
        out["sue"] = (eps_diff / eps_std).clip(lower=-5.0, upper=5.0)
    if "roe" in out.columns:
        out["roe_change"] = out["roe"].diff()
    return out


class PointInTimeFundamentalsStore:
    """Stores fundamental snapshots with verified `announce_date` + daily valuation ratios.

    - Quarterly financial reports (`data/fundamentals/{symbol}.parquet`) store `report_date`
      (fiscal period end) and `announce_date` (verified public filing date `pubDate`).
      Alignment to daily trading dates uses strictly backward `merge_asof` on
      `announce_date <= trade_date` — NEVER `report_date`.
    - Daily valuation ratios (`data/fundamentals/{symbol}_valuation.parquet`) store daily
      `pe_ttm`, `pb_mrq`, `ps_ttm` and derived value yields `ep_ttm = 1/pe_ttm`, `bp_mrq = 1/pb_mrq`.
    """

    def __init__(self, base_dir: str | Path = "data") -> None:
        self.fund_dir = Path(base_dir) / "fundamentals"
        self.fund_dir.mkdir(parents=True, exist_ok=True)

    def path_for(self, symbol: str) -> Path:
        return self.fund_dir / f"{normalize_symbol(symbol)}.parquet"

    def valuation_path_for(self, symbol: str) -> Path:
        return self.fund_dir / f"{normalize_symbol(symbol)}_valuation.parquet"

    def list_symbols(self) -> list[str]:
        return sorted(
            p.stem for p in self.fund_dir.glob("*.parquet") if not p.stem.endswith("_valuation")
        )

    def save(self, symbol: str, df: pd.DataFrame) -> Path:
        """Persist PIT quarterly fundamentals for one symbol, enforcing `announce_date >= report_date`."""
        sym = normalize_symbol(symbol)
        missing = [c for c in REQUIRED_PIT_COLS if c not in df.columns]
        if missing:
            raise ValueError(f"Missing required PIT columns: {missing}")

        out = df.copy()
        out["symbol"] = sym
        out["report_date"] = pd.to_datetime(out["report_date"]).dt.normalize()
        out["announce_date"] = pd.to_datetime(out["announce_date"]).dt.normalize()

        if (out["announce_date"] < out["report_date"]).any():
            raise ValueError("Invalid PIT data: announce_date earlier than report_date")

        out = compute_pit_earnings_surprise(out)
        out = (
            out.sort_values(["announce_date", "report_date"])
            .drop_duplicates(subset=["announce_date", "report_date"], keep="last")
            .reset_index(drop=True)
        )
        p = self.path_for(sym)
        out.to_parquet(p, index=False, engine="pyarrow")
        return p

    def save_valuation(self, symbol: str, df: pd.DataFrame) -> Path:
        """Persist daily valuation ratios (`date`, `pe_ttm`, `pb_mrq`, `ps_ttm`, `ep_ttm`, `bp_mrq`)."""
        sym = normalize_symbol(symbol)
        out = df.copy()
        out["symbol"] = sym
        out["date"] = pd.to_datetime(out["date"]).dt.normalize()
        for col in ("pe_ttm", "pb_mrq", "ps_ttm"):
            if col in out.columns:
                out[col] = pd.to_numeric(out[col], errors="coerce")
        if "pe_ttm" in out.columns:
            pe = out["pe_ttm"]
            out["ep_ttm"] = np.where((pe.notna()) & (pe != 0.0), 1.0 / pe, np.nan)
        if "pb_mrq" in out.columns:
            pb = out["pb_mrq"]
            out["bp_mrq"] = np.where((pb.notna()) & (pb > 0.0), 1.0 / pb, np.nan)

        out = out.sort_values("date").drop_duplicates(subset=["date"], keep="last").reset_index(drop=True)
        p = self.valuation_path_for(sym)
        out.to_parquet(p, index=False, engine="pyarrow")
        return p

    def load(self, symbol: str) -> pd.DataFrame:
        p = self.path_for(symbol)
        if not p.exists():
            raise FileNotFoundError(f"No PIT fundamentals stored for {symbol} at {p}")
        df = pd.read_parquet(p)
        df["report_date"] = pd.to_datetime(df["report_date"]).dt.normalize()
        df["announce_date"] = pd.to_datetime(df["announce_date"]).dt.normalize()
        return df.sort_values(["announce_date", "report_date"]).reset_index(drop=True)

    def load_valuation(self, symbol: str) -> pd.DataFrame:
        p = self.valuation_path_for(symbol)
        if not p.exists():
            raise FileNotFoundError(f"No daily valuation stored for {symbol} at {p}")
        df = pd.read_parquet(p)
        df["date"] = pd.to_datetime(df["date"]).dt.normalize()
        return df.sort_values("date").reset_index(drop=True)

    def align_to_dates(
        self,
        symbol: str,
        trading_dates: pd.DatetimeIndex,
        fields: Sequence[str] | None = None,
        *,
        lag_days: int = 0,
        include_valuation: bool = True,
    ) -> pd.DataFrame:
        """Align PIT quarterly fundamentals + daily valuations to trading dates without look-ahead bias."""
        idx_dates = pd.DatetimeIndex(trading_dates).sort_values()
        left = pd.DataFrame({"date": idx_dates})
        parts: list[pd.DataFrame] = []

        if self.path_for(symbol).exists():
            pit = self.load(symbol).copy()
            pit["effective_date"] = pit["announce_date"] + pd.Timedelta(days=lag_days)
            pit = pit.sort_values("effective_date")
            q_cols = [
                c
                for c in pit.columns
                if c not in ("symbol", "report_date", "announce_date", "effective_date", "is_estimated_announce_date")
            ]
            if fields is not None:
                q_cols = [c for c in q_cols if c in fields]
            if q_cols:
                merged = pd.merge_asof(
                    left,
                    pit[["effective_date", *q_cols]],
                    left_on="date",
                    right_on="effective_date",
                    direction="backward",
                    allow_exact_matches=True,
                ).set_index("date")[q_cols]
                parts.append(merged)

        if include_valuation and self.valuation_path_for(symbol).exists():
            val = self.load_valuation(symbol).set_index("date")
            v_cols = [c for c in val.columns if c != "symbol"]
            if fields is not None:
                v_cols = [c for c in v_cols if c in fields]
            if v_cols:
                parts.append(val[v_cols].reindex(idx_dates).ffill())

        if not parts:
            return pd.DataFrame(index=idx_dates)

        combined = pd.concat(parts, axis=1)
        if fields is not None:
            existing = [c for c in fields if c in combined.columns]
            combined = combined[existing]
        return combined

    def align_panel(
        self,
        symbols: Sequence[str],
        trading_dates: pd.DatetimeIndex,
        fields: Sequence[str] | None = None,
        *,
        lag_days: int = 0,
    ) -> dict[str, pd.DataFrame]:
        """Build `{field_name: DataFrame(index=trading_dates, columns=symbols)}` across a universe."""
        norm_syms = [normalize_symbol(s) for s in symbols]
        per_sym: dict[str, pd.DataFrame] = {}
        discovered_fields: set[str] = set()

        for sym in norm_syms:
            if not self.path_for(sym).exists() and not self.valuation_path_for(sym).exists():
                continue
            aligned = self.align_to_dates(sym, trading_dates, fields=fields, lag_days=lag_days)
            if not aligned.empty:
                per_sym[sym] = aligned
                discovered_fields.update(aligned.columns)

        target_fields = list(fields) if fields is not None else sorted(discovered_fields)
        panel: dict[str, pd.DataFrame] = {}
        for f in target_fields:
            cols = {
                sym: (per_sym[sym][f] if sym in per_sym and f in per_sym[sym].columns else pd.Series(np.nan, index=trading_dates))
                for sym in norm_syms
            }
            df = pd.DataFrame(cols, index=trading_dates)
            if not df.isna().all().all():
                panel[f] = df
        return panel

    def download_cn_pit_baostock(
        self,
        symbols: Sequence[str],
        *,
        start_year: int = 2019,
        end_year: int | None = None,
        valuation_start_date: str | None = None,
        valuation_end_date: str | None = None,
        include_valuation: bool = True,
        skip_existing: bool = False,
        progress_callback: Any | None = None,
    ) -> dict[str, dict[str, Any]]:
        """Download verified filing-date (`pubDate`) quarterly fundamentals & daily PE/PB from Baostock.

        Uses a single persistent Baostock session across all symbols. Every quarterly record uses
        Baostock's actual historical filing date (`pubDate`) as `announce_date`
        (`is_estimated_announce_date=False`).
        """
        import baostock as bs

        end_yr = end_year or datetime.now().year
        val_start = valuation_start_date or f"{start_year}-01-01"
        val_end = valuation_end_date or datetime.now().strftime("%Y-%m-%d")

        unique_syms = [normalize_symbol(s) for s in dict.fromkeys(symbols)]
        total = len(unique_syms)
        summary: dict[str, dict[str, Any]] = {}

        lg = bs.login()
        if lg.error_code != "0":
            raise RuntimeError(f"Baostock login failed: {lg.error_msg}")

        try:
            for idx, sym in enumerate(unique_syms, start=1):
                info = get_symbol_info(sym)
                if info.market != "CN" or info.asset_type != "stock":
                    continue
                if skip_existing and self.path_for(sym).exists() and (not include_valuation or self.valuation_path_for(sym).exists()):
                    summary[sym] = {"status": "cached"}
                    if progress_callback:
                        progress_callback(idx, total, sym, "cached")
                    continue

                bs_code = info.baostock_code
                q_records: dict[tuple[str, str], dict[str, Any]] = {}

                for yr in range(start_year, end_yr + 1):
                    for q in (1, 2, 3, 4):
                        # Profit data: pubDate, statDate, roeAvg, npMargin, gpMargin, netProfit, epsTTM
                        rsp = bs.query_profit_data(code=bs_code, year=yr, quarter=q)
                        while rsp.error_code == "0" and rsp.next():
                            r = dict(zip(rsp.fields, rsp.get_row_data()))
                            pub = r.get("pubDate", "").strip()
                            stat = r.get("statDate", "").strip()
                            if not pub or not stat:
                                continue
                            key = (stat, pub)
                            rec = q_records.setdefault(
                                key,
                                {
                                    "symbol": sym,
                                    "report_date": stat,
                                    "announce_date": pub,
                                    "is_estimated_announce_date": False,
                                },
                            )
                            rec["roe"] = _to_float(r.get("roeAvg"))
                            rec["net_margin"] = _to_float(r.get("npMargin"))
                            rec["gross_margin"] = _to_float(r.get("gpMargin"))
                            rec["net_profit"] = _to_float(r.get("netProfit"))
                            rec["eps_ttm"] = _to_float(r.get("epsTTM"))

                        # Growth data: pubDate, statDate, YOYEquity, YOYAsset, YOYNI, YOYEPSBasic
                        rsg = bs.query_growth_data(code=bs_code, year=yr, quarter=q)
                        while rsg.error_code == "0" and rsg.next():
                            r = dict(zip(rsg.fields, rsg.get_row_data()))
                            pub = r.get("pubDate", "").strip()
                            stat = r.get("statDate", "").strip()
                            if not pub or not stat:
                                continue
                            key = (stat, pub)
                            rec = q_records.setdefault(
                                key,
                                {
                                    "symbol": sym,
                                    "report_date": stat,
                                    "announce_date": pub,
                                    "is_estimated_announce_date": False,
                                },
                            )
                            rec["yoy_equity"] = _to_float(r.get("YOYEquity"))
                            rec["yoy_ni"] = _to_float(r.get("YOYNI"))
                            rec["yoy_eps"] = _to_float(r.get("YOYEPSBasic"))

                q_rows = 0
                if q_records:
                    q_df = pd.DataFrame(list(q_records.values()))
                    # Guard against rare data-provider anomalies where pubDate < statDate
                    q_df["report_date"] = pd.to_datetime(q_df["report_date"])
                    q_df["announce_date"] = pd.to_datetime(q_df["announce_date"])
                    q_df = q_df[q_df["announce_date"] >= q_df["report_date"]]
                    if not q_df.empty:
                        self.save(sym, q_df)
                        q_rows = len(q_df)

                v_rows = 0
                if include_valuation:
                    rsv = bs.query_history_k_data_plus(
                        bs_code,
                        "date,peTTM,pbMRQ,psTTM",
                        start_date=val_start,
                        end_date=val_end,
                        frequency="d",
                        adjustflag="3",
                    )
                    val_rows = []
                    while rsv.error_code == "0" and rsv.next():
                        val_rows.append(rsv.get_row_data())
                    if val_rows:
                        v_df = pd.DataFrame(val_rows, columns=["date", "pe_ttm", "pb_mrq", "ps_ttm"])
                        self.save_valuation(sym, v_df)
                        v_rows = len(v_df)

                summary[sym] = {"status": "ok", "quarterly_filings": q_rows, "valuation_days": v_rows}
                if progress_callback:
                    progress_callback(idx, total, sym, f"{q_rows} filings, {v_rows} val days")
        finally:
            bs.logout()

        return summary

    def fetch_cn_indicators_akshare(
        self,
        symbol: str,
        *,
        default_announce_lag_days: int = 45,
    ) -> pd.DataFrame:
        """Fallback fetch of A-share financial indicators via AKShare (estimated announce_date)."""
        import akshare as ak

        sym = normalize_symbol(symbol)
        code = sym.split(".")[0]
        raw = ak.stock_financial_analysis_indicator(symbol=code)
        if raw is None or raw.empty:
            raise RuntimeError(f"Empty financial indicators returned by AKShare for {sym}")

        df = raw.copy()
        date_col = "日期" if "日期" in df.columns else df.columns[0]
        df["report_date"] = pd.to_datetime(df[date_col]).dt.normalize()
        df["announce_date"] = df["report_date"] + pd.Timedelta(days=default_announce_lag_days)
        df["is_estimated_announce_date"] = True
        df["symbol"] = sym

        rename_map = {
            "净资产收益率(%)": "roe",
            "摊薄每股收益(元)": "eps",
            "主营业务收入增长率(%)": "revenue_growth",
            "净利润增长率(%)": "net_profit_growth",
            "资产负债率(%)": "debt_to_assets",
        }
        df = df.rename(columns=rename_map)
        keep = ["symbol", "report_date", "announce_date", "is_estimated_announce_date"] + [
            c for c in rename_map.values() if c in df.columns
        ]
        out = df[keep].copy()
        for col in rename_map.values():
            if col in out.columns:
                out[col] = pd.to_numeric(out[col], errors="coerce")
        return out
