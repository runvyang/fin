"""Local Parquet data store with raw/processed separation, incremental updates, and dataset versioning."""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import polars as pl

from quantlab.data.providers import MarketDataFetcher
from quantlab.data.quality import QualityReport, check_ohlcv_quality
from quantlab.data.symbols import get_symbol_info, normalize_symbol

logger = logging.getLogger(__name__)

PROCESSED_COLUMNS = [
    "date",
    "symbol",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "amount",
    "adj_factor",
    "adj_open",
    "adj_high",
    "adj_low",
    "adj_close",
    "is_suspended",
    "source",
]


def process_raw_ohlcv(raw_df: pd.DataFrame, symbol: str) -> pd.DataFrame:
    """Transform raw OHLCV data into standardized processed data without look-ahead bias.

    - Sorts chronologically and deduplicates dates.
    - Clips obvious OHLC envelope inconsistencies while preserving close.
    - Computes backward-adjusted prices (`adj_open`, `adj_high`, `adj_low`, `adj_close`)
      using `adj_factor`.
    - Flags suspended days (`volume <= 0` or missing volume).
    """
    if raw_df is None or raw_df.empty:
        return pd.DataFrame(columns=PROCESSED_COLUMNS)

    df = raw_df.copy()
    df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None).dt.normalize()
    df["symbol"] = symbol
    df = df.sort_values("date").drop_duplicates(subset=["date"], keep="last").reset_index(drop=True)

    for col in ("open", "high", "low", "close", "volume", "amount", "adj_factor"):
        if col not in df.columns:
            df[col] = 1.0 if col == "adj_factor" else np.nan
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Drop invalid close rows
    df = df[df["close"].notna() & (df["close"] > 0)].copy()
    if df.empty:
        return pd.DataFrame(columns=PROCESSED_COLUMNS)

    # Replace missing or non-positive open/high/low (e.g. suspended HK bars with 0.0) with close
    for col in ("open", "high", "low"):
        df[col] = df[col].where(df[col] > 0, df["close"]).fillna(df["close"])
    df["high"] = df[["high", "open", "close"]].max(axis=1)
    df["low"] = df[["low", "open", "close"]].min(axis=1)

    # Forward-fill then backfill adj_factor if isolated NaNs exist, defaulting to 1.0
    adj = df["adj_factor"].replace([np.inf, -np.inf], np.nan)
    adj = adj.where(adj > 0, np.nan).ffill().bfill().fillna(1.0).to_numpy(dtype=float)

    # Sanitize corrupted provider adj_factor jumps (e.g. ticker-rename rebase where adj_factor jumps
    # sharply without a compensating raw price split/dividend move).
    raw_c = df["close"].to_numpy(dtype=float)
    for i in range(1, len(adj)):
        if raw_c[i - 1] <= 0 or adj[i - 1] <= 0:
            continue
        af_ratio = adj[i] / adj[i - 1]
        raw_ret = (raw_c[i] / raw_c[i - 1]) - 1.0
        adj_ret = (raw_c[i] * adj[i]) / (raw_c[i - 1] * adj[i - 1]) - 1.0
        if abs(af_ratio - 1.0) > 0.30 and abs(adj_ret) > 0.35 and abs(raw_ret) < 0.25:
            logger.warning(
                "Sanitizing discontinuous adj_factor jump for %s on %s (ratio=%.4f, raw_ret=%.2f%%, adj_ret=%.2f%%)",
                symbol,
                df["date"].iloc[i].strftime("%Y-%m-%d"),
                af_ratio,
                raw_ret * 100.0,
                adj_ret * 100.0,
            )
            adj[:i] *= af_ratio

    df["adj_factor"] = adj

    # Compute adjusted OHLC
    df["adj_open"] = df["open"] * df["adj_factor"]
    df["adj_high"] = df["high"] * df["adj_factor"]
    df["adj_low"] = df["low"] * df["adj_factor"]
    df["adj_close"] = df["close"] * df["adj_factor"]

    df["volume"] = df["volume"].fillna(0.0).clip(lower=0.0)
    df["is_suspended"] = df["volume"] <= 0.0
    if "source" not in df.columns:
        df["source"] = "unknown"

    return df[PROCESSED_COLUMNS].reset_index(drop=True)


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


class LocalDataStore:
    """Manages local Parquet storage for raw and processed market data."""

    def __init__(self, base_dir: str | Path = "data") -> None:
        self.base_dir = Path(base_dir)
        self.raw_dir = self.base_dir / "raw"
        self.processed_dir = self.base_dir / "processed"
        self.meta_dir = self.base_dir / "metadata"
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.processed_dir.mkdir(parents=True, exist_ok=True)
        self.meta_dir.mkdir(parents=True, exist_ok=True)
        self.manifest_path = self.meta_dir / "manifest.json"

    def raw_path(self, symbol: str) -> Path:
        sym = normalize_symbol(symbol)
        return self.raw_dir / f"{sym}.parquet"

    def processed_path(self, symbol: str) -> Path:
        sym = normalize_symbol(symbol)
        return self.processed_dir / f"{sym}.parquet"

    def save_raw_and_process(
        self, symbol: str, raw_df: pd.DataFrame, *, update_manifest: bool = True
    ) -> pd.DataFrame:
        """Persist raw data and build/persist processed data, optionally updating manifest."""
        sym = normalize_symbol(symbol)
        raw_p = self.raw_path(sym)
        proc_p = self.processed_path(sym)

        raw_df = raw_df.sort_values("date").drop_duplicates(subset=["date"], keep="last").reset_index(drop=True)
        raw_df.to_parquet(raw_p, index=False, engine="pyarrow")

        proc_df = process_raw_ohlcv(raw_df, sym)
        proc_df.to_parquet(proc_p, index=False, engine="pyarrow")

        if update_manifest:
            self._update_manifest_entry(sym, proc_df, proc_p)
        return proc_df

    def download_or_update(
        self,
        symbols: Sequence[str],
        start_date: str = "2020-01-01",
        end_date: str | None = None,
        *,
        fetcher: MarketDataFetcher | None = None,
        incremental: bool = True,
        preferred_sources: Sequence[str] | None = None,
        is_index: bool = False,
        batch_size: int = 50,
        continue_on_error: bool = False,
        progress_callback: Any | None = None,
    ) -> dict[str, QualityReport]:
        """Download or incrementally update daily data for a list of symbols in batches."""
        owns_fetcher = fetcher is None
        fetcher = fetcher or MarketDataFetcher()
        end_dt = end_date or datetime.now().strftime("%Y-%m-%d")
        reports: dict[str, QualityReport] = {}
        failed_symbols: dict[str, str] = {}

        unique_syms = list(dict.fromkeys(symbols))
        total = len(unique_syms)
        manifest = self._load_manifest()
        manifest_dirty = False

        try:
            for idx, raw_sym in enumerate(unique_syms, start=1):
                info = get_symbol_info(raw_sym, is_index=is_index)
                sym = info.symbol
                raw_p = self.raw_path(sym)

                existing_raw: pd.DataFrame | None = None
                fetch_start = start_date
                overlap_date: pd.Timestamp | None = None

                if incremental and raw_p.exists():
                    existing_raw = pd.read_parquet(raw_p)
                    if not existing_raw.empty:
                        existing_raw["date"] = pd.to_datetime(existing_raw["date"]).dt.normalize()
                        max_dt = existing_raw["date"].max()
                        min_dt = existing_raw["date"].min()
                        # Allow 7-day grace for start_date (holidays/IPOs) if already has early data
                        if pd.Timestamp(start_date) + pd.Timedelta(days=14) < min_dt and min_dt > pd.Timestamp("2020-02-01"):
                            # Only refetch if clearly missing requested earlier history (not just later IPO)
                            pass
                        if max_dt >= pd.Timestamp(end_dt) - pd.Timedelta(days=1):
                            proc_df = self.load_symbol(sym)
                            reports[sym] = check_ohlcv_quality(proc_df, sym)
                            if progress_callback:
                                progress_callback(idx, total, sym, "cached")
                            continue
                        overlap_date = max_dt
                        fetch_start = max_dt.strftime("%Y-%m-%d")

                try:
                    new_raw = fetcher.fetch(
                        sym,
                        fetch_start,
                        end_dt,
                        is_index=(info.asset_type == "index"),
                        preferred_sources=preferred_sources,
                    )
                except Exception as exc:
                    if existing_raw is not None and not existing_raw.empty:
                        logger.warning("Incremental update failed for %s (%s); keeping existing data", sym, exc)
                        proc_df = self.load_symbol(sym)
                        reports[sym] = check_ohlcv_quality(proc_df, sym)
                        if progress_callback:
                            progress_callback(idx, total, sym, "kept_existing")
                        continue
                    if continue_on_error:
                        logger.warning("Download failed for %s: %s", sym, exc)
                        failed_symbols[sym] = str(exc)
                        if progress_callback:
                            progress_callback(idx, total, sym, f"failed: {exc}")
                        continue
                    raise

                if existing_raw is not None and overlap_date is not None and not new_raw.empty:
                    old_row = existing_raw[existing_raw["date"] == overlap_date]
                    new_row = new_raw[new_raw["date"] == overlap_date]
                    adj_shifted = False
                    if not old_row.empty and not new_row.empty:
                        old_adj = float(old_row["adj_factor"].iloc[-1])
                        new_adj = float(new_row["adj_factor"].iloc[-1])
                        if old_adj > 0 and abs(new_adj - old_adj) / old_adj > 1e-4:
                            adj_shifted = True

                    if adj_shifted:
                        logger.info(
                            "Corporate action / adj_factor shift detected for %s; refetching full range %s..%s",
                            sym,
                            start_date,
                            end_dt,
                        )
                        combined = fetcher.fetch(
                            sym,
                            start_date,
                            end_dt,
                            is_index=(info.asset_type == "index"),
                            preferred_sources=preferred_sources,
                        )
                    else:
                        combined = pd.concat([existing_raw, new_raw], ignore_index=True)
                else:
                    combined = new_raw

                proc_df = self.save_raw_and_process(sym, combined, update_manifest=False)
                self._record_manifest_in_memory(manifest, sym, proc_df, self.processed_path(sym))
                manifest_dirty = True
                reports[sym] = check_ohlcv_quality(proc_df, sym)

                if progress_callback:
                    progress_callback(idx, total, sym, f"ok ({len(proc_df)} rows)")

                if batch_size > 0 and (idx % batch_size == 0) and manifest_dirty:
                    self._flush_manifest(manifest)
                    manifest_dirty = False
        finally:
            if manifest_dirty:
                self._flush_manifest(manifest)
            if owns_fetcher:
                fetcher.close()

        if failed_symbols:
            logger.warning("Batch completed with %d failed symbols: %s", len(failed_symbols), list(failed_symbols)[:10])

        return reports

    def load_symbol(
        self,
        symbol: str,
        start_date: str | None = None,
        end_date: str | None = None,
        *,
        layer: str = "processed",
    ) -> pd.DataFrame:
        """Load a single symbol's Parquet data as a Pandas DataFrame."""
        sym = normalize_symbol(symbol)
        path = self.processed_path(sym) if layer == "processed" else self.raw_path(sym)
        if not path.exists():
            raise FileNotFoundError(f"Data file not found for {sym} at {path}")

        df = pd.read_parquet(path)
        df["date"] = pd.to_datetime(df["date"]).dt.normalize()
        if start_date is not None:
            df = df[df["date"] >= pd.Timestamp(start_date)]
        if end_date is not None:
            df = df[df["date"] <= pd.Timestamp(end_date)]
        return df.sort_values("date").reset_index(drop=True)

    def load_symbol_polars(
        self,
        symbol: str,
        start_date: str | None = None,
        end_date: str | None = None,
        *,
        layer: str = "processed",
    ) -> pl.DataFrame:
        """Load a single symbol's Parquet data as a Polars DataFrame for high-speed processing."""
        sym = normalize_symbol(symbol)
        path = self.processed_path(sym) if layer == "processed" else self.raw_path(sym)
        if not path.exists():
            raise FileNotFoundError(f"Data file not found for {sym} at {path}")

        lf = pl.scan_parquet(path)
        if start_date is not None:
            lf = lf.filter(pl.col("date") >= pd.Timestamp(start_date))
        if end_date is not None:
            lf = lf.filter(pl.col("date") <= pd.Timestamp(end_date))
        return lf.sort("date").collect()

    def load_panel(
        self,
        symbols: Sequence[str],
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> dict[str, pd.DataFrame]:
        """Load wide DataFrames (index=date, columns=symbol) for OHLCV & adjusted fields."""
        norm_syms = [normalize_symbol(s) for s in symbols]
        frames: list[pd.DataFrame] = []
        for sym in norm_syms:
            df = self.load_symbol(sym, start_date=start_date, end_date=end_date)
            if not df.empty:
                frames.append(df)

        if not frames:
            raise ValueError(f"No data loaded for symbols={norm_syms} in {start_date}..{end_date}")

        long_df = pd.concat(frames, ignore_index=True)
        panel: dict[str, pd.DataFrame] = {}
        fields = [
            "open",
            "high",
            "low",
            "close",
            "volume",
            "amount",
            "adj_factor",
            "adj_open",
            "adj_high",
            "adj_low",
            "adj_close",
            "is_suspended",
        ]
        for field in fields:
            if field in long_df.columns:
                piv = long_df.pivot(index="date", columns="symbol", values=field)
                # Preserve requested column ordering
                cols = [s for s in norm_syms if s in piv.columns]
                panel[field] = piv[cols].sort_index()

        # Fill is_suspended missing (non-trading holiday in cross-market CN+HK panels) as True
        if "is_suspended" in panel:
            panel["is_suspended"] = panel["is_suspended"].astype("boolean").fillna(True).astype(bool)
        if "volume" in panel:
            panel["volume"] = panel["volume"].fillna(0.0)

        return panel

    def list_symbols(self, layer: str = "processed") -> list[str]:
        target = self.processed_dir if layer == "processed" else self.raw_dir
        return sorted(p.stem for p in target.glob("*.parquet"))

    def check_all(self, symbols: Sequence[str] | None = None) -> dict[str, QualityReport]:
        syms = [normalize_symbol(s) for s in symbols] if symbols else self.list_symbols()
        reports: dict[str, QualityReport] = {}
        for sym in syms:
            df = self.load_symbol(sym)
            reports[sym] = check_ohlcv_quality(df, sym)
        return reports

    def get_dataset_version(self, symbols: Sequence[str] | None = None) -> dict[str, Any]:
        """Compute a reproducible version fingerprint for the requested symbols."""
        manifest = self._load_manifest()
        target_syms = (
            sorted(normalize_symbol(s) for s in symbols)
            if symbols
            else sorted(manifest.get("symbols", {}).keys())
        )
        subset = {s: manifest.get("symbols", {}).get(s, {}) for s in target_syms}
        canonical = json.dumps(subset, sort_keys=True).encode("utf-8")
        digest = hashlib.sha256(canonical).hexdigest()[:16]
        return {
            "version_hash": digest,
            "symbol_count": len(target_syms),
            "symbols": subset,
        }

    def _load_manifest(self) -> dict[str, Any]:
        if self.manifest_path.exists():
            with self.manifest_path.open("r", encoding="utf-8") as f:
                return json.load(f)
        return {"updated_at": None, "symbols": {}}

    def _record_manifest_in_memory(
        self, manifest: dict[str, Any], symbol: str, proc_df: pd.DataFrame, proc_path: Path
    ) -> None:
        manifest["updated_at"] = datetime.now(UTC).isoformat()
        manifest.setdefault("symbols", {})[symbol] = {
            "rows": len(proc_df),
            "start_date": proc_df["date"].min().strftime("%Y-%m-%d") if not proc_df.empty else None,
            "end_date": proc_df["date"].max().strftime("%Y-%m-%d") if not proc_df.empty else None,
            "sha256": _file_sha256(proc_path),
            "source": str(proc_df["source"].iloc[-1]) if not proc_df.empty else "unknown",
        }

    def _flush_manifest(self, manifest: dict[str, Any]) -> None:
        with self.manifest_path.open("w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2, sort_keys=True)

    def _update_manifest_entry(self, symbol: str, proc_df: pd.DataFrame, proc_path: Path) -> None:
        manifest = self._load_manifest()
        self._record_manifest_in_memory(manifest, symbol, proc_df, proc_path)
        self._flush_manifest(manifest)
