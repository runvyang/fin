"""Market data providers: AKShare (primary), Baostock, and yfinance (supplementary)."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from collections.abc import Sequence
from datetime import datetime

import numpy as np
import pandas as pd

from quantlab.data.symbols import SymbolInfo, get_symbol_info

logger = logging.getLogger(__name__)

RAW_COLUMNS = [
    "date",
    "symbol",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "amount",
    "adj_factor",
    "source",
]


def _empty_raw_df() -> pd.DataFrame:
    return pd.DataFrame(columns=RAW_COLUMNS)


def _standardize_raw_df(df: pd.DataFrame, symbol: str, source: str) -> pd.DataFrame:
    """Normalize provider output into the standard raw schema."""
    if df is None or df.empty:
        return _empty_raw_df()

    out = df.copy()
    out["date"] = pd.to_datetime(out["date"]).dt.tz_localize(None).dt.normalize()
    out["symbol"] = symbol
    out["source"] = source

    for col in ("open", "high", "low", "close", "volume", "amount", "adj_factor"):
        if col not in out.columns:
            out[col] = 1.0 if col == "adj_factor" else np.nan
        out[col] = pd.to_numeric(out[col], errors="coerce")

    out["adj_factor"] = out["adj_factor"].replace([np.inf, -np.inf], np.nan)
    if out["adj_factor"].isna().all():
        out["adj_factor"] = 1.0

    out = out[RAW_COLUMNS].dropna(subset=["date", "close"])
    out = out.sort_values("date").drop_duplicates(subset=["date"], keep="last").reset_index(drop=True)
    return out


class DataProvider(ABC):
    """Abstract base class for daily OHLCV market data providers."""

    name: str = "base"

    @abstractmethod
    def fetch_daily(
        self,
        info: SymbolInfo,
        start_date: str,
        end_date: str,
    ) -> pd.DataFrame:
        """Fetch raw daily OHLCV + adj_factor for a symbol over [start_date, end_date]."""


class AKShareProvider(DataProvider):
    """Primary provider using AKShare (Eastmoney / Sina endpoints)."""

    name = "akshare"

    def fetch_daily(
        self,
        info: SymbolInfo,
        start_date: str,
        end_date: str,
    ) -> pd.DataFrame:
        import akshare as ak

        start_fmt = pd.Timestamp(start_date).strftime("%Y%m%d")
        end_fmt = pd.Timestamp(end_date).strftime("%Y%m%d")

        if info.asset_type == "index":
            return self._fetch_index(ak, info, start_date, end_date)
        if info.market == "CN":
            return self._fetch_cn_stock(ak, info, start_fmt, end_fmt)
        if info.market == "HK":
            return self._fetch_hk_stock(ak, info, start_fmt, end_fmt)
        raise ValueError(f"Unsupported market {info.market}")

    def _fetch_cn_stock(
        self, ak, info: SymbolInfo, start_fmt: str, end_fmt: str
    ) -> pd.DataFrame:
        prefixed = f"{info.exchange.lower()}{info.code.zfill(6)}"
        # Try Tencent endpoint first (reliable, low throttling), then Eastmoney
        tx_fn = getattr(ak, "stock_zh_a_hist_tx", None)
        if tx_fn is not None:
            try:
                raw_df = tx_fn(symbol=prefixed, start_date=start_fmt, end_date=end_fmt, adjust="")
                if raw_df is not None and not raw_df.empty:
                    if "amount" in raw_df.columns and "volume" not in raw_df.columns:
                        # Tencent returns amount in lots/hands on some versions
                        raw_df = raw_df.rename(columns={"amount": "volume"})
                    try:
                        hfq_df = tx_fn(symbol=prefixed, start_date=start_fmt, end_date=end_fmt, adjust="hfq")
                        if hfq_df is not None and not hfq_df.empty and "close" in hfq_df.columns:
                            hfq_df = hfq_df[["date", "close"]].rename(columns={"close": "hfq_close"})
                            merged = raw_df.merge(hfq_df, on="date", how="left")
                            rc = pd.to_numeric(merged["close"], errors="coerce")
                            hc = pd.to_numeric(merged["hfq_close"], errors="coerce")
                            merged["adj_factor"] = np.where(rc > 0, hc / rc, np.nan)
                            raw_df = merged
                        else:
                            raw_df["adj_factor"] = 1.0
                    except Exception:
                        raw_df["adj_factor"] = 1.0
                    return _standardize_raw_df(raw_df, info.symbol, self.name)
            except Exception as exc:
                logger.warning("AKShare tx CN fetch failed for %s: %s", info.symbol, exc)

        hist_fn = getattr(ak, "stock_zh_a_hist_em", None) or ak.stock_zh_a_hist
        raw_df = hist_fn(
            symbol=info.akshare_code,
            period="daily",
            start_date=start_fmt,
            end_date=end_fmt,
            adjust="",
        )
        if raw_df is None or raw_df.empty:
            return _empty_raw_df()

        col_map = {
            "日期": "date",
            "开盘": "open",
            "最高": "high",
            "最低": "low",
            "收盘": "close",
            "成交量": "volume",
            "成交额": "amount",
        }
        raw_df = raw_df.rename(columns=col_map)
        # AKShare Eastmoney daily reports volume in lots (100 shares); convert to shares
        if "volume" in raw_df.columns:
            raw_df["volume"] = pd.to_numeric(raw_df["volume"], errors="coerce") * 100.0

        # Fetch backward-adjusted (hfq) close to compute exact adjustment factor
        try:
            hfq_df = hist_fn(
                symbol=info.akshare_code,
                period="daily",
                start_date=start_fmt,
                end_date=end_fmt,
                adjust="hfq",
            )
            if hfq_df is not None and not hfq_df.empty:
                hfq_df = hfq_df.rename(columns={"日期": "date", "收盘": "hfq_close"})[
                    ["date", "hfq_close"]
                ]
                merged = raw_df.merge(hfq_df, on="date", how="left")
                raw_close = pd.to_numeric(merged["close"], errors="coerce")
                hfq_close = pd.to_numeric(merged["hfq_close"], errors="coerce")
                merged["adj_factor"] = np.where(raw_close > 0, hfq_close / raw_close, np.nan)
                raw_df = merged
            else:
                raw_df["adj_factor"] = 1.0
        except Exception as exc:
            logger.warning("AKShare hfq fetch failed for %s: %s", info.symbol, exc)
            raw_df["adj_factor"] = 1.0

        return _standardize_raw_df(raw_df, info.symbol, self.name)

    def _fetch_hk_stock(
        self, ak, info: SymbolInfo, start_fmt: str, end_fmt: str
    ) -> pd.DataFrame:
        start_ts = pd.Timestamp(start_fmt)
        end_ts = pd.Timestamp(end_fmt)

        # Prefer Sina HK daily endpoint (fast, no push2 rate limits, provides raw + hfq)
        sina_fn = getattr(ak, "stock_hk_hist_sina", None) or getattr(ak, "stock_hk_daily", None)
        if sina_fn is not None:
            try:
                raw_df = sina_fn(symbol=info.akshare_code, period="daily", adjust="")
                if raw_df is not None and not raw_df.empty:
                    raw_df = raw_df.copy()
                    raw_df["date"] = pd.to_datetime(raw_df["date"])
                    raw_df = raw_df[(raw_df["date"] >= start_ts) & (raw_df["date"] <= end_ts)]
                    try:
                        hfq_df = sina_fn(symbol=info.akshare_code, period="daily", adjust="hfq")
                        if hfq_df is not None and not hfq_df.empty:
                            hfq_df = hfq_df[["date", "close"]].rename(columns={"close": "hfq_close"})
                            hfq_df["date"] = pd.to_datetime(hfq_df["date"])
                            merged = raw_df.merge(hfq_df, on="date", how="left")
                            rc = pd.to_numeric(merged["close"], errors="coerce")
                            hc = pd.to_numeric(merged["hfq_close"], errors="coerce")
                            merged["adj_factor"] = np.where(rc > 0, hc / rc, np.nan)
                            raw_df = merged
                        else:
                            raw_df["adj_factor"] = 1.0
                    except Exception as exc:
                        logger.warning("AKShare HK Sina hfq fetch failed for %s: %s", info.symbol, exc)
                        raw_df["adj_factor"] = 1.0
                    return _standardize_raw_df(raw_df, info.symbol, self.name)
            except Exception as exc:
                logger.warning("AKShare HK Sina fetch failed for %s: %s", info.symbol, exc)

        hist_fn = getattr(ak, "stock_hk_hist_em", None) or ak.stock_hk_hist
        raw_df = hist_fn(
            symbol=info.akshare_code,
            period="daily",
            start_date=start_fmt,
            end_date=end_fmt,
            adjust="",
        )
        if raw_df is None or raw_df.empty:
            return _empty_raw_df()

        col_map = {
            "日期": "date",
            "开盘": "open",
            "最高": "high",
            "最低": "low",
            "收盘": "close",
            "成交量": "volume",
            "成交额": "amount",
        }
        raw_df = raw_df.rename(columns=col_map)

        try:
            hfq_df = hist_fn(
                symbol=info.akshare_code,
                period="daily",
                start_date=start_fmt,
                end_date=end_fmt,
                adjust="hfq",
            )
            if hfq_df is not None and not hfq_df.empty:
                hfq_df = hfq_df.rename(columns={"日期": "date", "收盘": "hfq_close"})[
                    ["date", "hfq_close"]
                ]
                merged = raw_df.merge(hfq_df, on="date", how="left")
                raw_close = pd.to_numeric(merged["close"], errors="coerce")
                hfq_close = pd.to_numeric(merged["hfq_close"], errors="coerce")
                merged["adj_factor"] = np.where(raw_close > 0, hfq_close / raw_close, np.nan)
                raw_df = merged
            else:
                raw_df["adj_factor"] = 1.0
        except Exception as exc:
            logger.warning("AKShare HK hfq fetch failed for %s: %s", info.symbol, exc)
            raw_df["adj_factor"] = 1.0

        return _standardize_raw_df(raw_df, info.symbol, self.name)

    def _fetch_index(
        self, ak, info: SymbolInfo, start_date: str, end_date: str
    ) -> pd.DataFrame:
        df = None
        if info.market == "CN":
            for fn_name in ("index_zh_daily_sina", "index_zh_daily_em", "stock_zh_index_daily_em"):
                fn = getattr(ak, fn_name, None)
                if fn is None:
                    continue
                try:
                    df = fn(symbol=info.akshare_code)
                    if df is not None and not df.empty:
                        break
                except Exception as exc:
                    logger.warning("AKShare %s failed for %s: %s", fn_name, info.symbol, exc)
        else:
            for fn_name in ("index_hk_daily_sina", "index_hk_daily_em", "stock_hk_index_daily_em"):
                fn = getattr(ak, fn_name, None)
                if fn is None:
                    continue
                try:
                    df = fn(symbol=info.akshare_code)
                    if df is not None and not df.empty:
                        break
                except Exception as exc:
                    logger.warning("AKShare %s failed for %s: %s", fn_name, info.symbol, exc)

        if df is None or df.empty:
            return _empty_raw_df()

        col_map = {
            "date": "date",
            "日期": "date",
            "open": "open",
            "开盘": "open",
            "high": "high",
            "最高": "high",
            "low": "low",
            "最低": "low",
            "close": "close",
            "收盘": "close",
            "volume": "volume",
            "成交量": "volume",
            "amount": "amount",
            "成交额": "amount",
        }
        df = df.rename(columns=col_map)
        df["date"] = pd.to_datetime(df["date"])
        df = df[(df["date"] >= pd.Timestamp(start_date)) & (df["date"] <= pd.Timestamp(end_date))]
        df["adj_factor"] = 1.0
        return _standardize_raw_df(df, info.symbol, self.name)


class BaostockProvider(DataProvider):
    """Supplementary A-share provider using Baostock with reusable login session."""

    name = "baostock"

    def __init__(self) -> None:
        self._logged_in = False

    def ensure_login(self) -> None:
        if self._logged_in:
            return
        import baostock as bs

        lg = bs.login()
        if lg.error_code != "0":
            raise RuntimeError(f"Baostock login failed: {lg.error_msg}")
        self._logged_in = True

    def close(self) -> None:
        if self._logged_in:
            import baostock as bs

            try:
                bs.logout()
            finally:
                self._logged_in = False

    def fetch_daily(
        self,
        info: SymbolInfo,
        start_date: str,
        end_date: str,
    ) -> pd.DataFrame:
        if info.market != "CN" or not info.baostock_code:
            raise ValueError(f"Baostock only supports CN equities/indices, got {info.symbol}")

        import baostock as bs

        start_s = pd.Timestamp(start_date).strftime("%Y-%m-%d")
        end_s = pd.Timestamp(end_date).strftime("%Y-%m-%d")

        self.ensure_login()

        fields = "date,open,high,low,close,volume,amount"
        rs_raw = bs.query_history_k_data_plus(
            info.baostock_code,
            fields,
            start_date=start_s,
            end_date=end_s,
            frequency="d",
            adjustflag="3",  # unadjusted
        )
        if rs_raw.error_code != "0":
            # Retry once with fresh login if session timed out
            self.close()
            self.ensure_login()
            rs_raw = bs.query_history_k_data_plus(
                info.baostock_code,
                fields,
                start_date=start_s,
                end_date=end_s,
                frequency="d",
                adjustflag="3",
            )

        rows_raw = []
        while rs_raw.error_code == "0" and rs_raw.next():
            rows_raw.append(rs_raw.get_row_data())
        raw_df = pd.DataFrame(rows_raw, columns=rs_raw.fields)
        if raw_df.empty:
            return _empty_raw_df()

        if info.asset_type == "index":
            raw_df["adj_factor"] = 1.0
        else:
            rs_hfq = bs.query_history_k_data_plus(
                info.baostock_code,
                "date,close",
                start_date=start_s,
                end_date=end_s,
                frequency="d",
                adjustflag="1",  # backward adjusted (hfq)
            )
            rows_hfq = []
            while rs_hfq.error_code == "0" and rs_hfq.next():
                rows_hfq.append(rs_hfq.get_row_data())
            hfq_df = pd.DataFrame(rows_hfq, columns=["date", "hfq_close"])
            merged = raw_df.merge(hfq_df, on="date", how="left")
            c_raw = pd.to_numeric(merged["close"], errors="coerce")
            c_hfq = pd.to_numeric(merged["hfq_close"], errors="coerce")
            merged["adj_factor"] = np.where(c_raw > 0, c_hfq / c_raw, np.nan)
            raw_df = merged

        return _standardize_raw_df(raw_df, info.symbol, self.name)


class YFinanceProvider(DataProvider):
    """Supplementary provider using yfinance (reliable for HK and CN equities & indices)."""

    name = "yfinance"

    def fetch_daily(
        self,
        info: SymbolInfo,
        start_date: str,
        end_date: str,
    ) -> pd.DataFrame:
        import yfinance as yf

        # yfinance end date is exclusive, so add 1 day
        start_s = pd.Timestamp(start_date).strftime("%Y-%m-%d")
        end_s = (pd.Timestamp(end_date) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")

        df = yf.download(
            info.yfinance_code,
            start=start_s,
            end=end_s,
            auto_adjust=False,
            progress=False,
            multi_level_index=False,
        )
        if df is None or df.empty:
            return _empty_raw_df()

        # Handle possible MultiIndex columns in newer yfinance versions
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

        df = df.reset_index()
        date_col = "Date" if "Date" in df.columns else df.columns[0]
        out = pd.DataFrame(
            {
                "date": df[date_col],
                "open": df["Open"],
                "high": df["High"],
                "low": df["Low"],
                "close": df["Close"],
                "volume": df["Volume"],
                "amount": pd.to_numeric(df["Close"], errors="coerce")
                * pd.to_numeric(df["Volume"], errors="coerce"),
            }
        )
        if "Adj Close" in df.columns and info.asset_type != "index":
            c = pd.to_numeric(df["Close"], errors="coerce")
            ac = pd.to_numeric(df["Adj Close"], errors="coerce")
            out["adj_factor"] = np.where(c > 0, ac / c, np.nan)
        else:
            out["adj_factor"] = 1.0

        return _standardize_raw_df(out, info.symbol, self.name)


class MarketDataFetcher:
    """Orchestrates provider fallback chains (AKShare -> Baostock -> yfinance)."""

    def __init__(self, providers: dict[str, DataProvider] | None = None) -> None:
        self.providers: dict[str, DataProvider] = providers or {
            "akshare": AKShareProvider(),
            "baostock": BaostockProvider(),
            "yfinance": YFinanceProvider(),
        }

    def fetch(
        self,
        symbol: str,
        start_date: str,
        end_date: str | None = None,
        *,
        is_index: bool = False,
        preferred_sources: Sequence[str] | None = None,
    ) -> pd.DataFrame:
        info = get_symbol_info(symbol, is_index=is_index)
        end_dt = end_date or datetime.now().strftime("%Y-%m-%d")

        if preferred_sources is not None:
            chain = list(preferred_sources)
        elif info.market == "CN":
            chain = ["akshare", "baostock", "yfinance"]
        else:
            chain = ["akshare", "yfinance"]

        errors: list[str] = []
        for source_name in chain:
            provider = self.providers.get(source_name)
            if provider is None:
                continue
            try:
                logger.info("Fetching %s (%s -> %s) via %s", info.symbol, start_date, end_dt, source_name)
                df = provider.fetch_daily(info, start_date, end_dt)
                if not df.empty:
                    return df
                errors.append(f"{source_name}: returned empty DataFrame")
            except Exception as exc:
                logger.warning("Provider %s failed for %s: %s", source_name, info.symbol, exc)
                errors.append(f"{source_name}: {exc}")

        raise RuntimeError(
            f"All data providers failed for {info.symbol} ({start_date}..{end_dt}): "
            + "; ".join(errors)
        )

    def close(self) -> None:
        """Close any persistent provider connections (e.g. Baostock session)."""
        for prov in self.providers.values():
            close_fn = getattr(prov, "close", None)
            if callable(close_fn):
                close_fn()
