"""Data quality validation checks for daily equity and index time series."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd


@dataclass
class QualityIssue:
    """Single data quality finding."""

    severity: str  # "error" | "warning" | "info"
    check: str
    message: str
    count: int = 0
    sample_dates: list[str] = field(default_factory=list)


@dataclass
class QualityReport:
    """Structured quality report for one symbol."""

    symbol: str
    rows: int
    start_date: str | None
    end_date: str | None
    passed: bool
    issues: list[QualityIssue] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "symbol": self.symbol,
            "rows": self.rows,
            "start_date": self.start_date,
            "end_date": self.end_date,
            "passed": self.passed,
            "issues": [
                {
                    "severity": i.severity,
                    "check": i.check,
                    "message": i.message,
                    "count": i.count,
                    "sample_dates": i.sample_dates,
                }
                for i in self.issues
            ],
        }


def check_ohlcv_quality(
    df: pd.DataFrame,
    symbol: str,
    *,
    max_daily_return_threshold: float = 0.35,
    max_calendar_gap_days: int = 15,
) -> QualityReport:
    """Run comprehensive data quality checks on a processed daily OHLCV DataFrame.

    Checks performed:
    - Non-empty dataset and required columns present
    - Duplicate or non-monotonic dates
    - Missing values in OHLC prices
    - Non-positive prices or negative volumes
    - OHLC bar consistency (low <= min(open, close) and high >= max(open, close))
    - Extreme single-day adjusted returns (potential bad tick or unadjusted split)
    - Adjustment factor validity (positive, finite)
    - Large calendar gaps (potential missing history or prolonged suspension)
    - Suspended trading days count (volume == 0)
    """
    issues: list[QualityIssue] = []

    if df is None or df.empty:
        issues.append(QualityIssue("error", "non_empty", "Dataset is empty"))
        return QualityReport(symbol=symbol, rows=0, start_date=None, end_date=None, passed=False, issues=issues)

    required_cols = {"date", "open", "high", "low", "close", "volume"}
    missing_cols = sorted(required_cols - set(df.columns))
    if missing_cols:
        issues.append(
            QualityIssue("error", "schema", f"Missing required columns: {missing_cols}", count=len(missing_cols))
        )
        return QualityReport(symbol=symbol, rows=len(df), start_date=None, end_date=None, passed=False, issues=issues)

    dates = pd.to_datetime(df["date"])
    start_str = dates.min().strftime("%Y-%m-%d")
    end_str = dates.max().strftime("%Y-%m-%d")

    # 1. Duplicate dates
    dup_mask = dates.duplicated()
    if dup_mask.any():
        sample = dates[dup_mask].dt.strftime("%Y-%m-%d").head(5).tolist()
        issues.append(
            QualityIssue(
                "error",
                "duplicate_dates",
                f"Found {int(dup_mask.sum())} duplicate dates",
                count=int(dup_mask.sum()),
                sample_dates=sample,
            )
        )

    # 2. Monotonicity
    if not dates.is_monotonic_increasing:
        issues.append(QualityIssue("error", "date_order", "Dates are not monotonically increasing"))

    # 3. Missing OHLC values
    ohlc = df[["open", "high", "low", "close"]]
    na_rows = ohlc.isna().any(axis=1)
    if na_rows.any():
        sample = dates[na_rows].dt.strftime("%Y-%m-%d").head(5).tolist()
        issues.append(
            QualityIssue(
                "error",
                "missing_ohlc",
                f"Found {int(na_rows.sum())} rows with NaN OHLC values",
                count=int(na_rows.sum()),
                sample_dates=sample,
            )
        )

    # 4. Non-positive prices
    non_pos = (ohlc <= 0).any(axis=1)
    if non_pos.any():
        sample = dates[non_pos].dt.strftime("%Y-%m-%d").head(5).tolist()
        issues.append(
            QualityIssue(
                "error",
                "non_positive_price",
                f"Found {int(non_pos.sum())} rows with price <= 0",
                count=int(non_pos.sum()),
                sample_dates=sample,
            )
        )

    # 5. Negative volume
    neg_vol = df["volume"].fillna(0) < 0
    if neg_vol.any():
        sample = dates[neg_vol].dt.strftime("%Y-%m-%d").head(5).tolist()
        issues.append(
            QualityIssue(
                "error",
                "negative_volume",
                f"Found {int(neg_vol.sum())} rows with negative volume",
                count=int(neg_vol.sum()),
                sample_dates=sample,
            )
        )

    # 6. OHLC internal consistency (allow tiny float tolerance 1e-6)
    tol = 1e-6
    bad_ohlc = (
        (df["low"] > df[["open", "close"]].min(axis=1) + tol)
        | (df["high"] < df[["open", "close"]].max(axis=1) - tol)
        | (df["low"] > df["high"] + tol)
    )
    if bad_ohlc.any():
        sample = dates[bad_ohlc].dt.strftime("%Y-%m-%d").head(5).tolist()
        issues.append(
            QualityIssue(
                "warning",
                "ohlc_consistency",
                f"Found {int(bad_ohlc.sum())} rows where low/high violate open/close bounds",
                count=int(bad_ohlc.sum()),
                sample_dates=sample,
            )
        )

    # 7. Adjustment factor validity
    if "adj_factor" in df.columns:
        bad_adj = df["adj_factor"].isna() | (df["adj_factor"] <= 0) | (~np.isfinite(df["adj_factor"]))
        if bad_adj.any():
            sample = dates[bad_adj].dt.strftime("%Y-%m-%d").head(5).tolist()
            issues.append(
                QualityIssue(
                    "error",
                    "invalid_adj_factor",
                    f"Found {int(bad_adj.sum())} rows with invalid adj_factor",
                    count=int(bad_adj.sum()),
                    sample_dates=sample,
                )
            )

    # 8. Extreme adjusted single-day returns
    price_col = "adj_close" if "adj_close" in df.columns else "close"
    ret = df[price_col].pct_change()
    extreme = ret.abs() > max_daily_return_threshold
    if extreme.any():
        sample = dates[extreme].dt.strftime("%Y-%m-%d").head(5).tolist()
        issues.append(
            QualityIssue(
                "warning",
                "extreme_returns",
                f"Found {int(extreme.sum())} days with |return| > {max_daily_return_threshold:.0%}",
                count=int(extreme.sum()),
                sample_dates=sample,
            )
        )

    # 9. Large calendar gaps
    gap_days = dates.diff().dt.days
    big_gaps = gap_days > max_calendar_gap_days
    if big_gaps.any():
        sample = dates[big_gaps].dt.strftime("%Y-%m-%d").head(5).tolist()
        issues.append(
            QualityIssue(
                "warning",
                "calendar_gaps",
                f"Found {int(big_gaps.sum())} gaps > {max_calendar_gap_days} calendar days (possible suspension or missing data)",
                count=int(big_gaps.sum()),
                sample_dates=sample,
            )
        )

    # 10. Suspensions (volume == 0)
    zero_vol = df["volume"].fillna(0) == 0
    if zero_vol.any():
        sample = dates[zero_vol].dt.strftime("%Y-%m-%d").head(5).tolist()
        issues.append(
            QualityIssue(
                "info",
                "zero_volume_days",
                f"Found {int(zero_vol.sum())} zero-volume days (suspensions or index without volume)",
                count=int(zero_vol.sum()),
                sample_dates=sample,
            )
        )

    has_error = any(i.severity == "error" for i in issues)
    return QualityReport(
        symbol=symbol,
        rows=len(df),
        start_date=start_str,
        end_date=end_str,
        passed=not has_error,
        issues=issues,
    )
