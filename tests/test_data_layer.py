"""Tests for symbol normalization, Parquet storage, quality validation, universes, and PIT fundamentals."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from quantlab.data.fundamentals import PointInTimeFundamentalsStore
from quantlab.data.quality import check_ohlcv_quality
from quantlab.data.storage import LocalDataStore
from quantlab.data.symbols import get_symbol_info, normalize_symbol
from quantlab.data.universe import Universe, UniverseMember
from tests.conftest import make_synthetic_ohlcv


def test_symbol_normalization_and_market_rules():
    assert normalize_symbol("600519") == "600519.SH"
    assert normalize_symbol("sh.600519") == "600519.SH"
    assert normalize_symbol("600519.SS") == "600519.SH"
    assert normalize_symbol("000001") == "000001.SZ"
    assert normalize_symbol("00700.HK") == "0700.HK"
    assert normalize_symbol("700") == "0700.HK"
    assert normalize_symbol("^HSI") == "HSI.HK"
    assert normalize_symbol("sh000300") == "000300.SH"

    cn_main = get_symbol_info("600519.SH")
    assert cn_main.market == "CN"
    assert cn_main.lot_size == 100
    assert cn_main.price_limit == pytest.approx(0.10)
    assert cn_main.t_plus_1 is True

    cn_chinext = get_symbol_info("300750.SZ")
    assert cn_chinext.price_limit == pytest.approx(0.20)

    cn_st = get_symbol_info("600000.SH", is_st=True)
    assert cn_st.price_limit == pytest.approx(0.05)

    hk_tencent = get_symbol_info("0700.HK")
    assert hk_tencent.market == "HK"
    assert hk_tencent.lot_size == 100
    assert hk_tencent.price_limit is None
    assert hk_tencent.t_plus_1 is False
    assert hk_tencent.akshare_code == "00700"
    assert hk_tencent.yfinance_code == "0700.HK"

    hk_hsbc = get_symbol_info("0005.HK")
    assert hk_hsbc.lot_size == 400


def test_local_parquet_store_raw_processed_and_polars(tmp_path: Path):
    store = LocalDataStore(tmp_path / "data")
    df = make_synthetic_ohlcv("600036.SH", n_days=60, adj_factor_split_idx=30)
    raw_cols = ["date", "symbol", "open", "high", "low", "close", "volume", "amount", "adj_factor", "source"]
    proc = store.save_raw_and_process("600036.SH", df[raw_cols])

    assert store.raw_path("600036.SH").exists()
    assert store.processed_path("600036.SH").exists()
    assert len(proc) == 60
    assert np.allclose(proc["adj_close"], proc["close"] * proc["adj_factor"])

    loaded_pd = store.load_symbol("600036.SH")
    loaded_pl = store.load_symbol_polars("600036.SH")
    assert len(loaded_pd) == 60
    assert loaded_pl.height == 60

    ver = store.get_dataset_version(["600036.SH"])
    assert len(ver["version_hash"]) == 16
    assert ver["symbol_count"] == 1


def test_data_quality_checker_detects_anomalies():
    clean = make_synthetic_ohlcv("600036.SH", n_days=50)
    rep_clean = check_ohlcv_quality(clean, "600036.SH")
    assert rep_clean.passed is True

    dirty = clean.copy()
    dirty.loc[5, "close"] = -1.0  # non-positive price -> error
    dirty.loc[10, "volume"] = -100.0  # negative volume -> error
    dirty = pd.concat([dirty, dirty.iloc[[0]]], ignore_index=True)  # duplicate & out of order
    rep_dirty = check_ohlcv_quality(dirty, "600036.SH")
    assert rep_dirty.passed is False
    checks = {i.check for i in rep_dirty.issues}
    assert "duplicate_dates" in checks
    assert "non_positive_price" in checks
    assert "negative_volume" in checks


def test_point_in_time_universe_and_delisting():
    dates = pd.bdate_range("2022-01-03", periods=20)
    u = Universe(
        name="pit_test",
        members=[
            UniverseMember(symbol="600036.SH", effective_from="2022-01-03"),
            UniverseMember(
                symbol="000001.SZ",
                effective_from="2022-01-10",
                is_delisted=True,
                delist_date="2022-01-20",
            ),
        ],
    )
    mask = u.membership_mask(dates)
    assert bool(mask.loc["2022-01-05", "000001.SZ"]) is False
    assert bool(mask.loc["2022-01-12", "000001.SZ"]) is True
    assert bool(mask.loc["2022-01-24", "000001.SZ"]) is False
    assert u.delist_dates()["000001.SZ"] == pd.Timestamp("2022-01-20")


def test_pit_fundamentals_no_lookahead(tmp_path: Path):
    fstore = PointInTimeFundamentalsStore(tmp_path / "data")
    # Q1 ends 2023-03-31, announced 2023-04-28; Q2 ends 2023-06-30, announced 2023-08-20
    pit_df = pd.DataFrame(
        {
            "symbol": ["600036.SH", "600036.SH"],
            "report_date": ["2023-03-31", "2023-06-30"],
            "announce_date": ["2023-04-28", "2023-08-20"],
            "roe": [15.0, 18.5],
        }
    )
    fstore.save("600036.SH", pit_df)

    trading_dates = pd.DatetimeIndex(["2023-04-03", "2023-04-27", "2023-04-28", "2023-07-03", "2023-08-21"])
    aligned = fstore.align_to_dates("600036.SH", trading_dates, fields=["roe"])

    # Before 2023-04-28 announce date, Q1 ROE must still be NaN (no look-ahead!)
    assert pd.isna(aligned.loc["2023-04-03", "roe"])
    assert pd.isna(aligned.loc["2023-04-27", "roe"])
    # On 2023-04-28, Q1 ROE becomes available
    assert aligned.loc["2023-04-28", "roe"] == pytest.approx(15.0)
    # On 2023-07-03 (after Q2 report_date, BEFORE Q2 announce_date), MUST still see Q1 (15.0)!
    assert aligned.loc["2023-07-03", "roe"] == pytest.approx(15.0)
    # After 2023-08-20 announce_date, Q2 ROE (18.5) becomes available
    assert aligned.loc["2023-08-21", "roe"] == pytest.approx(18.5)

    # Invalid announce_date < report_date must raise ValueError
    bad_df = pd.DataFrame(
        {"symbol": ["600036.SH"], "report_date": ["2023-06-30"], "announce_date": ["2023-06-01"], "roe": [10.0]}
    )
    with pytest.raises(ValueError, match="announce_date earlier than report_date"):
        fstore.save("600036.SH", bad_df)


def test_pit_fundamentals_earnings_surprise_and_valuation_panel(tmp_path: Path):
    fstore = PointInTimeFundamentalsStore(tmp_path / "data")
    q_df = pd.DataFrame(
        {
            "symbol": ["600036.SH"] * 5,
            "report_date": ["2022-03-31", "2022-06-30", "2022-09-30", "2022-12-31", "2023-03-31"],
            "announce_date": ["2022-04-28", "2022-08-25", "2022-10-29", "2023-03-25", "2023-04-28"],
            "roe": [0.04, 0.08, 0.12, 0.16, 0.05],
            "eps_ttm": [4.5, 4.7, 4.9, 5.2, 5.6],
        }
    )
    fstore.save("600036.SH", q_df)

    val_df = pd.DataFrame(
        {
            "date": ["2023-04-27", "2023-04-28", "2023-05-04"],
            "pe_ttm": [6.0, 6.25, 6.5],
            "pb_mrq": [1.0, 1.05, 1.1],
            "ps_ttm": [2.5, 2.6, 2.7],
        }
    )
    fstore.save_valuation("600036.SH", val_df)

    dates = pd.DatetimeIndex(["2023-04-27", "2023-04-28", "2023-05-04"])
    panel = fstore.align_panel(["600036.SH"], dates)
    assert "roe" in panel and "sue" in panel and "ep_ttm" in panel and "bp_mrq" in panel
    # Before Q1 2023 announce date (2023-04-28), sees Q4 2022 eps_ttm=5.2
    assert panel["eps_ttm"].loc["2023-04-27", "600036.SH"] == pytest.approx(5.2)
    # On 2023-04-28, sees Q1 2023 eps_ttm=5.6 and positive SUE
    assert panel["eps_ttm"].loc["2023-04-28", "600036.SH"] == pytest.approx(5.6)
    assert panel["sue"].loc["2023-04-28", "600036.SH"] > 0.0
    assert panel["ep_ttm"].loc["2023-04-27", "600036.SH"] == pytest.approx(1.0 / 6.0)
    assert panel["bp_mrq"].loc["2023-04-27", "600036.SH"] == pytest.approx(1.0)
