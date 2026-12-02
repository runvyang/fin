"""Index constituent synchronization for CSI 300, CSI 500, and Hang Seng universes."""

from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from quantlab.data.symbols import normalize_symbol
from quantlab.data.universe import Universe, UniverseMember

logger = logging.getLogger(__name__)


def _query_baostock_constituents(index_type: str, date_str: str | None = None) -> list[str]:
    import baostock as bs

    fn = bs.query_hs300_stocks if index_type == "csi300" else bs.query_zz500_stocks
    rs = fn(date=date_str) if date_str else fn()
    syms: list[str] = []
    while rs.error_code == "0" and rs.next():
        row = rs.get_row_data()
        # Fields: ['updateDate', 'code', 'code_name']
        if len(row) >= 2 and row[1]:
            try:
                syms.append(normalize_symbol(row[1]))
            except ValueError:
                continue
    return sorted(set(syms))


def sync_cn_index_universe(
    index_type: str,
    *,
    universes_dir: str | Path = "data/universes",
    pit_start_year: int | None = None,
    pit_end_year: int | None = None,
) -> tuple[Universe, Path]:
    """Fetch CSI 300 or CSI 500 constituents from Baostock and save as a Universe YAML.

    If `pit_start_year` is supplied, queries semi-annual historical snapshots (Jan & Jul of each year
    plus current latest snapshot) to construct approximate point-in-time membership windows
    (`effective_from` / `effective_to`), substantially reducing survivorship bias compared to a
    static today-only list.
    """
    idx_l = index_type.lower()
    if idx_l not in ("csi300", "csi500"):
        raise ValueError(f"Unsupported CN index_type: {index_type!r}. Use 'csi300' or 'csi500'.")

    import baostock as bs

    lg = bs.login()
    if lg.error_code != "0":
        raise RuntimeError(f"Baostock login failed: {lg.error_msg}")

    benchmark = "000300.SH" if idx_l == "csi300" else "000905.SH"
    label = "CSI 300" if idx_l == "csi300" else "CSI 500"

    try:
        members: list[UniverseMember] = []
        if pit_start_year is None:
            syms = _query_baostock_constituents(idx_l)
            members = [UniverseMember(symbol=s, effective_from="2010-01-01") for s in syms]
            desc = f"Full {label} constituents snapshot ({len(syms)} stocks, Baostock)"
        else:
            end_yr = pit_end_year or datetime.now().year
            snap_dates: list[str] = []
            for yr in range(pit_start_year, end_yr + 1):
                for md in ("01-10", "07-10"):
                    d = f"{yr}-{md}"
                    if pd.Timestamp(d) <= pd.Timestamp.now():
                        snap_dates.append(d)
            # Always include latest snapshot
            snapshots: list[tuple[str, set[str]]] = []
            for d in snap_dates:
                syms = set(_query_baostock_constituents(idx_l, date_str=d))
                if syms:
                    snapshots.append((d, syms))
            latest_syms = set(_query_baostock_constituents(idx_l))
            if latest_syms:
                snapshots.append((datetime.now().strftime("%Y-%m-%d"), latest_syms))

            # Build contiguous membership intervals per symbol across snapshots
            all_syms = sorted(set().union(*(s for _, s in snapshots)))
            for sym in all_syms:
                in_interval = False
                start_d: str | None = None
                for i, (snap_d, sym_set) in enumerate(snapshots):
                    present = sym in sym_set
                    if present and not in_interval:
                        # First snapshot where present: effective from previous snapshot or start
                        start_d = f"{pit_start_year}-01-01" if i == 0 else snap_d
                        in_interval = True
                    elif (not present) and in_interval and start_d is not None:
                        members.append(
                            UniverseMember(symbol=sym, effective_from=start_d, effective_to=snap_d)
                        )
                        in_interval = False
                        start_d = None
                if in_interval and start_d is not None:
                    members.append(UniverseMember(symbol=sym, effective_from=start_d, effective_to=None))

            desc = (
                f"Point-in-time {label} constituents ({pit_start_year}-{end_yr}, "
                f"{len(all_syms)} unique stocks across {len(snapshots)} snapshots, Baostock)"
            )
    finally:
        bs.logout()

    universe = Universe(
        name=idx_l,
        description=desc,
        market="CN",
        benchmark=benchmark,
        members=members,
    )
    out_dir = Path(universes_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{idx_l}.yaml"
    _write_universe_yaml(universe, out_path)
    return universe, out_path


# Curated major Hang Seng Composite / Hang Seng Index liquid blue chips fallback
HSI_BLUECHIPS: list[str] = [
    "0001.HK", "0002.HK", "0003.HK", "0005.HK", "0006.HK", "0011.HK", "0012.HK", "0016.HK",
    "0017.HK", "0027.HK", "0066.HK", "0101.HK", "0175.HK", "0241.HK", "0267.HK", "0288.HK",
    "0386.HK", "0388.HK", "0669.HK", "0688.HK", "0700.HK", "0762.HK", "0823.HK", "0857.HK",
    "0883.HK", "0939.HK", "0941.HK", "0960.HK", "0968.HK", "0981.HK", "0992.HK", "1038.HK",
    "1044.HK", "1088.HK", "1093.HK", "1109.HK", "1113.HK", "1177.HK", "1211.HK", "1299.HK",
    "1378.HK", "1398.HK", "1810.HK", "1876.HK", "1928.HK", "1929.HK", "1997.HK", "2020.HK",
    "2269.HK", "2313.HK", "2318.HK", "2319.HK", "2331.HK", "2382.HK", "2388.HK", "2628.HK",
    "2688.HK", "3690.HK", "3968.HK", "3988.HK", "6618.HK", "6690.HK", "6862.HK", "9618.HK",
    "9633.HK", "9888.HK", "9961.HK", "9988.HK", "9999.HK",
]


def sync_hsi_universe(
    *,
    universes_dir: str | Path = "data/universes",
) -> tuple[Universe, Path]:
    """Build and save the Hang Seng Index / HK major liquid constituents universe YAML."""
    syms: list[str] = list(HSI_BLUECHIPS)
    source_note = "curated HSI blue-chip constituents"

    # Attempt live AKShare HK constituent lookup if available
    try:
        import akshare as ak

        fn = getattr(ak, "stock_hk_index_spot_em", None) or getattr(ak, "index_stock_cons", None)
        if fn is not None and fn.__name__ == "index_stock_cons":
            df = fn(symbol="HSI")
            if df is not None and not df.empty:
                code_col = "品种代码" if "品种代码" in df.columns else df.columns[0]
                fetched = [normalize_symbol(f"{str(c).zfill(4)}.HK") for c in df[code_col].dropna()]
                if len(fetched) >= 30:
                    syms = sorted(set(fetched))
                    source_note = "AKShare live HSI constituents"
    except Exception as exc:
        logger.debug("Live HSI constituent lookup unavailable (%s); using curated HSI list", exc)

    members = [UniverseMember(symbol=s, effective_from="2010-01-01") for s in sorted(set(syms))]
    universe = Universe(
        name="hsi",
        description=f"Hang Seng liquid blue-chip universe ({len(members)} stocks, {source_note})",
        market="HK",
        benchmark="HSI.HK",
        members=members,
    )
    out_dir = Path(universes_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "hsi.yaml"
    _write_universe_yaml(universe, out_path)
    return universe, out_path


def _write_universe_yaml(universe: Universe, path: Path) -> None:
    payload: dict[str, Any] = {
        "name": universe.name,
        "description": universe.description,
        "market": universe.market,
        "benchmark": universe.benchmark,
        "members": [
            {
                "symbol": m.symbol,
                "effective_from": m.effective_from,
                **({"effective_to": m.effective_to} if m.effective_to else {}),
                **({"is_delisted": True, "delist_date": m.delist_date} if m.is_delisted else {}),
            }
            for m in universe.members
        ],
    }
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(payload, f, sort_keys=False, allow_unicode=True)
