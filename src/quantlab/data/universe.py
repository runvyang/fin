"""Configurable and point-in-time stock universes with delisting awareness."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from quantlab.data.symbols import normalize_symbol


@dataclass
class UniverseMember:
    """Single membership interval for a symbol inside a universe."""

    symbol: str
    effective_from: str = "1990-01-01"
    effective_to: str | None = None  # None means still active
    is_delisted: bool = False
    delist_date: str | None = None


@dataclass
class Universe:
    """Point-in-time aware equity universe to mitigate survivorship bias."""

    name: str
    description: str = ""
    market: str = "MIXED"
    benchmark: str | None = None
    members: list[UniverseMember] = field(default_factory=list)

    @property
    def all_symbols(self) -> list[str]:
        return sorted({normalize_symbol(m.symbol) for m in self.members})

    def membership_mask(self, dates: pd.DatetimeIndex, symbols: list[str] | None = None) -> pd.DataFrame:
        """Build a boolean DataFrame (index=dates, columns=symbols) indicating eligibility per date.

        Avoids survivorship bias by ensuring each stock is only eligible during its
        [effective_from, effective_to] window and never after its delist_date.
        """
        norm_syms = [normalize_symbol(s) for s in (symbols or self.all_symbols)]
        mask = pd.DataFrame(False, index=dates, columns=norm_syms)

        for m in self.members:
            sym = normalize_symbol(m.symbol)
            if sym not in mask.columns:
                continue
            start = pd.Timestamp(m.effective_from)
            end = pd.Timestamp(m.effective_to) if m.effective_to else pd.Timestamp("2100-01-01")
            if m.delist_date:
                end = min(end, pd.Timestamp(m.delist_date))
            eligible = (dates >= start) & (dates <= end)
            mask.loc[eligible, sym] = True

        return mask

    def delist_dates(self) -> dict[str, pd.Timestamp]:
        """Return mapping of symbol -> delisting date for delisted constituents."""
        out: dict[str, pd.Timestamp] = {}
        for m in self.members:
            if m.is_delisted and m.delist_date:
                out[normalize_symbol(m.symbol)] = pd.Timestamp(m.delist_date)
        return out

    @classmethod
    def from_symbols(
        cls,
        name: str,
        symbols: list[str],
        *,
        market: str = "MIXED",
        benchmark: str | None = None,
        description: str = "",
    ) -> Universe:
        members = [UniverseMember(symbol=normalize_symbol(s)) for s in symbols]
        return cls(name=name, description=description, market=market, benchmark=benchmark, members=members)

    @classmethod
    def from_yaml(cls, path: str | Path) -> Universe:
        with Path(path).open("r", encoding="utf-8") as f:
            raw: dict[str, Any] = yaml.safe_load(f) or {}

        members: list[UniverseMember] = []
        for item in raw.get("members", []):
            if isinstance(item, str):
                members.append(UniverseMember(symbol=normalize_symbol(item)))
            elif isinstance(item, dict):
                members.append(
                    UniverseMember(
                        symbol=normalize_symbol(item["symbol"]),
                        effective_from=str(item.get("effective_from", "1990-01-01")),
                        effective_to=item.get("effective_to"),
                        is_delisted=bool(item.get("is_delisted", False)),
                        delist_date=item.get("delist_date"),
                    )
                )

        # Also support simple `symbols:` list in YAML
        for s in raw.get("symbols", []):
            members.append(UniverseMember(symbol=normalize_symbol(s)))

        return cls(
            name=str(raw.get("name", Path(path).stem)),
            description=str(raw.get("description", "")),
            market=str(raw.get("market", "MIXED")),
            benchmark=raw.get("benchmark"),
            members=members,
        )


def load_universe(name_or_path: str | Path, universes_dir: str | Path = "data/universes") -> Universe:
    """Load a universe by YAML file path or by name from `data/universes/`."""
    p = Path(name_or_path)
    if p.exists():
        return Universe.from_yaml(p)
    candidate = Path(universes_dir) / f"{name_or_path}.yaml"
    if candidate.exists():
        return Universe.from_yaml(candidate)
    raise FileNotFoundError(f"Universe not found: {name_or_path!r} (checked {p} and {candidate})")
