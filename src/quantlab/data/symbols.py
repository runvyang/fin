"""Canonical symbol representation and market rule metadata for A-share and HK equities."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

MarketCode = Literal["CN", "HK"]
AssetType = Literal["stock", "index", "etf"]

# Well-known indices so they are never confused with individual stocks.
KNOWN_INDICES: dict[str, dict[str, str]] = {
    "000300.SH": {
        "name": "CSI 300",
        "market": "CN",
        "ak_code": "sh000300",
        "bs_code": "sh.000300",
        "yf_code": "000300.SS",
    },
    "000905.SH": {
        "name": "CSI 500",
        "market": "CN",
        "ak_code": "sh000905",
        "bs_code": "sh.000905",
        "yf_code": "000905.SS",
    },
    "000001.SH": {
        "name": "SSE Composite",
        "market": "CN",
        "ak_code": "sh000001",
        "bs_code": "sh.000001",
        "yf_code": "000001.SS",
    },
    "399001.SZ": {
        "name": "SZSE Component",
        "market": "CN",
        "ak_code": "sz399001",
        "bs_code": "sz.399001",
        "yf_code": "399001.SZ",
    },
    "399006.SZ": {
        "name": "ChiNext Index",
        "market": "CN",
        "ak_code": "sz399006",
        "bs_code": "sz.399006",
        "yf_code": "399006.SZ",
    },
    "HSI.HK": {
        "name": "Hang Seng Index",
        "market": "HK",
        "ak_code": "HSI",
        "bs_code": "",
        "yf_code": "^HSI",
    },
    "HSCEI.HK": {
        "name": "Hang Seng China Enterprises",
        "market": "HK",
        "ak_code": "HSCEI",
        "bs_code": "",
        "yf_code": "^HSCE",
    },
    "HSTECH.HK": {
        "name": "Hang Seng TECH Index",
        "market": "HK",
        "ak_code": "HSTECH",
        "bs_code": "",
        "yf_code": "HSTECH.HK",
    },
}

# Common HK board lot sizes (can be overridden in config or metadata)
DEFAULT_HK_LOT_SIZES: dict[str, int] = {
    "0700.HK": 100,   # Tencent
    "9988.HK": 100,   # Alibaba
    "3690.HK": 100,   # Meituan
    "0005.HK": 400,   # HSBC
    "0941.HK": 500,   # China Mobile
    "1299.HK": 200,   # AIA
    "0388.HK": 100,   # HKEX
    "1810.HK": 200,   # Xiaomi
    "9618.HK": 50,    # JD.com
    "9999.HK": 100,   # NetEase
    "2318.HK": 500,   # Ping An
    "0939.HK": 1000,  # CCB
    "1398.HK": 1000,  # ICBC
    "3988.HK": 1000,  # Bank of China
}


@dataclass(frozen=True)
class SymbolInfo:
    """Canonical instrument metadata."""

    symbol: str
    code: str
    exchange: str
    market: MarketCode
    currency: str
    asset_type: AssetType
    lot_size: int
    price_limit: float | None
    t_plus_1: bool

    @property
    def akshare_code(self) -> str:
        if self.symbol in KNOWN_INDICES:
            return KNOWN_INDICES[self.symbol]["ak_code"]
        if self.market == "HK":
            return self.code.zfill(5)
        return self.code.zfill(6)

    @property
    def baostock_code(self) -> str:
        if self.symbol in KNOWN_INDICES:
            return KNOWN_INDICES[self.symbol]["bs_code"]
        if self.market == "CN":
            prefix = self.exchange.lower()
            return f"{prefix}.{self.code.zfill(6)}"
        return ""

    @property
    def yfinance_code(self) -> str:
        if self.symbol in KNOWN_INDICES:
            return KNOWN_INDICES[self.symbol]["yf_code"]
        if self.market == "HK":
            return f"{self.code.zfill(4)}.HK"
        if self.exchange == "SH":
            return f"{self.code.zfill(6)}.SS"
        if self.exchange == "SZ":
            return f"{self.code.zfill(6)}.SZ"
        return f"{self.code.zfill(6)}.BJ"


def normalize_symbol(raw_symbol: str, is_index: bool = False) -> str:
    """Normalize diverse ticker strings into canonical form (e.g. 600519.SH, 0700.HK, HSI.HK)."""
    s = raw_symbol.strip().upper()
    if s in KNOWN_INDICES:
        return s

    # Common index aliases
    alias_map = {
        "^HSI": "HSI.HK",
        "HSI": "HSI.HK",
        "^HSCE": "HSCEI.HK",
        "HSCEI": "HSCEI.HK",
        "HSTECH": "HSTECH.HK",
        "SH000300": "000300.SH",
        "SH.000300": "000300.SH",
        "000300.SS": "000300.SH",
        "SH000905": "000905.SH",
        "SH.000905": "000905.SH",
        "SH000001": "000001.SH",
        "000001.SS": "000001.SH",
        "SZ399001": "399001.SZ",
        "SZ399006": "399006.SZ",
    }
    if s in alias_map:
        return alias_map[s]

    # Baostock format: sh.600519 / sz.000001
    if s.startswith(("SH.", "SZ.", "BJ.")):
        exch, code = s.split(".", 1)
        return f"{code.zfill(6)}.{exch}"

    # Prefix format: SH600519 / SZ000001
    if s.startswith(("SH", "SZ", "BJ")) and len(s) == 8 and s[2:].isdigit():
        return f"{s[2:]}.{s[:2]}"

    # Suffix format: 600519.SS, 600519.SH, 00700.HK, 0700.HK
    if "." in s:
        code, exch = s.rsplit(".", 1)
        if exch == "SS":
            exch = "SH"
        if exch == "HK":
            if code.isdigit():
                code_int = int(code)
                norm_code = f"{code_int:04d}" if code_int < 10000 else str(code_int)
                return f"{norm_code}.HK"
            return f"{code}.HK"
        if exch in ("SH", "SZ", "BJ") and code.isdigit():
            return f"{code.zfill(6)}.{exch}"
        return f"{code}.{exch}"

    # Bare numeric codes
    if s.isdigit():
        if len(s) <= 5:
            code_int = int(s)
            norm_code = f"{code_int:04d}" if code_int < 10000 else str(code_int)
            return f"{norm_code}.HK"
        if len(s) == 6:
            if is_index and s.startswith("000"):
                return f"{s}.SH"
            if s.startswith(("6", "9")):
                return f"{s}.SH"
            if s.startswith(("0", "2", "3")):
                return f"{s}.SZ"
            if s.startswith(("4", "8")):
                return f"{s}.BJ"
    raise ValueError(f"Unrecognized symbol format: {raw_symbol!r}")


def get_symbol_info(
    raw_symbol: str,
    *,
    is_index: bool = False,
    is_st: bool = False,
    lot_size_override: int | None = None,
) -> SymbolInfo:
    """Resolve symbol metadata including market, lot size, price limit, and T+1 rule."""
    sym = normalize_symbol(raw_symbol, is_index=is_index)

    if sym in KNOWN_INDICES or is_index:
        code, exch = sym.rsplit(".", 1)
        market: MarketCode = "HK" if exch == "HK" else "CN"
        return SymbolInfo(
            symbol=sym,
            code=code,
            exchange=exch,
            market=market,
            currency="HKD" if market == "HK" else "CNY",
            asset_type="index",
            lot_size=1,
            price_limit=None,
            t_plus_1=False,
        )

    code, exch = sym.rsplit(".", 1)
    if exch == "HK":
        lot = lot_size_override or DEFAULT_HK_LOT_SIZES.get(sym, 100)
        return SymbolInfo(
            symbol=sym,
            code=code,
            exchange="HK",
            market="HK",
            currency="HKD",
            asset_type="stock",
            lot_size=lot,
            price_limit=None,
            t_plus_1=False,
        )

    if exch in ("SH", "SZ", "BJ"):
        if is_st:
            limit: float | None = 0.05
        elif exch == "BJ":
            limit = 0.30
        elif code.startswith(("300", "301", "688", "689")):
            limit = 0.20
        else:
            limit = 0.10

        lot = lot_size_override or 100
        return SymbolInfo(
            symbol=sym,
            code=code,
            exchange=exch,
            market="CN",
            currency="CNY",
            asset_type="stock",
            lot_size=lot,
            price_limit=limit,
            t_plus_1=True,
        )

    raise ValueError(f"Unsupported exchange {exch!r} for symbol {sym!r}")
