"""Configuration schemas and YAML/dict loader for configuration-driven experiments."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field


class CostConfig(BaseModel):
    """Transaction cost assumptions per market or custom override."""

    market: Literal["CN", "HK", "AUTO", "CUSTOM"] = "AUTO"
    commission_rate: float | None = None
    min_commission: float | None = None
    stamp_duty_buy: float | None = None
    stamp_duty_sell: float | None = None
    transfer_fee_rate: float | None = None
    slippage_bps: float = 5.0
    cost_multiplier: float = 1.0


class ExecutionConfig(BaseModel):
    """Execution timing and market constraint rules."""

    execution_price: Literal["next_open", "next_close", "vwap_approx"] = "next_open"
    enforce_lot_size: bool = True
    enforce_price_limits: bool = True
    enforce_t_plus_1: bool = True
    enforce_suspensions: bool = True
    allow_short: bool = False
    use_vectorbt_fast: bool = False
    lot_size_overrides: dict[str, int] = Field(default_factory=dict)


class PortfolioConfig(BaseModel):
    """Portfolio construction and position sizing rules."""

    initial_cash: float = 1_000_000.0
    rebalance_freq: Literal["daily", "weekly", "monthly"] = "daily"
    rebalance_weekday: int = 0  # 0 = Monday (first trading day of week)
    sizing_method: Literal[
        "equal_weight", "inverse_vol", "signal_weight", "rank_weight", "raw_weights"
    ] = "equal_weight"
    top_n: int | None = None
    max_position_weight: float = 1.0
    cash_buffer: float = 0.0
    vol_lookback: int = 20
    target_vol: float | None = None  # Annualized volatility target, e.g. 0.15


class StrategyConfig(BaseModel):
    """Strategy selection and parameter dictionary."""

    name: str
    params: dict[str, Any] = Field(default_factory=dict)


class ValidationConfig(BaseModel):
    """Validation suite settings."""

    is_ratio: float = 0.7
    embargo_days: int = 5
    walk_forward_train_days: int = 252
    walk_forward_test_days: int = 63
    walk_forward_mode: Literal["rolling", "expanding"] = "rolling"
    walk_forward_metric: str = "sharpe"
    bootstrap_n_samples: int = 1000
    bootstrap_block_size: int = 10
    permutation_n_samples: int = 500
    cost_multipliers: list[float] = Field(default_factory=lambda: [0.0, 0.5, 1.0, 1.5, 2.0, 3.0])
    param_grid: dict[str, list[Any]] = Field(default_factory=dict)
    cscv_n_blocks: int = 8
    random_seed: int = 42


class ExperimentConfig(BaseModel):
    """Top-level configuration for a backtest, sweep, or validation experiment."""

    name: str = "unnamed_experiment"
    description: str = ""
    tags: list[str] = Field(default_factory=list)

    symbols: list[str] = Field(default_factory=list)
    universe: str | None = None
    benchmark: str | None = None
    start_date: str = "2020-01-01"
    end_date: str = "2026-12-31"
    price_field: Literal["adj", "raw"] = "adj"
    load_fundamentals: bool = False
    fundamental_fields: list[str] | None = None
    data_dir: str = "data"
    experiments_dir: str = "experiments"

    strategy: StrategyConfig
    portfolio: PortfolioConfig = Field(default_factory=PortfolioConfig)
    execution: ExecutionConfig = Field(default_factory=ExecutionConfig)
    costs: CostConfig = Field(default_factory=CostConfig)
    validation: ValidationConfig = Field(default_factory=ValidationConfig)

    save_experiment: bool = True
    generate_report: bool = True


def load_config(path: str | Path) -> ExperimentConfig:
    """Load an ExperimentConfig from a YAML file."""
    cfg_path = Path(path)
    with cfg_path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    return ExperimentConfig.model_validate(raw)


def save_config(config: ExperimentConfig, path: str | Path) -> Path:
    """Dump an ExperimentConfig to YAML."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        yaml.safe_dump(config.model_dump(mode="json"), f, sort_keys=False, allow_unicode=True)
    return out
