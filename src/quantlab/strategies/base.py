"""Unified strategy interface supporting Python functions, classes, notebooks, and YAML configs."""

from __future__ import annotations

import hashlib
import importlib
import inspect
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal

import pandas as pd

SignalType = Literal["position", "score", "weight"]


@dataclass
class StrategyData:
    """Engine-independent market data container passed to strategies.

    All DataFrames are indexed by trading `date` (DatetimeIndex) with columns as canonical
    symbols (e.g. `600519.SH`, `0700.HK`). Prices in `open/high/low/close` reflect the
    configured price field (default: backward-adjusted for accurate return & signal math),
    while `raw_*` retains unadjusted prices.
    """

    open: pd.DataFrame
    high: pd.DataFrame
    low: pd.DataFrame
    close: pd.DataFrame
    volume: pd.DataFrame
    raw_open: pd.DataFrame
    raw_high: pd.DataFrame
    raw_low: pd.DataFrame
    raw_close: pd.DataFrame
    adj_factor: pd.DataFrame
    is_suspended: pd.DataFrame
    universe_mask: pd.DataFrame | None = None
    benchmark: pd.Series | None = None
    fundamentals: dict[str, pd.DataFrame] = field(default_factory=dict)

    @property
    def dates(self) -> pd.DatetimeIndex:
        return self.close.index

    @property
    def symbols(self) -> list[str]:
        return list(self.close.columns)

    def slice_dates(self, start: pd.Timestamp | str | None, end: pd.Timestamp | str | None) -> StrategyData:
        """Return a chronological slice without leaking future observations."""
        s = pd.Timestamp(start) if start is not None else self.dates.min()
        e = pd.Timestamp(end) if end is not None else self.dates.max()
        mask = (self.dates >= s) & (self.dates <= e)

        def _sl(df: pd.DataFrame | None) -> pd.DataFrame | None:
            return None if df is None else df.loc[mask].copy()

        bm = None
        if self.benchmark is not None:
            bm = self.benchmark.loc[(self.benchmark.index >= s) & (self.benchmark.index <= e)].copy()

        funds = {
            k: v.loc[(v.index >= s) & (v.index <= e)].copy() for k, v in self.fundamentals.items()
        }

        return StrategyData(
            open=self.open.loc[mask].copy(),
            high=self.high.loc[mask].copy(),
            low=self.low.loc[mask].copy(),
            close=self.close.loc[mask].copy(),
            volume=self.volume.loc[mask].copy(),
            raw_open=self.raw_open.loc[mask].copy(),
            raw_high=self.raw_high.loc[mask].copy(),
            raw_low=self.raw_low.loc[mask].copy(),
            raw_close=self.raw_close.loc[mask].copy(),
            adj_factor=self.adj_factor.loc[mask].copy(),
            is_suspended=self.is_suspended.loc[mask].copy(),
            universe_mask=_sl(self.universe_mask),
            benchmark=bm,
            fundamentals=funds,
        )


@dataclass
class StrategyOutput:
    """Standardized strategy signal output evaluated at end-of-day t.

    IMPORTANT: Signals computed on day t's data are executed on day t+1 by the
    BacktestEngine (next-session execution). Strategies must NEVER look ahead to t+1.
    """

    signals: pd.DataFrame
    signal_type: SignalType = "position"
    metadata: dict[str, Any] = field(default_factory=dict)


class BaseStrategy(ABC):
    """Abstract base class for class-based strategies (with state, parameters, rules)."""

    name: str = "base_strategy"
    default_params: dict[str, Any] = {}

    def __init__(self, **params: Any) -> None:
        merged = dict(self.default_params)
        merged.update(params)
        self.params: dict[str, Any] = merged
        self.validate_params()

    def validate_params(self) -> None:
        """Override to validate parameter invariants."""

    @abstractmethod
    def generate_signals(self, data: StrategyData) -> StrategyOutput:
        """Compute end-of-day signals/scores/weights for every date and symbol."""

    def with_params(self, **overrides: Any) -> BaseStrategy:
        """Create a fresh strategy instance with updated parameters."""
        new_params = dict(self.params)
        new_params.update(overrides)
        return self.__class__(**new_params)

    def code_fingerprint(self) -> str:
        """Hash strategy source code for experiment reproducibility."""
        try:
            src = inspect.getsource(self.__class__)
        except (OSError, TypeError):
            src = f"{self.__class__.__module__}.{self.__class__.__qualname__}"
        return hashlib.sha256(src.encode("utf-8")).hexdigest()[:16]


class FunctionStrategy(BaseStrategy):
    """Wraps a plain Python function into the unified BaseStrategy interface."""

    def __init__(
        self,
        fn: Callable[..., pd.DataFrame | StrategyOutput],
        *,
        name: str | None = None,
        signal_type: SignalType = "position",
        default_params: dict[str, Any] | None = None,
        **params: Any,
    ) -> None:
        self._fn = fn
        self.name = name or getattr(fn, "__name__", "function_strategy")
        self._signal_type: SignalType = signal_type
        self.default_params = dict(default_params or {})
        super().__init__(**params)

    def generate_signals(self, data: StrategyData) -> StrategyOutput:
        res = self._fn(data, **self.params)
        if isinstance(res, StrategyOutput):
            return res
        if isinstance(res, pd.Series):
            res = res.to_frame(name=data.symbols[0])
        if not isinstance(res, pd.DataFrame):
            raise TypeError(
                f"Strategy function {self.name!r} must return DataFrame, Series, or StrategyOutput; got {type(res)}"
            )
        aligned = res.reindex(index=data.dates, columns=data.symbols)
        return StrategyOutput(signals=aligned, signal_type=self._signal_type)

    def with_params(self, **overrides: Any) -> FunctionStrategy:
        new_params = dict(self.params)
        new_params.update(overrides)
        return FunctionStrategy(
            self._fn,
            name=self.name,
            signal_type=self._signal_type,
            default_params=self.default_params,
            **new_params,
        )

    def code_fingerprint(self) -> str:
        try:
            src = inspect.getsource(self._fn)
        except (OSError, TypeError):
            src = f"{self._fn.__module__}.{self._fn.__qualname__}"
        return hashlib.sha256(src.encode("utf-8")).hexdigest()[:16]


# Global strategy registry
_STRATEGY_REGISTRY: dict[str, Callable[..., BaseStrategy]] = {}


def register_strategy(name: str, factory: Callable[..., BaseStrategy]) -> None:
    """Register a strategy class or factory under a canonical name."""
    _STRATEGY_REGISTRY[name] = factory


def strategy(
    name: str | None = None,
    *,
    signal_type: SignalType = "position",
    default_params: dict[str, Any] | None = None,
) -> Callable[[Any], Any]:
    """Decorator to register either a BaseStrategy subclass or a plain Python function."""

    def decorator(obj: Any) -> Any:
        reg_name = name or getattr(obj, "name", None) or obj.__name__
        if isinstance(obj, type) and issubclass(obj, BaseStrategy):
            obj.name = reg_name
            register_strategy(reg_name, obj)
            return obj

        if callable(obj):
            # Extract default parameter values from function signature if not supplied
            inferred_defaults: dict[str, Any] = {}
            sig = inspect.signature(obj)
            for idx, (pname, param) in enumerate(sig.parameters.items()):
                if idx == 0:
                    continue  # skip `data` parameter
                if param.default is not inspect.Parameter.empty:
                    inferred_defaults[pname] = param.default
            if default_params:
                inferred_defaults.update(default_params)

            def factory(**params: Any) -> FunctionStrategy:
                return FunctionStrategy(
                    obj,
                    name=reg_name,
                    signal_type=signal_type,
                    default_params=inferred_defaults,
                    **params,
                )

            register_strategy(reg_name, factory)
            # Attach helper so users in notebooks can also call `fn.as_strategy(**params)`
            obj.as_strategy = factory  # type: ignore[attr-defined]
            return obj

        raise TypeError(f"@strategy decorator expects a BaseStrategy subclass or callable, got {type(obj)}")

    return decorator


def get_strategy(name_or_path: str, **params: Any) -> BaseStrategy:
    """Instantiate a registered strategy by name or dynamically from `module.path:attr`."""
    # Ensure built-in examples are registered
    import quantlab.strategies.examples  # noqa: F401

    if name_or_path in _STRATEGY_REGISTRY:
        return _STRATEGY_REGISTRY[name_or_path](**params)

    if ":" in name_or_path:
        mod_path, attr = name_or_path.split(":", 1)
        mod = importlib.import_module(mod_path)
        obj = getattr(mod, attr)
        if isinstance(obj, type) and issubclass(obj, BaseStrategy):
            return obj(**params)
        if callable(obj):
            if hasattr(obj, "as_strategy"):
                return obj.as_strategy(**params)
            return FunctionStrategy(obj, **params)

    available = sorted(_STRATEGY_REGISTRY.keys())
    raise KeyError(f"Unknown strategy {name_or_path!r}. Available: {available}")


def list_strategies() -> list[str]:
    """List all registered strategy names."""
    import quantlab.strategies.examples  # noqa: F401

    return sorted(_STRATEGY_REGISTRY.keys())
