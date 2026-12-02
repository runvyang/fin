"""Performance, risk, trade, turnover, and benchmark-relative analytics."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from quantlab.backtest.engine import BacktestResult

TRADING_DAYS_PER_YEAR = 252


def drawdown_series(equity: pd.Series) -> pd.Series:
    """Compute underwater drawdown series (values <= 0.0)."""
    eq = equity.astype(float)
    running_max = eq.cummax().replace(0.0, np.nan)
    dd = (eq / running_max) - 1.0
    return dd.fillna(0.0).rename("drawdown")


def drawdown_durations(equity: pd.Series) -> tuple[int, float]:
    """Return (max_duration_bars, avg_duration_bars) spent below prior equity peaks."""
    dd = drawdown_series(equity)
    in_dd = dd < -1e-12
    durations: list[int] = []
    current = 0
    for flag in in_dd.to_numpy():
        if flag:
            current += 1
        elif current > 0:
            durations.append(current)
            current = 0
    if current > 0:
        durations.append(current)
    if not durations:
        return 0, 0.0
    return int(max(durations)), float(np.mean(durations))


def compute_return_metrics(
    returns: pd.Series,
    equity: pd.Series | None = None,
    *,
    risk_free_rate: float = 0.0,
    periods_per_year: int = TRADING_DAYS_PER_YEAR,
) -> dict[str, float]:
    """Compute core return & risk metrics from a daily return series."""
    ret = returns.dropna().astype(float)
    n = len(ret)
    if n == 0:
        return {
            "total_return": 0.0,
            "cagr": 0.0,
            "annual_volatility": 0.0,
            "sharpe": 0.0,
            "sortino": 0.0,
            "max_drawdown": 0.0,
            "max_dd_duration": 0.0,
            "avg_dd_duration": 0.0,
            "calmar": 0.0,
        }

    if equity is None:
        eq = (1.0 + ret).cumprod()
    else:
        eq = equity.astype(float)

    total_return = float(eq.iloc[-1] / eq.iloc[0] - 1.0) if float(eq.iloc[0]) > 0 else 0.0

    # Annualization horizon
    if isinstance(eq.index, pd.DatetimeIndex) and len(eq.index) >= 2:
        cal_days = max(1, (eq.index[-1] - eq.index[0]).days)
        years = cal_days / 365.25
    else:
        years = max(1, n) / float(periods_per_year)

    if years > 0 and (1.0 + total_return) > 0:
        cagr = float((1.0 + total_return) ** (1.0 / years) - 1.0)
    else:
        cagr = -1.0 if total_return <= -1.0 else 0.0

    rf_daily = risk_free_rate / periods_per_year
    excess = ret - rf_daily
    std_daily = float(ret.std(ddof=1)) if n > 1 else 0.0
    annual_vol = std_daily * np.sqrt(periods_per_year)

    sharpe = float((excess.mean() / std_daily) * np.sqrt(periods_per_year)) if std_daily > 1e-12 else 0.0

    # Sortino: RMS of negative excess returns across all periods (standard downside deviation)
    downside = np.minimum(excess.to_numpy(dtype=float), 0.0)
    downside_dev = float(np.sqrt(np.mean(downside**2)))
    sortino = float((excess.mean() / downside_dev) * np.sqrt(periods_per_year)) if downside_dev > 1e-12 else 0.0

    dd = drawdown_series(eq)
    max_dd = float(dd.min())
    max_dd_dur, avg_dd_dur = drawdown_durations(eq)
    calmar = float(cagr / abs(max_dd)) if abs(max_dd) > 1e-12 else 0.0

    return {
        "total_return": total_return,
        "cagr": cagr,
        "annual_volatility": float(annual_vol),
        "sharpe": sharpe,
        "sortino": sortino,
        "max_drawdown": max_dd,
        "max_dd_duration": float(max_dd_dur),
        "avg_dd_duration": float(avg_dd_dur),
        "calmar": calmar,
    }


def compute_benchmark_metrics(
    returns: pd.Series,
    benchmark_returns: pd.Series,
    *,
    risk_free_rate: float = 0.0,
    periods_per_year: int = TRADING_DAYS_PER_YEAR,
) -> dict[str, float]:
    """Compute benchmark-relative performance metrics (Alpha, Beta, IR, TE, Capture)."""
    aligned = pd.concat(
        [returns.rename("strat"), benchmark_returns.rename("bm")], axis=1
    ).dropna()
    if len(aligned) < 2:
        return {}

    s = aligned["strat"]
    b = aligned["bm"]

    bm_eq = (1.0 + b).cumprod()
    s_eq = (1.0 + s).cumprod()
    bm_total = float(bm_eq.iloc[-1] - 1.0)
    s_total = float(s_eq.iloc[-1] - 1.0)

    if isinstance(aligned.index, pd.DatetimeIndex):
        years = max(1, (aligned.index[-1] - aligned.index[0]).days) / 365.25
    else:
        years = len(aligned) / float(periods_per_year)

    bm_cagr = float((1.0 + bm_total) ** (1.0 / years) - 1.0) if (1.0 + bm_total) > 0 else 0.0
    s_cagr = float((1.0 + s_total) ** (1.0 / years) - 1.0) if (1.0 + s_total) > 0 else 0.0

    active = s - b
    te = float(active.std(ddof=1) * np.sqrt(periods_per_year))
    ir = float((active.mean() / active.std(ddof=1)) * np.sqrt(periods_per_year)) if active.std(ddof=1) > 1e-12 else 0.0

    b_var = float(b.var(ddof=1))
    beta = float(np.cov(s, b, ddof=1)[0, 1] / b_var) if b_var > 1e-12 else 0.0
    rf_daily = risk_free_rate / periods_per_year
    alpha_daily = (s.mean() - rf_daily) - beta * (b.mean() - rf_daily)
    alpha_ann = float(alpha_daily * periods_per_year)

    # Up / Down capture ratios
    up_mask = b > 0
    down_mask = b < 0
    up_capture = float(s[up_mask].mean() / b[up_mask].mean()) if up_mask.any() and abs(b[up_mask].mean()) > 1e-12 else 0.0
    down_capture = (
        float(s[down_mask].mean() / b[down_mask].mean()) if down_mask.any() and abs(b[down_mask].mean()) > 1e-12 else 0.0
    )

    return {
        "benchmark_total_return": bm_total,
        "benchmark_cagr": bm_cagr,
        "excess_return": s_total - bm_total,
        "excess_cagr": s_cagr - bm_cagr,
        "alpha": alpha_ann,
        "beta": beta,
        "tracking_error": te,
        "information_ratio": ir,
        "up_capture": up_capture,
        "down_capture": down_capture,
    }


def compute_metrics(
    result: BacktestResult,
    *,
    risk_free_rate: float = 0.0,
    periods_per_year: int = TRADING_DAYS_PER_YEAR,
) -> dict[str, float]:
    """Compute the complete set of portfolio, trade, exposure, and benchmark metrics."""
    m = compute_return_metrics(
        result.returns,
        result.equity,
        risk_free_rate=risk_free_rate,
        periods_per_year=periods_per_year,
    )

    # Trade metrics from closed round-trip trades
    trades = result.trades
    if trades is not None and not trades.empty:
        pnl = trades["net_pnl"].astype(float)
        wins = pnl[pnl > 0]
        losses = pnl[pnl < 0]
        win_rate = float((pnl > 0).mean())
        gross_profit = float(wins.sum())
        gross_loss = float(abs(losses.sum()))
        profit_factor = float(gross_profit / gross_loss) if gross_loss > 1e-12 else (float("inf") if gross_profit > 0 else 0.0)
        avg_win = float(wins.mean()) if len(wins) > 0 else 0.0
        avg_loss = float(abs(losses.mean())) if len(losses) > 0 else 0.0
        payoff_ratio = float(avg_win / avg_loss) if avg_loss > 1e-12 else 0.0
        avg_trade_ret = float(trades["return_pct"].mean())
        avg_holding_days = float(trades["holding_days"].mean())
        closed_count = float(len(trades))
    else:
        win_rate = 0.0
        profit_factor = 0.0
        payoff_ratio = 0.0
        avg_trade_ret = 0.0
        avg_holding_days = 0.0
        closed_count = 0.0

    # Turnover & exposure
    avg_equity = float(result.equity.mean()) if len(result.equity) > 0 else 1.0
    if isinstance(result.equity.index, pd.DatetimeIndex) and len(result.equity.index) >= 2:
        years = max(1, (result.equity.index[-1] - result.equity.index[0]).days) / 365.25
    else:
        years = max(1, len(result.equity)) / float(periods_per_year)

    if result.orders is not None and not result.orders.empty and avg_equity > 0 and years > 0:
        traded_gross = float(result.orders["gross_value"].abs().sum())
        # One-way annualized turnover: half of total buys+sells divided by average equity per year
        annual_turnover = (0.5 * traded_gross / avg_equity) / years
        total_commission = (
            float(result.orders["commission"].sum()) if "commission" in result.orders.columns else 0.0
        )
        total_stamp_duty = (
            float(result.orders["stamp_duty"].sum()) if "stamp_duty" in result.orders.columns else 0.0
        )
        total_transfer_fee = (
            float(result.orders["transfer_fee"].sum()) if "transfer_fee" in result.orders.columns else 0.0
        )
        total_fees = float(result.orders["total_fee"].sum())
        total_slippage = float(result.orders["slippage_cost"].sum())
        order_count = float(len(result.orders))
    else:
        annual_turnover = 0.0
        total_commission = 0.0
        total_stamp_duty = 0.0
        total_transfer_fee = 0.0
        total_fees = 0.0
        total_slippage = 0.0
        order_count = 0.0

    total_costs = total_fees + total_slippage
    init_eq = float(result.equity.iloc[0]) if len(result.equity) > 0 and float(result.equity.iloc[0]) > 0 else 1.0
    cost_drag_pct = total_costs / init_eq

    gross_exp = result.weights.abs().sum(axis=1)
    avg_exposure = float(gross_exp.mean()) if len(gross_exp) > 0 else 0.0
    time_in_market = float((gross_exp > 0.01).mean()) if len(gross_exp) > 0 else 0.0

    m.update(
        {
            "win_rate": win_rate,
            "profit_factor": min(profit_factor, 999.0) if np.isinf(profit_factor) else profit_factor,
            "payoff_ratio": payoff_ratio,
            "avg_trade_return": avg_trade_ret,
            "avg_holding_days": avg_holding_days,
            "closed_trades": closed_count,
            "order_count": order_count,
            "annual_turnover": float(annual_turnover),
            "avg_exposure": avg_exposure,
            "time_in_market": time_in_market,
            "total_commission": total_commission,
            "total_stamp_duty": total_stamp_duty,
            "total_transfer_fee": total_transfer_fee,
            "total_fees": total_fees,
            "total_slippage": total_slippage,
            "total_costs": total_costs,
            "cost_drag_pct": cost_drag_pct,
        }
    )

    if result.benchmark_returns is not None and not result.benchmark_returns.empty:
        m.update(
            compute_benchmark_metrics(
                result.returns,
                result.benchmark_returns,
                risk_free_rate=risk_free_rate,
                periods_per_year=periods_per_year,
            )
        )

    return m


def monthly_returns_table(returns: pd.Series) -> pd.DataFrame:
    """Build a Year x Month (Jan..Dec + Annual) compounded return matrix."""
    if returns.empty:
        return pd.DataFrame()
    ret = returns.copy()
    ret.index = pd.to_datetime(ret.index)
    monthly = (1.0 + ret).resample("ME").prod() - 1.0
    df = pd.DataFrame({"year": monthly.index.year, "month": monthly.index.month, "ret": monthly.values})
    piv = df.pivot(index="year", columns="month", values="ret")
    month_names = {
        1: "Jan", 2: "Feb", 3: "Mar", 4: "Apr", 5: "May", 6: "Jun",
        7: "Jul", 8: "Aug", 9: "Sep", 10: "Oct", 11: "Nov", 12: "Dec",
    }
    piv = piv.reindex(columns=range(1, 13)).rename(columns=month_names)
    annual = (1.0 + ret).resample("YE").prod() - 1.0
    annual.index = annual.index.year
    piv["Annual"] = annual.reindex(piv.index)
    return piv


def rolling_metrics(
    returns: pd.Series,
    benchmark_returns: pd.Series | None = None,
    window: int = 63,
    periods_per_year: int = TRADING_DAYS_PER_YEAR,
) -> pd.DataFrame:
    """Calculate rolling Sharpe, annualized return, volatility, and drawdown."""
    ret = returns.astype(float)
    roll_mean = ret.rolling(window, min_periods=window).mean()
    roll_std = ret.rolling(window, min_periods=window).std(ddof=1)
    roll_sharpe = (roll_mean / roll_std.replace(0.0, np.nan)) * np.sqrt(periods_per_year)
    roll_vol = roll_std * np.sqrt(periods_per_year)
    roll_ret = (1.0 + ret).rolling(window, min_periods=window).apply(lambda x: float(np.prod(x) - 1.0), raw=True)

    eq = (1.0 + ret).cumprod()
    roll_peak = eq.rolling(window, min_periods=1).max()
    roll_dd = (eq / roll_peak) - 1.0

    out = pd.DataFrame(
        {
            "rolling_sharpe": roll_sharpe,
            "rolling_return": roll_ret,
            "rolling_vol": roll_vol,
            "rolling_drawdown": roll_dd,
        },
        index=ret.index,
    )
    if benchmark_returns is not None:
        bm = benchmark_returns.reindex(ret.index).fillna(0.0)
        bm_roll = (1.0 + bm).rolling(window, min_periods=window).apply(lambda x: float(np.prod(x) - 1.0), raw=True)
        out["rolling_excess_return"] = out["rolling_return"] - bm_roll
    return out


def format_metrics_summary(metrics: dict[str, Any]) -> str:
    """Format metrics dictionary into a readable plain-text summary table."""
    pct_keys = {
        "total_return", "cagr", "annual_volatility", "max_drawdown", "win_rate",
        "avg_trade_return", "avg_exposure", "time_in_market", "benchmark_total_return",
        "benchmark_cagr", "excess_return", "excess_cagr", "alpha", "tracking_error",
        "cost_drag_pct",
    }
    lines: list[str] = []
    for k, v in metrics.items():
        if isinstance(v, (int, float)):
            if k in pct_keys:
                lines.append(f"{k:<26s}: {v:>10.2%}")
            elif k in ("closed_trades", "order_count", "max_dd_duration"):
                lines.append(f"{k:<26s}: {v:>10.0f}")
            elif k in (
                "total_commission",
                "total_stamp_duty",
                "total_transfer_fee",
                "total_fees",
                "total_slippage",
                "total_costs",
            ):
                lines.append(f"{k:<26s}: {v:>10,.2f}")
            else:
                lines.append(f"{k:<26s}: {v:>10.3f}")
        else:
            lines.append(f"{k:<26s}: {v}")
    return "\n".join(lines)
