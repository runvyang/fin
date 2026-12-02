"""Statistical significance, block bootstrap, PSR, Deflated Sharpe Ratio (DSR), CSCV PBO, and multiple testing."""

from __future__ import annotations

import itertools
import math
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from quantlab.analytics.metrics import TRADING_DAYS_PER_YEAR, compute_return_metrics

EULER_MASCHERONI = 0.5772156649015329


def newey_west_tstat(returns: pd.Series, max_lags: int | None = None) -> dict[str, float]:
    """Autocorrelation-robust (Newey-West HAC) t-statistic and two-sided p-value for mean return."""
    r = returns.dropna().to_numpy(dtype=float)
    n = len(r)
    if n < 5:
        return {"mean_daily": 0.0, "t_stat": 0.0, "p_value": 1.0, "lags": 0.0}

    mean_r = float(np.mean(r))
    u = r - mean_r
    lags = max_lags if max_lags is not None else max(1, int(np.floor(4.0 * (n / 100.0) ** (2.0 / 9.0))))
    lags = min(lags, n - 2)

    gamma0 = float(np.dot(u, u) / n)
    var_nw = gamma0
    for lag in range(1, lags + 1):
        weight = 1.0 - lag / (lags + 1.0)
        gamma_l = float(np.dot(u[lag:], u[:-lag]) / n)
        var_nw += 2.0 * weight * gamma_l

    se = math.sqrt(max(var_nw, 1e-18) / n)
    t_stat = mean_r / se if se > 1e-12 else 0.0
    p_val = float(2.0 * (1.0 - stats.t.cdf(abs(t_stat), df=n - 1)))
    return {
        "mean_daily": mean_r,
        "t_stat": float(t_stat),
        "p_value": p_val,
        "lags": float(lags),
    }


def block_bootstrap_metrics(
    returns: pd.Series,
    *,
    n_samples: int = 1000,
    block_size: int = 10,
    seed: int = 42,
    periods_per_year: int = TRADING_DAYS_PER_YEAR,
) -> dict[str, Any]:
    """Circular block bootstrap confidence intervals for Sharpe, CAGR, and Max Drawdown.

    Circular block resampling preserves short-range autocorrelation and volatility clustering
    in financial return series.
    """
    r = returns.dropna().to_numpy(dtype=float)
    n = len(r)
    if n < 20:
        return {"error": "Insufficient observations for bootstrap"}

    blk = max(1, min(block_size, n // 2))
    rng = np.random.default_rng(seed)
    n_blocks = math.ceil(n / blk)

    sharpes = np.empty(n_samples, dtype=float)
    cagrs = np.empty(n_samples, dtype=float)
    max_dds = np.empty(n_samples, dtype=float)
    years = n / float(periods_per_year)

    for b in range(n_samples):
        starts = rng.integers(0, n, size=n_blocks)
        idx = np.concatenate([(np.arange(s, s + blk) % n) for s in starts])[:n]
        sample = r[idx]

        std = float(np.std(sample, ddof=1))
        sharpes[b] = (float(np.mean(sample)) / std) * math.sqrt(periods_per_year) if std > 1e-12 else 0.0

        eq = np.cumprod(1.0 + sample)
        tot = float(eq[-1] - 1.0)
        cagrs[b] = (1.0 + tot) ** (1.0 / years) - 1.0 if (1.0 + tot) > 0 else -1.0
        peaks = np.maximum.accumulate(eq)
        max_dds[b] = float(np.min(eq / peaks - 1.0))

    obs = compute_return_metrics(returns, periods_per_year=periods_per_year)

    def _ci(arr: np.ndarray) -> dict[str, float]:
        return {
            "mean": float(np.mean(arr)),
            "std": float(np.std(arr, ddof=1)),
            "p05": float(np.percentile(arr, 5)),
            "p50": float(np.percentile(arr, 50)),
            "p95": float(np.percentile(arr, 95)),
            "ci95_low": float(np.percentile(arr, 2.5)),
            "ci95_high": float(np.percentile(arr, 97.5)),
        }

    return {
        "n_samples": n_samples,
        "block_size": blk,
        "observed": {
            "sharpe": obs["sharpe"],
            "cagr": obs["cagr"],
            "max_drawdown": obs["max_drawdown"],
        },
        "sharpe": _ci(sharpes),
        "cagr": _ci(cagrs),
        "max_drawdown": _ci(max_dds),
        "prob_positive_sharpe": float(np.mean(sharpes > 0.0)),
    }


def permutation_test_returns(
    returns: pd.Series,
    *,
    n_samples: int = 500,
    block_size: int = 5,
    seed: int = 42,
    periods_per_year: int = TRADING_DAYS_PER_YEAR,
) -> dict[str, float]:
    """Block sign-flip Monte Carlo test of H0: E[r] <= 0 preserving volatility clustering."""
    r = returns.dropna().to_numpy(dtype=float)
    n = len(r)
    if n < 20:
        return {"observed_sharpe": 0.0, "p_value": 1.0, "n_samples": float(n_samples)}

    obs_std = float(np.std(r, ddof=1))
    obs_sharpe = (float(np.mean(r)) / obs_std) * math.sqrt(periods_per_year) if obs_std > 1e-12 else 0.0

    blk = max(1, min(block_size, n // 4))
    n_blocks = math.ceil(n / blk)
    rng = np.random.default_rng(seed)

    null_sharpes = np.empty(n_samples, dtype=float)
    for i in range(n_samples):
        signs = rng.choice([-1.0, 1.0], size=n_blocks)
        mask = np.repeat(signs, blk)[:n]
        sim = r * mask
        s_std = float(np.std(sim, ddof=1))
        null_sharpes[i] = (float(np.mean(sim)) / s_std) * math.sqrt(periods_per_year) if s_std > 1e-12 else 0.0

    # One-sided p-value with +1 continuity correction
    p_value = float((np.sum(null_sharpes >= obs_sharpe) + 1.0) / (n_samples + 1.0))
    return {
        "observed_sharpe": float(obs_sharpe),
        "null_mean_sharpe": float(np.mean(null_sharpes)),
        "null_p95_sharpe": float(np.percentile(null_sharpes, 95)),
        "p_value": p_value,
        "n_samples": float(n_samples),
    }


def probabilistic_sharpe_ratio(
    returns: pd.Series,
    *,
    benchmark_sharpe: float = 0.0,
    periods_per_year: int = TRADING_DAYS_PER_YEAR,
) -> dict[str, float]:
    """Probabilistic Sharpe Ratio (Bailey & López de Prado, 2012).

    Computes P(SR_true > benchmark_sharpe) adjusting for non-normal skewness and kurtosis.
    `benchmark_sharpe` is specified on an annualized basis and converted internally to per-period.
    """
    r = returns.dropna().to_numpy(dtype=float)
    n = len(r)
    if n < 5:
        return {"psr": 0.5, "sharpe_annual": 0.0, "skewness": 0.0, "kurtosis": 3.0}

    std = float(np.std(r, ddof=1))
    if std <= 1e-12:
        return {"psr": 0.5, "sharpe_annual": 0.0, "skewness": 0.0, "kurtosis": 3.0}

    sr_per_period = float(np.mean(r)) / std
    sr_star = benchmark_sharpe / math.sqrt(periods_per_year)
    skew = float(stats.skew(r, bias=False))
    kurt = float(stats.kurtosis(r, fisher=False, bias=False))  # Pearson kurtosis (normal = 3)

    denom_inner = 1.0 - skew * sr_per_period + ((kurt - 1.0) / 4.0) * (sr_per_period**2)
    denom = math.sqrt(max(denom_inner, 1e-12))
    z = (sr_per_period - sr_star) * math.sqrt(n - 1) / denom
    psr = float(stats.norm.cdf(z))
    return {
        "psr": psr,
        "z_score": float(z),
        "sharpe_annual": float(sr_per_period * math.sqrt(periods_per_year)),
        "skewness": skew,
        "kurtosis": kurt,
    }


def deflated_sharpe_ratio(
    returns: pd.Series,
    *,
    n_trials: int,
    trials_sharpe_std: float | None = None,
    periods_per_year: int = TRADING_DAYS_PER_YEAR,
) -> dict[str, float]:
    """Deflated Sharpe Ratio (Bailey & López de Prado, 2014).

    Controls for selection bias under multiple testing across `n_trials` strategy variants.
    When `trials_sharpe_std` (annualized std of Sharpe ratios across trials) is supplied,
    uses it to compute the expected maximum Sharpe under the null; otherwise defaults to 1.0/sqrt(T).
    """
    n_eff = max(1, int(n_trials))
    if n_eff == 1:
        psr_res = probabilistic_sharpe_ratio(returns, benchmark_sharpe=0.0, periods_per_year=periods_per_year)
        return {
            "dsr": psr_res["psr"],
            "expected_max_sharpe_null": 0.0,
            "n_trials": 1.0,
            "sharpe_annual": psr_res["sharpe_annual"],
        }

    # Expected maximum of N standard normal draws via extreme value theory approximation
    z1 = stats.norm.ppf(1.0 - 1.0 / n_eff)
    z2 = stats.norm.ppf(1.0 - 1.0 / (n_eff * math.e))
    e_max_z = (1.0 - EULER_MASCHERONI) * z1 + EULER_MASCHERONI * z2

    n_obs = max(5, len(returns.dropna()))
    sr_std_ann = (
        float(trials_sharpe_std)
        if (trials_sharpe_std is not None and trials_sharpe_std > 0)
        else math.sqrt(periods_per_year / float(n_obs))
    )
    sr_star_ann = max(0.0, sr_std_ann * e_max_z)

    psr_res = probabilistic_sharpe_ratio(
        returns, benchmark_sharpe=sr_star_ann, periods_per_year=periods_per_year
    )
    return {
        "dsr": psr_res["psr"],
        "expected_max_sharpe_null": float(sr_star_ann),
        "n_trials": float(n_eff),
        "sharpe_annual": psr_res["sharpe_annual"],
        "skewness": psr_res["skewness"],
        "kurtosis": psr_res["kurtosis"],
    }


def cscv_probability_of_overfitting(
    returns_matrix: pd.DataFrame,
    *,
    n_blocks: int = 8,
    max_combinations: int = 252,
    periods_per_year: int = TRADING_DAYS_PER_YEAR,
) -> dict[str, Any]:
    """Probability of Backtest Overfitting (PBO) via Combinatorially Symmetric Cross-Validation (CSCV).

    Reference: Bailey, Borwein, López de Prado, Zhu (2017).
    - Splits T x N trial return matrix into S (even) equal-length chronological blocks.
    - Evaluates symmetric S/2 (IS) vs S/2 (OOS) combinations.
    - PBO = fraction of splits where the IS-optimal strategy ranks below the OOS median (logit <= 0).
    """
    mat = returns_matrix.dropna(how="all").fillna(0.0).to_numpy(dtype=float)
    t_len, n_strats = mat.shape
    if n_strats < 2:
        return {"pbo": 0.0, "n_combinations": 0, "n_trials": n_strats, "note": "Need >= 2 trials for CSCV"}

    s_blocks = n_blocks if n_blocks % 2 == 0 else n_blocks - 1
    s_blocks = max(4, min(s_blocks, 16))
    while s_blocks > 4 and t_len // s_blocks < 10:
        s_blocks -= 2

    block_len = t_len // s_blocks
    if block_len < 5:
        return {"pbo": float("nan"), "n_combinations": 0, "n_trials": n_strats, "note": "Too few observations"}

    # Trim to exact multiple of s_blocks and split into blocks
    trimmed = mat[: block_len * s_blocks]
    blocks = [trimmed[i * block_len : (i + 1) * block_len] for i in range(s_blocks)]

    all_combos = list(itertools.combinations(range(s_blocks), s_blocks // 2))
    if len(all_combos) > max_combinations:
        step = max(1, len(all_combos) // max_combinations)
        all_combos = all_combos[::step][:max_combinations]

    all_indices = set(range(s_blocks))
    logits: list[float] = []
    is_best_sharpes: list[float] = []
    oos_selected_sharpes: list[float] = []
    sqrt_ann = math.sqrt(periods_per_year)

    def _sharpe_vec(arr: np.ndarray) -> np.ndarray:
        mu = arr.mean(axis=0)
        sd = arr.std(axis=0, ddof=1)
        return np.where(sd > 1e-12, (mu / sd) * sqrt_ann, 0.0)

    for is_idx in all_combos:
        oos_idx = sorted(all_indices - set(is_idx))
        is_arr = np.vstack([blocks[i] for i in is_idx])
        oos_arr = np.vstack([blocks[i] for i in oos_idx])

        sr_is = _sharpe_vec(is_arr)
        sr_oos = _sharpe_vec(oos_arr)

        best_n = int(np.argmax(sr_is))
        is_best_sharpes.append(float(sr_is[best_n]))
        oos_selected_sharpes.append(float(sr_oos[best_n]))

        # Relative rank of IS-winner in OOS: w_bar in (0, 1)
        ranks = stats.rankdata(sr_oos, method="average")
        w_bar = float(ranks[best_n]) / float(n_strats + 1)
        w_bar = min(max(w_bar, 1e-6), 1.0 - 1e-6)
        logits.append(math.log(w_bar / (1.0 - w_bar)))

    logits_arr = np.asarray(logits, dtype=float)
    pbo = float(np.mean(logits_arr <= 0.0))
    return {
        "pbo": pbo,
        "mean_logit": float(np.mean(logits_arr)),
        "median_logit": float(np.median(logits_arr)),
        "mean_is_best_sharpe": float(np.mean(is_best_sharpes)),
        "mean_oos_selected_sharpe": float(np.mean(oos_selected_sharpes)),
        "prob_oos_loss": float(np.mean(np.asarray(oos_selected_sharpes) < 0.0)),
        "n_blocks": s_blocks,
        "n_combinations": len(all_combos),
        "n_trials": n_strats,
    }


def adjust_multiple_testing_pvalues(
    returns_matrix: pd.DataFrame,
    *,
    method: str = "bh",
) -> pd.DataFrame:
    """Compute raw and multiple-testing adjusted p-values across all trials in a sweep.

    Supports `bh` (Benjamini-Hochberg FDR), `holm`, and `bonferroni`.
    """
    rows: list[dict[str, Any]] = []
    for col in returns_matrix.columns:
        nw = newey_west_tstat(returns_matrix[col])
        rows.append({"trial_id": col, "t_stat": nw["t_stat"], "raw_p_value": nw["p_value"]})

    df = pd.DataFrame(rows)
    if df.empty:
        return df

    pvals = df["raw_p_value"].to_numpy(dtype=float)
    m = len(pvals)
    method_l = method.lower()

    if method_l == "bonferroni":
        adj = np.minimum(1.0, pvals * m)
    elif method_l == "holm":
        order = np.argsort(pvals)
        adj = np.empty(m, dtype=float)
        running_max = 0.0
        for rank, idx in enumerate(order):
            val = min(1.0, pvals[idx] * (m - rank))
            running_max = max(running_max, val)
            adj[idx] = running_max
    elif method_l == "bh":
        order = np.argsort(pvals)
        adj = np.empty(m, dtype=float)
        running_min = 1.0
        for rev_rank in range(m - 1, -1, -1):
            idx = order[rev_rank]
            val = min(1.0, pvals[idx] * m / (rev_rank + 1))
            running_min = min(running_min, val)
            adj[idx] = running_min
    else:
        raise ValueError(f"Unsupported multiple-testing adjustment method: {method!r}")

    df["adjusted_p_value"] = adj
    df["method"] = method_l
    return df.sort_values("adjusted_p_value").reset_index(drop=True)
