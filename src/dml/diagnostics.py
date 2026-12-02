"""
Reusable diagnostics for blocked-time dynamic panel DML outputs.

These helpers intentionally operate on result dictionaries and residual
tables rather than refitting estimators. They are small building blocks for
simulation tables, empirical diagnostic reports, and manuscript checklists.
"""

from __future__ import annotations

from typing import Any, Dict, Iterable

import numpy as np
import pandas as pd


def _threshold_flag(abs_value: float, pass_cutoff: float, warn_cutoff: float) -> str:
    if not np.isfinite(abs_value):
        return "fail"
    if abs_value <= pass_cutoff:
        return "pass"
    if abs_value <= warn_cutoff:
        return "warn"
    return "fail"


def standardized_demeaning_gap(fold_result: Dict[str, Any], global_result: Dict[str, Any]) -> Dict[str, float | str]:
    """
    Compute (theta_global - theta_fold) / se_fold with plan thresholds.
    """
    theta_fold = float(fold_result.get("theta_hat", np.nan))
    theta_global = float(global_result.get("theta_hat", np.nan))
    se_fold = float(fold_result.get("se", np.nan))
    value = (theta_global - theta_fold) / se_fold if se_fold > 0 else float("nan")
    return {
        "value": float(value),
        "abs_value": float(abs(value)),
        "flag": _threshold_flag(abs(value), 0.5, 1.0),
    }


def bias_to_se(theta_hat: float, theta0: float, se: float) -> Dict[str, float | str]:
    """
    Compute simulation bias divided by reported SE with plan thresholds.
    """
    se = float(se)
    value = (float(theta_hat) - float(theta0)) / se if se > 0 else float("nan")
    return {
        "value": float(value),
        "abs_value": float(abs(value)),
        "flag": _threshold_flag(abs(value), 0.25, 0.5),
    }


def _as_residual_frame(residuals: pd.DataFrame | Iterable[Dict[str, Any]]) -> pd.DataFrame:
    if isinstance(residuals, pd.DataFrame):
        return residuals.copy()
    return pd.DataFrame(list(residuals))


def score_autocorrelation(
    residuals: pd.DataFrame | Iterable[Dict[str, Any]],
    max_lag: int,
) -> pd.DataFrame:
    """
    Average within-unit autocorrelation of orthogonal scores by lag.

    The input must contain `unit`, `score`, and preferably `time`. Units with
    too few finite scores or zero score variance at a given lag are skipped for
    that lag.
    """
    max_lag = int(max_lag)
    if max_lag < 1:
        raise ValueError("max_lag must be >= 1")

    df = _as_residual_frame(residuals)
    missing = {"unit", "score"} - set(df.columns)
    if missing:
        raise ValueError(f"residuals missing required columns: {sorted(missing)}")
    if "time" in df.columns:
        df = df.sort_values(["unit", "time"])
    else:
        df = df.sort_values(["unit"])

    rows = []
    for lag in range(1, max_lag + 1):
        unit_corrs = []
        for _, group in df.groupby("unit", sort=False):
            scores = pd.to_numeric(group["score"], errors="coerce").to_numpy(dtype=float)
            scores = scores[np.isfinite(scores)]
            if scores.size <= lag:
                continue
            left = scores[:-lag]
            right = scores[lag:]
            if np.std(left) <= 0 or np.std(right) <= 0:
                continue
            corr = float(np.corrcoef(left, right)[0, 1])
            if np.isfinite(corr):
                unit_corrs.append(corr)
        rows.append({
            "lag": int(lag),
            "autocorrelation": float(np.mean(unit_corrs)) if unit_corrs else float("nan"),
            "n_units": int(len(unit_corrs)),
        })
    return pd.DataFrame(rows)


def score_leverage_summary(residuals: pd.DataFrame | Iterable[Dict[str, Any]]) -> Dict[str, float | int | str]:
    """
    Summarize concentration in treatment-residual score weights d_tilde^2.
    """
    df = _as_residual_frame(residuals)
    if "d_tilde" not in df.columns:
        raise ValueError("residuals missing required column: d_tilde")

    d = pd.to_numeric(df["d_tilde"], errors="coerce").to_numpy(dtype=float)
    d = d[np.isfinite(d)]
    weights = d ** 2
    n_obs = int(weights.size)
    total_weight = float(np.sum(weights))
    if n_obs == 0 or total_weight <= 0:
        return {
            "n_obs": n_obs,
            "effective_sample_size": 0.0,
            "effective_sample_share": 0.0,
            "max_weight_share": float("nan"),
            "flag": "fail",
        }

    effective_n = float(total_weight ** 2 / np.sum(weights ** 2))
    effective_share = float(effective_n / n_obs)
    max_share = float(np.max(weights) / total_weight)
    if effective_share < 0.25 or max_share > 0.5:
        flag = "fail"
    elif effective_share < 0.5 or max_share > 0.25:
        flag = "warn"
    else:
        flag = "pass"

    return {
        "n_obs": n_obs,
        "effective_sample_size": effective_n,
        "effective_sample_share": effective_share,
        "max_weight_share": max_share,
        "flag": flag,
    }


def summarize_fold_diagnostics(result: Dict[str, Any]) -> pd.DataFrame:
    """
    Return compact fold-level buffer, purge, and sample-count diagnostics.
    """
    folds = result.get("fold_diagnostics", [])
    df = pd.DataFrame(folds)
    columns = [
        "fold",
        "buffer",
        "lag_purge",
        "effective_buffer",
        "train_size",
        "test_size",
        "n_train_dates",
        "n_test_dates",
        "n_excluded_dates",
    ]
    if df.empty:
        return pd.DataFrame(columns=columns)

    defaults = {
        "buffer": result.get("buffer_periods", np.nan),
        "lag_purge": result.get("lag_purge_periods", np.nan),
        "effective_buffer": result.get("effective_buffer_periods", np.nan),
    }
    for col, default in defaults.items():
        if col not in df.columns:
            df[col] = default
        else:
            df[col] = df[col].fillna(default)

    for col in columns:
        if col not in df.columns:
            df[col] = np.nan
    return df[columns].copy()
