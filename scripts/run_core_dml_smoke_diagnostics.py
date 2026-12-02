"""
Core smoke simulations for the reusable dynamic-panel DML estimator.

These runs are intentionally small. They exercise the estimator and diagnostic
APIs after the fold-specific demeaning / lag-purge changes; they are not final
Monte Carlo evidence.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import sys
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dml.diagnostics import (  # noqa: E402
    bias_to_se,
    score_autocorrelation,
    score_leverage_summary,
    standardized_demeaning_gap,
)
from src.dml.block_time_folds import make_time_folds  # noqa: E402
from src.dml.dml_dynamic_panel import run_dml_dynamic_panel  # noqa: E402


SMOKE_NOTICE = "These are smoke tests, not final Monte Carlo evidence."


@dataclass(frozen=True)
class DgpSpec:
    n_units: int = 40
    n_periods: int = 24
    p: int = 10
    theta0: float = 0.5
    phi_y: float = 0.25
    pi_y: float = 0.25
    rho_x: float = 0.25
    rho_u: float = 0.2
    rho_v: float = 0.2
    nonlinear: bool = False
    unit_trend: bool = False
    include_y_lag_control: bool = True


@dataclass(frozen=True)
class OracleStaticSpec:
    n_units: int = 45
    n_periods: int = 24
    p: int = 10
    theta0: float = 0.5
    rho_x: float = 0.15
    sigma_u: float = 0.7
    sigma_v: float = 0.7


@dataclass(frozen=True)
class SmokeJob:
    scenario: str
    setting_id: str
    dgp: DgpSpec | OracleStaticSpec
    demeaning: str = "fold"
    buffer: int = 1
    lag_purge: int = 1
    k_folds: int = 4
    learner: str = "lasso_fixed"
    lasso_alpha_y: float = 0.01
    lasso_alpha_d: float = 0.01


SUMMARY_COLUMNS = [
    "scenario",
    "setting_id",
    "demeaning",
    "buffer",
    "lag_purge",
    "effective_buffer",
    "R_requested",
    "R_completed",
    "theta0",
    "mean_theta_hat",
    "bias",
    "empirical_sd",
    "mean_se",
    "coverage_95",
    "mean_abs_bias_to_se",
    "mean_score_autocorr_lag1",
    "mean_effective_sample_share",
    "mean_max_score_weight_share",
    "mean_demeaning_gap",
    "failure_count",
]


def generate_balanced_panel(spec: DgpSpec, seed: int) -> tuple[pd.DataFrame, List[str], float]:
    """
    Generate a balanced dynamic panel with lagged outcome controls.
    """
    rng = np.random.default_rng(seed)
    n_units = int(spec.n_units)
    n_periods = int(spec.n_periods)
    p = int(spec.p)

    alpha = rng.normal(scale=0.7, size=n_units)
    gamma = rng.normal(scale=0.5, size=n_units)
    slopes = rng.normal(scale=0.4, size=n_units) if spec.unit_trend else np.zeros(n_units)

    x = np.zeros((n_units, n_periods, p), dtype=float)
    u = np.zeros((n_units, n_periods), dtype=float)
    v = np.zeros((n_units, n_periods), dtype=float)
    y = np.zeros((n_units, n_periods), dtype=float)
    d = np.zeros((n_units, n_periods), dtype=float)

    beta_g = np.zeros(p, dtype=float)
    beta_m = np.zeros(p, dtype=float)
    beta_g[: min(4, p)] = [0.55, -0.35, 0.25, -0.15][: min(4, p)]
    beta_m[: min(4, p)] = [0.45, 0.25, -0.30, 0.20][: min(4, p)]

    for i in range(n_units):
        for t in range(n_periods):
            x_shock = rng.normal(size=p)
            if t == 0:
                x[i, t, :] = x_shock
                u[i, t] = rng.normal(scale=0.7)
                v[i, t] = rng.normal(scale=0.7)
                y_lag = 0.0
            else:
                x[i, t, :] = spec.rho_x * x[i, t - 1, :] + x_shock
                u[i, t] = spec.rho_u * u[i, t - 1] + rng.normal(scale=0.7)
                v[i, t] = spec.rho_v * v[i, t - 1] + rng.normal(scale=0.7)
                y_lag = y[i, t - 1]

            x_it = x[i, t, :]
            if spec.nonlinear:
                g = (
                    np.sin(x_it[0])
                    + 0.5 * x_it[1] * x_it[2]
                    + 0.35 * (x_it[3] > 0)
                    + 0.20 * x_it[4] ** 2
                )
                m = (
                    0.6 * np.cos(x_it[0])
                    - 0.35 * x_it[1] * x_it[3]
                    + 0.25 * (x_it[2] > 0)
                    - 0.15 * x_it[5] ** 2
                )
            else:
                g = float(x_it @ beta_g)
                m = float(x_it @ beta_m)

            trend = slopes[i] * (t / max(1, n_periods - 1))
            d[i, t] = spec.pi_y * y_lag + m + gamma[i] + 0.4 * trend + v[i, t]
            y[i, t] = spec.theta0 * d[i, t] + spec.phi_y * y_lag + g + alpha[i] + trend + u[i, t]

    dates = pd.date_range("2000-01-01", periods=n_periods, freq="MS")
    rows: List[Dict[str, Any]] = []
    for i in range(n_units):
        for t in range(n_periods):
            row: Dict[str, Any] = {
                "unit": i,
                "date": dates[t],
                "t": t,
                "y": y[i, t],
                "d": d[i, t],
                "y_lag1": y[i, t - 1] if t > 0 else 0.0,
            }
            for j in range(p):
                row[f"x{j}"] = x[i, t, j]
            rows.append(row)

    df = pd.DataFrame(rows)
    df.attrs["beta_g"] = beta_g
    df.attrs["beta_m"] = beta_m
    x_cols = [f"x{j}" for j in range(p)]
    w_cols = (["y_lag1"] if spec.include_y_lag_control else []) + x_cols
    return df, w_cols, float(spec.theta0)


def generate_oracle_static_panel(spec: OracleStaticSpec, seed: int) -> tuple[pd.DataFrame, List[str], float]:
    """
    Generate a static linear fixed-effects panel with known post-within nuisances.

    The level model is D_it = X_it beta_m + gamma_i + v_it and
    Y_it = theta D_it + X_it beta_g + alpha_i + u_it. After global within
    transformation, the true DML nuisances are linear in X_ddot:
    m0(X_ddot)=X_ddot beta_m and ell0(X_ddot)=X_ddot(theta beta_m + beta_g).
    """
    rng = np.random.default_rng(seed)
    n_units = int(spec.n_units)
    n_periods = int(spec.n_periods)
    p = int(spec.p)

    alpha = rng.normal(scale=0.7, size=n_units)
    gamma = rng.normal(scale=0.5, size=n_units)
    beta_g = np.zeros(p, dtype=float)
    beta_m = np.zeros(p, dtype=float)
    beta_g[: min(4, p)] = [0.55, -0.35, 0.25, -0.15][: min(4, p)]
    beta_m[: min(4, p)] = [0.45, 0.25, -0.30, 0.20][: min(4, p)]

    x = np.zeros((n_units, n_periods, p), dtype=float)
    for i in range(n_units):
        for t in range(n_periods):
            shock = rng.normal(size=p)
            x[i, t, :] = shock if t == 0 else spec.rho_x * x[i, t - 1, :] + shock

    v = rng.normal(scale=float(spec.sigma_v), size=(n_units, n_periods))
    u = rng.normal(scale=float(spec.sigma_u), size=(n_units, n_periods))
    d = np.einsum("itp,p->it", x, beta_m) + gamma[:, None] + v
    y = float(spec.theta0) * d + np.einsum("itp,p->it", x, beta_g) + alpha[:, None] + u

    dates = pd.date_range("2000-01-01", periods=n_periods, freq="MS")
    rows: List[Dict[str, Any]] = []
    for i in range(n_units):
        for t in range(n_periods):
            row: Dict[str, Any] = {
                "unit": i,
                "date": dates[t],
                "t": t,
                "y": y[i, t],
                "d": d[i, t],
            }
            for j in range(p):
                row[f"x{j}"] = x[i, t, j]
            rows.append(row)

    df = pd.DataFrame(rows)
    df.attrs["beta_g"] = beta_g
    df.attrs["beta_m"] = beta_m
    w_cols = [f"x{j}" for j in range(p)]
    return df, w_cols, float(spec.theta0)


def build_smoke_jobs(quick: bool = False) -> List[SmokeJob]:
    if quick:
        base = DgpSpec(n_units=18, n_periods=14, p=8)
        buffer_isolation_base = DgpSpec(n_units=18, n_periods=24, p=8)
        oracle = OracleStaticSpec(n_units=18, n_periods=14, p=8)
        k_folds = 3
    else:
        base = DgpSpec(n_units=45, n_periods=24, p=12)
        buffer_isolation_base = DgpSpec(n_units=45, n_periods=40, p=12)
        oracle = OracleStaticSpec(n_units=45, n_periods=24, p=12)
        k_folds = 4

    linear = replace(base, nonlinear=False, rho_u=0.2, rho_v=0.2, rho_x=0.25)
    leakage = replace(linear, unit_trend=True)
    serial = replace(base, nonlinear=False, rho_u=0.75, rho_v=0.75, rho_x=0.65)
    buffer_isolation = replace(
        buffer_isolation_base,
        nonlinear=False,
        phi_y=0.0,
        pi_y=0.0,
        rho_u=0.75,
        rho_v=0.75,
        rho_x=0.65,
    )
    buffer_isolation_xonly = replace(buffer_isolation, include_y_lag_control=False)
    nonlinear = replace(base, nonlinear=True, rho_u=0.35, rho_v=0.35, rho_x=0.35)

    return [
        SmokeJob(
            scenario="oracle_linear_success",
            setting_id="oracle_known_nuisance",
            dgp=oracle,
            demeaning="oracle",
            buffer=0,
            lag_purge=0,
            k_folds=1,
            learner="oracle",
        ),
        SmokeJob(
            scenario="linear_sparse_success",
            setting_id="fold_B1_L1",
            dgp=linear,
            demeaning="fold",
            buffer=1,
            lag_purge=1,
            k_folds=k_folds,
        ),
        SmokeJob(
            scenario="global_vs_fold_demeaning",
            setting_id="fold_B1_L1",
            dgp=leakage,
            demeaning="fold",
            buffer=1,
            lag_purge=1,
            k_folds=k_folds,
        ),
        SmokeJob(
            scenario="global_vs_fold_demeaning",
            setting_id="global_B1_L1",
            dgp=leakage,
            demeaning="global",
            buffer=1,
            lag_purge=1,
            k_folds=k_folds,
        ),
        SmokeJob(
            scenario="buffer_lag_purge_sensitivity",
            setting_id="fold_B0_L1",
            dgp=serial,
            demeaning="fold",
            buffer=0,
            lag_purge=1,
            k_folds=k_folds,
        ),
        SmokeJob(
            scenario="buffer_lag_purge_sensitivity",
            setting_id="fold_B2_L1",
            dgp=serial,
            demeaning="fold",
            buffer=2,
            lag_purge=1,
            k_folds=k_folds,
        ),
        *[
            SmokeJob(
                scenario="buffer_isolation_linear_serial",
                setting_id=f"fold_B{buffer}_L1",
                dgp=buffer_isolation,
                demeaning="fold",
                buffer=buffer,
                lag_purge=1,
                k_folds=k_folds,
            )
            for buffer in (0, 1, 2, 4)
        ],
        *[
            SmokeJob(
                scenario="buffer_isolation_xonly_oracle",
                setting_id=f"fold_oracle_B{buffer}_L1",
                dgp=buffer_isolation_xonly,
                demeaning="fold_oracle",
                buffer=buffer,
                lag_purge=1,
                k_folds=k_folds,
                learner="oracle_xonly",
            )
            for buffer in (0, 1, 2, 4)
        ],
        *[
            SmokeJob(
                scenario="buffer_isolation_xonly_linear_serial",
                setting_id=f"fold_B{buffer}_L1",
                dgp=buffer_isolation_xonly,
                demeaning="fold",
                buffer=buffer,
                lag_purge=1,
                k_folds=k_folds,
            )
            for buffer in (0, 1, 2, 4)
        ],
        SmokeJob(
            scenario="nonlinear_lasso_failure",
            setting_id="fold_B1_L1",
            dgp=nonlinear,
            demeaning="fold",
            buffer=1,
            lag_purge=1,
            k_folds=k_folds,
        ),
    ]


def _estimator_kwargs(job: SmokeJob, df: pd.DataFrame, w_cols: List[str], seed: int) -> Dict[str, Any]:
    return {
        "df": df,
        "unit_col": "unit",
        "time_col": "date",
        "y_col": "y",
        "d_col": "d",
        "w_cols": w_cols,
        "k_folds": int(job.k_folds),
        "buffer_periods": int(job.buffer),
        "lag_purge_periods": int(job.lag_purge),
        "demeaning": str(job.demeaning),
        "learner": str(job.learner),
        "lasso_alpha_y": float(job.lasso_alpha_y),
        "lasso_alpha_d": float(job.lasso_alpha_d),
        "lasso_max_iter": 1500,
        "standardize": True,
        "impute": True,
        "seed": int(seed),
        "progress_prefix": f"{job.scenario}:{job.setting_id}",
        "return_residuals": True,
    }


def _clustered_score_se(y_tilde: np.ndarray, d_tilde: np.ndarray, units: np.ndarray, theta_hat: float) -> float:
    denom = float(np.sum(d_tilde ** 2))
    if denom <= 0:
        return float("nan")
    u = y_tilde - float(theta_hat) * d_tilde
    uniq, inv = np.unique(units, return_inverse=True)
    s = np.zeros(len(uniq), dtype=float)
    np.add.at(s, inv, d_tilde * u)
    var = float(np.sum(s ** 2) / (denom ** 2))
    if len(uniq) > 1:
        var *= float(len(uniq) / (len(uniq) - 1))
    return float(np.sqrt(var))


def run_oracle_linear_replication(job: SmokeJob, rep: int, base_seed: int) -> Dict[str, Any]:
    if not isinstance(job.dgp, OracleStaticSpec):
        raise TypeError("oracle replication requires OracleStaticSpec")

    stable_offset = sum(ord(ch) for ch in f"{job.scenario}:{job.setting_id}") % 1000
    rep_seed = int(base_seed + 1009 * rep + stable_offset)
    row: Dict[str, Any] = {
        "scenario": job.scenario,
        "setting_id": job.setting_id,
        "rep": int(rep),
        "seed": int(rep_seed),
        "theta0": float(job.dgp.theta0),
        "demeaning": job.demeaning,
        "buffer": int(job.buffer),
        "lag_purge": int(job.lag_purge),
        "effective_buffer": int(job.buffer + job.lag_purge),
        "success": False,
        "error": "",
    }

    try:
        df, w_cols, theta0 = generate_oracle_static_panel(job.dgp, rep_seed)
        beta_g = np.asarray(df.attrs["beta_g"], dtype=float)
        beta_m = np.asarray(df.attrs["beta_m"], dtype=float)
        x = df[w_cols].to_numpy(dtype=float)
        x_mean = pd.DataFrame(x).groupby(df["unit"].to_numpy()).transform("mean").to_numpy()
        x_ddot = x - x_mean
        y = df["y"].to_numpy(dtype=float)
        d = df["d"].to_numpy(dtype=float)
        y_ddot = y - df.groupby("unit")["y"].transform("mean").to_numpy(dtype=float)
        d_ddot = d - df.groupby("unit")["d"].transform("mean").to_numpy(dtype=float)
        m0 = x_ddot @ beta_m
        ell0 = x_ddot @ (float(theta0) * beta_m + beta_g)
        d_tilde = d_ddot - m0
        y_tilde = y_ddot - ell0
        units = df["unit"].to_numpy()
        theta_hat = float(np.sum(d_tilde * y_tilde) / np.sum(d_tilde ** 2))
        se = _clustered_score_se(y_tilde, d_tilde, units, theta_hat)

        residuals = pd.DataFrame(
            {
                "unit": units,
                "time": df["date"].to_numpy(),
                "fold": 1,
                "y_tilde": y_tilde,
                "d_tilde": d_tilde,
            }
        )
        residuals["score"] = residuals["d_tilde"] * (
            residuals["y_tilde"] - theta_hat * residuals["d_tilde"]
        )
        acf = score_autocorrelation(residuals, max_lag=1)
        leverage = score_leverage_summary(residuals)
        bse = bias_to_se(theta_hat, theta0, se)

        row.update(
            {
                "success": True,
                "theta_hat": theta_hat,
                "se": se,
                "coverage_95": float(abs(theta_hat - theta0) <= 1.96 * se),
                "bias_to_se": float(bse["value"]),
                "abs_bias_to_se": float(bse["abs_value"]),
                "bias_to_se_flag": str(bse["flag"]),
                "score_autocorr_lag1": float(acf.loc[acf["lag"] == 1, "autocorrelation"].iloc[0]),
                "effective_sample_share": float(leverage["effective_sample_share"]),
                "max_score_weight_share": float(leverage["max_weight_share"]),
                "n_obs": int(len(df)),
                "n_units": int(df["unit"].nunique()),
                "n_periods": int(df["date"].nunique()),
                "demeaning_gap": np.nan,
                "abs_demeaning_gap": np.nan,
                "demeaning_gap_flag": "",
            }
        )
    except Exception as exc:
        row.update(
            {
                "theta_hat": np.nan,
                "se": np.nan,
                "coverage_95": np.nan,
                "bias_to_se": np.nan,
                "abs_bias_to_se": np.nan,
                "bias_to_se_flag": "fail",
                "score_autocorr_lag1": np.nan,
                "effective_sample_share": np.nan,
                "max_score_weight_share": np.nan,
                "n_obs": np.nan,
                "n_units": np.nan,
                "n_periods": np.nan,
                "demeaning_gap": np.nan,
                "abs_demeaning_gap": np.nan,
                "demeaning_gap_flag": "",
                "error": repr(exc),
            }
        )
    return row


def run_oracle_xonly_replication(job: SmokeJob, rep: int, base_seed: int) -> Dict[str, Any]:
    """
    Oracle fold-specific DML for the x-only linear serial DGP.

    This uses the same fold-specific demeaning convention as the reusable
    estimator: per fold, means are computed from purged training periods and
    applied to the evaluation block. The true x-linear nuisance functions are
    then evaluated on those fold-specific transformed controls.
    """
    if not isinstance(job.dgp, DgpSpec):
        raise TypeError("x-only oracle replication requires DgpSpec")
    if job.dgp.include_y_lag_control:
        raise ValueError("x-only oracle requires include_y_lag_control=False")
    if job.dgp.nonlinear or job.dgp.phi_y != 0.0 or job.dgp.pi_y != 0.0:
        raise ValueError("x-only oracle requires linear DGP with phi_y=pi_y=0")

    stable_offset = sum(ord(ch) for ch in f"{job.scenario}:{job.setting_id}") % 1000
    rep_seed = int(base_seed + 1009 * rep + stable_offset)
    row: Dict[str, Any] = {
        "scenario": job.scenario,
        "setting_id": job.setting_id,
        "rep": int(rep),
        "seed": int(rep_seed),
        "theta0": float(job.dgp.theta0),
        "demeaning": job.demeaning,
        "buffer": int(job.buffer),
        "lag_purge": int(job.lag_purge),
        "effective_buffer": int(job.buffer + job.lag_purge),
        "success": False,
        "error": "",
    }

    try:
        df, w_cols, theta0 = generate_balanced_panel(job.dgp, rep_seed)
        beta_g = np.asarray(df.attrs["beta_g"], dtype=float)
        beta_m = np.asarray(df.attrs["beta_m"], dtype=float)
        folds = make_time_folds(
            sorted(df["date"].unique().tolist()),
            k=int(job.k_folds),
            buffer=int(job.buffer),
            lag_purge=int(job.lag_purge),
        )

        units_all = df["unit"].to_numpy()
        dates_all = df["date"].to_numpy()
        x_all = df[w_cols].to_numpy(dtype=float)
        y_all = df["y"].to_numpy(dtype=float)
        d_all = df["d"].to_numpy(dtype=float)

        y_tilde_rows: List[np.ndarray] = []
        d_tilde_rows: List[np.ndarray] = []
        unit_rows: List[np.ndarray] = []
        time_rows: List[np.ndarray] = []
        fold_rows: List[np.ndarray] = []

        for fold_idx, fold in enumerate(folds, start=1):
            train_mask = pd.Series(dates_all).isin(fold["train_dates"]).to_numpy()
            test_mask = pd.Series(dates_all).isin(fold["test_dates"]).to_numpy()
            train_df = df.loc[train_mask, ["unit", "y", "d"] + w_cols]
            means = train_df.groupby("unit", sort=False)[["y", "d"] + w_cols].mean()
            mean_index = means.index
            mean_values = means.to_numpy(dtype=float)

            unit_test = units_all[test_mask]
            test_pos = mean_index.get_indexer(unit_test)
            valid_test = test_pos >= 0
            if not bool(np.all(valid_test)):
                unit_test = unit_test[valid_test]
                test_pos = test_pos[valid_test]

            if len(unit_test) == 0:
                continue

            test_means = mean_values[test_pos]
            y_test_raw = y_all[test_mask]
            d_test_raw = d_all[test_mask]
            x_test_raw = x_all[test_mask]
            time_test = dates_all[test_mask]
            if not bool(np.all(valid_test)):
                y_test_raw = y_test_raw[valid_test]
                d_test_raw = d_test_raw[valid_test]
                x_test_raw = x_test_raw[valid_test]
                time_test = time_test[valid_test]

            y_star = y_test_raw - test_means[:, 0]
            d_star = d_test_raw - test_means[:, 1]
            x_star = x_test_raw - test_means[:, 2:]
            m0 = x_star @ beta_m
            ell0 = x_star @ (float(theta0) * beta_m + beta_g)

            d_tilde_rows.append(d_star - m0)
            y_tilde_rows.append(y_star - ell0)
            unit_rows.append(unit_test)
            time_rows.append(time_test)
            fold_rows.append(np.full(len(unit_test), fold_idx, dtype=int))

        if not y_tilde_rows:
            raise ValueError("No oracle residuals collected; fold construction left no evaluation data.")

        y_tilde = np.concatenate(y_tilde_rows)
        d_tilde = np.concatenate(d_tilde_rows)
        units = np.concatenate(unit_rows)
        times = np.concatenate(time_rows)
        residual_folds = np.concatenate(fold_rows)
        theta_hat = float(np.sum(d_tilde * y_tilde) / np.sum(d_tilde ** 2))
        se = _clustered_score_se(y_tilde, d_tilde, units, theta_hat)

        residuals = pd.DataFrame(
            {
                "unit": units,
                "time": times,
                "fold": residual_folds,
                "y_tilde": y_tilde,
                "d_tilde": d_tilde,
            }
        )
        residuals["score"] = residuals["d_tilde"] * (
            residuals["y_tilde"] - theta_hat * residuals["d_tilde"]
        )
        acf = score_autocorrelation(residuals, max_lag=1)
        leverage = score_leverage_summary(residuals)
        bse = bias_to_se(theta_hat, theta0, se)

        row.update(
            {
                "success": True,
                "theta_hat": theta_hat,
                "se": se,
                "coverage_95": float(abs(theta_hat - theta0) <= 1.96 * se),
                "bias_to_se": float(bse["value"]),
                "abs_bias_to_se": float(bse["abs_value"]),
                "bias_to_se_flag": str(bse["flag"]),
                "score_autocorr_lag1": float(acf.loc[acf["lag"] == 1, "autocorrelation"].iloc[0]),
                "effective_sample_share": float(leverage["effective_sample_share"]),
                "max_score_weight_share": float(leverage["max_weight_share"]),
                "n_obs": int(len(y_tilde)),
                "n_units": int(pd.Series(units).nunique()),
                "n_periods": int(df["date"].nunique()),
                "demeaning_gap": np.nan,
                "abs_demeaning_gap": np.nan,
                "demeaning_gap_flag": "",
            }
        )
    except Exception as exc:
        row.update(
            {
                "theta_hat": np.nan,
                "se": np.nan,
                "coverage_95": np.nan,
                "bias_to_se": np.nan,
                "abs_bias_to_se": np.nan,
                "bias_to_se_flag": "fail",
                "score_autocorr_lag1": np.nan,
                "effective_sample_share": np.nan,
                "max_score_weight_share": np.nan,
                "n_obs": np.nan,
                "n_units": np.nan,
                "n_periods": np.nan,
                "demeaning_gap": np.nan,
                "abs_demeaning_gap": np.nan,
                "demeaning_gap_flag": "",
                "error": repr(exc),
            }
        )
    return row


def run_one_replication(
    job: SmokeJob,
    rep: int,
    base_seed: int,
    *,
    quiet: bool = True,
) -> Dict[str, Any]:
    stable_offset = sum(ord(ch) for ch in f"{job.scenario}:{job.setting_id}") % 1000
    rep_seed = int(base_seed + 1009 * rep + stable_offset)
    row: Dict[str, Any] = {
        "scenario": job.scenario,
        "setting_id": job.setting_id,
        "rep": int(rep),
        "seed": int(rep_seed),
        "theta0": float(job.dgp.theta0),
        "demeaning": job.demeaning,
        "buffer": int(job.buffer),
        "lag_purge": int(job.lag_purge),
        "effective_buffer": int(job.buffer + job.lag_purge),
        "success": False,
        "error": "",
    }

    if job.learner == "oracle":
        return run_oracle_linear_replication(job, rep=rep, base_seed=base_seed)
    if job.learner == "oracle_xonly":
        return run_oracle_xonly_replication(job, rep=rep, base_seed=base_seed)

    try:
        df, w_cols, theta0 = generate_balanced_panel(job.dgp, rep_seed)
        df_for_estimator = df.copy()
        df_for_estimator.attrs = {}
        kwargs = _estimator_kwargs(job, df_for_estimator, w_cols, rep_seed)
        if quiet:
            with contextlib.redirect_stdout(io.StringIO()):
                result = run_dml_dynamic_panel(**kwargs)
        else:
            result = run_dml_dynamic_panel(**kwargs)

        residuals = result.get("residuals")
        acf_lag1 = np.nan
        effective_share = np.nan
        max_weight_share = np.nan
        if residuals is not None:
            acf = score_autocorrelation(residuals, max_lag=1)
            if not acf.empty:
                acf_lag1 = float(acf.loc[acf["lag"] == 1, "autocorrelation"].iloc[0])
            leverage = score_leverage_summary(residuals)
            effective_share = float(leverage["effective_sample_share"])
            max_weight_share = float(leverage["max_weight_share"])

        bse = bias_to_se(result["theta_hat"], theta0, result["se"])
        row.update(
            {
                "success": True,
                "theta_hat": float(result["theta_hat"]),
                "se": float(result["se"]),
                "coverage_95": float(abs(float(result["theta_hat"]) - theta0) <= 1.96 * float(result["se"])),
                "bias_to_se": float(bse["value"]),
                "abs_bias_to_se": float(bse["abs_value"]),
                "bias_to_se_flag": str(bse["flag"]),
                "score_autocorr_lag1": acf_lag1,
                "effective_sample_share": effective_share,
                "max_score_weight_share": max_weight_share,
                "n_obs": int(result["n_obs"]),
                "n_units": int(result["n_units"]),
                "n_periods": int(result["n_periods"]),
                "demeaning_gap": np.nan,
                "abs_demeaning_gap": np.nan,
                "demeaning_gap_flag": "",
            }
        )
    except Exception as exc:  # keep smoke runs auditable instead of aborting
        row.update(
            {
                "theta_hat": np.nan,
                "se": np.nan,
                "coverage_95": np.nan,
                "bias_to_se": np.nan,
                "abs_bias_to_se": np.nan,
                "bias_to_se_flag": "fail",
                "score_autocorr_lag1": np.nan,
                "effective_sample_share": np.nan,
                "max_score_weight_share": np.nan,
                "n_obs": np.nan,
                "n_units": np.nan,
                "n_periods": np.nan,
                "demeaning_gap": np.nan,
                "abs_demeaning_gap": np.nan,
                "demeaning_gap_flag": "",
                "error": repr(exc),
            }
        )
    return row


def _attach_demeaning_gap(rows: List[Dict[str, Any]]) -> None:
    by_rep: Dict[int, Dict[str, Dict[str, Any]]] = {}
    for row in rows:
        if row["scenario"] != "global_vs_fold_demeaning" or not row.get("success", False):
            continue
        by_rep.setdefault(int(row["rep"]), {})[str(row["demeaning"])] = row

    for rep_rows in by_rep.values():
        fold = rep_rows.get("fold")
        global_row = rep_rows.get("global")
        if fold is None or global_row is None:
            continue
        gap = standardized_demeaning_gap(
            {"theta_hat": fold["theta_hat"], "se": fold["se"]},
            {"theta_hat": global_row["theta_hat"], "se": global_row["se"]},
        )
        for row in (fold, global_row):
            row["demeaning_gap"] = float(gap["value"])
            row["abs_demeaning_gap"] = float(gap["abs_value"])
            row["demeaning_gap_flag"] = str(gap["flag"])


def run_smoke_study(
    *,
    R: int,
    seed: int,
    quick: bool = False,
    quiet: bool = True,
) -> pd.DataFrame:
    jobs = build_smoke_jobs(quick=quick)
    rows: List[Dict[str, Any]] = []
    scenarios = list(dict.fromkeys(job.scenario for job in jobs))
    for scenario in scenarios:
        scenario_jobs = [job for job in jobs if job.scenario == scenario]
        for rep in range(int(R)):
            rep_rows = [
                run_one_replication(job, rep=rep, base_seed=seed, quiet=quiet)
                for job in scenario_jobs
            ]
            _attach_demeaning_gap(rep_rows)
            rows.extend(rep_rows)
    return pd.DataFrame(rows)


def aggregate_summary(replications: pd.DataFrame, R_requested: int) -> pd.DataFrame:
    group_cols = ["scenario", "setting_id", "demeaning", "buffer", "lag_purge", "effective_buffer"]
    rows: List[Dict[str, Any]] = []
    for keys, group in replications.groupby(group_cols, dropna=False, sort=False):
        success = group[group["success"].astype(bool)].copy()
        theta0 = float(group["theta0"].dropna().iloc[0]) if group["theta0"].notna().any() else np.nan
        mean_theta = float(success["theta_hat"].mean()) if not success.empty else np.nan
        rows.append(
            {
                "scenario": keys[0],
                "setting_id": keys[1],
                "demeaning": keys[2],
                "buffer": int(keys[3]),
                "lag_purge": int(keys[4]),
                "effective_buffer": int(keys[5]),
                "R_requested": int(R_requested),
                "R_completed": int(len(success)),
                "theta0": theta0,
                "mean_theta_hat": mean_theta,
                "bias": float(mean_theta - theta0) if np.isfinite(mean_theta) and np.isfinite(theta0) else np.nan,
                "empirical_sd": float(success["theta_hat"].std(ddof=1)) if len(success) > 1 else np.nan,
                "mean_se": float(success["se"].mean()) if not success.empty else np.nan,
                "coverage_95": float(success["coverage_95"].mean()) if not success.empty else np.nan,
                "mean_abs_bias_to_se": float(success["abs_bias_to_se"].mean()) if not success.empty else np.nan,
                "mean_score_autocorr_lag1": float(success["score_autocorr_lag1"].mean()) if not success.empty else np.nan,
                "mean_effective_sample_share": float(success["effective_sample_share"].mean()) if not success.empty else np.nan,
                "mean_max_score_weight_share": float(success["max_score_weight_share"].mean()) if not success.empty else np.nan,
                "mean_demeaning_gap": float(success["demeaning_gap"].mean()) if success["demeaning_gap"].notna().any() else np.nan,
                "failure_count": int((~group["success"].astype(bool)).sum()),
            }
        )
    return pd.DataFrame(rows, columns=SUMMARY_COLUMNS)


def _timestamped_outdir() -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return PROJECT_ROOT / "outputs" / "simulations" / "core_smoke" / stamp


def _json_records(df: pd.DataFrame) -> List[Dict[str, Any]]:
    return json.loads(df.to_json(orient="records"))


def _simple_markdown_table(df: pd.DataFrame) -> str:
    if df.empty:
        return "(no rows)"
    cols = list(df.columns)
    rows = ["| " + " | ".join(cols) + " |"]
    rows.append("| " + " | ".join(["---"] * len(cols)) + " |")
    for _, row in df.iterrows():
        vals = []
        for col in cols:
            val = row[col]
            if isinstance(val, float):
                vals.append("" if not np.isfinite(val) else f"{val:.4g}")
            else:
                vals.append(str(val))
        rows.append("| " + " | ".join(vals) + " |")
    return "\n".join(rows)


def _format_metric(value: Any) -> str:
    try:
        value_float = float(value)
    except (TypeError, ValueError):
        return "NA"
    if not np.isfinite(value_float):
        return "NA"
    return f"{value_float:.3f}"


def _summary_row(summary: pd.DataFrame, scenario: str, setting_id: str) -> Optional[pd.Series]:
    rows = summary[(summary["scenario"] == scenario) & (summary["setting_id"] == setting_id)]
    if rows.empty:
        return None
    return rows.iloc[0]


def _buffer_grid_note(summary: pd.DataFrame, scenario: str) -> str:
    rows = summary[summary["scenario"] == scenario].copy()
    if rows.empty:
        return "No rows were produced for the buffer-isolation grid."
    rows = rows.sort_values(["buffer", "lag_purge"])
    pieces = [
        f"B={int(row.buffer)}: coverage={_format_metric(row.coverage_95)}, bias={_format_metric(row.bias)}"
        for row in rows.itertuples(index=False)
    ]
    first = rows.iloc[0]
    last = rows.iloc[-1]
    first_abs_bias = abs(float(first["bias"])) if np.isfinite(float(first["bias"])) else np.nan
    last_abs_bias = abs(float(last["bias"])) if np.isfinite(float(last["bias"])) else np.nan
    first_cov = float(first["coverage_95"]) if np.isfinite(float(first["coverage_95"])) else np.nan
    last_cov = float(last["coverage_95"]) if np.isfinite(float(last["coverage_95"])) else np.nan
    bias_improves = np.isfinite(first_abs_bias) and np.isfinite(last_abs_bias) and last_abs_bias <= first_abs_bias
    coverage_improves = np.isfinite(first_cov) and np.isfinite(last_cov) and last_cov >= first_cov
    coverage_recovers = np.isfinite(last_cov) and last_cov >= 0.80
    if coverage_recovers and bias_improves:
        verdict = "improves to a usable smoke range"
    elif coverage_improves and not coverage_recovers:
        verdict = "coverage improves modestly but remains unsafe"
    elif bias_improves:
        verdict = "bias moves modestly but coverage does not recover"
    else:
        verdict = "does not clearly improve"
    return "; ".join(pieces) + f". Net smoke-scale pattern: {verdict} as B increases."


def _stop_rule_notes(summary: pd.DataFrame) -> List[str]:
    notes = [
        "These notes are smoke-scale diagnostics, not final Monte Carlo conclusions.",
    ]
    oracle = _summary_row(summary, "oracle_linear_success", "oracle_known_nuisance")
    linear = _summary_row(summary, "linear_sparse_success", "fold_B1_L1")
    if oracle is not None and linear is not None:
        oracle_ok = int(oracle["failure_count"]) == 0 and abs(float(oracle["bias"])) < 0.05
        linear_ok = int(linear["failure_count"]) == 0 and abs(float(linear["bias"])) < 0.05
        gate = "passes" if oracle_ok and linear_ok else "is mixed"
        notes.append(
            "Oracle/sparse-linear gate "
            f"{gate}: oracle coverage={_format_metric(oracle['coverage_95'])}, "
            f"oracle bias={_format_metric(oracle['bias'])}; sparse-linear coverage="
            f"{_format_metric(linear['coverage_95'])}, sparse-linear bias={_format_metric(linear['bias'])}."
        )
    else:
        notes.append("Oracle/sparse-linear gate could not be evaluated because one or both rows are missing.")

    notes.append(
        "Buffer-isolation x-only oracle result: "
        + _buffer_grid_note(summary, "buffer_isolation_xonly_oracle")
    )
    notes.append(
        "Buffer-isolation x-only Lasso result: "
        + _buffer_grid_note(summary, "buffer_isolation_xonly_linear_serial")
    )
    notes.append(
        "X plus lagged-outcome serial-error stress result: "
        + _buffer_grid_note(summary, "buffer_isolation_linear_serial")
    )

    combined_rows = summary[summary["scenario"] == "buffer_lag_purge_sensitivity"].copy()
    if combined_rows.empty:
        notes.append("Combined serial-dependence + dynamic-bias stress rows are missing.")
    else:
        combined_rows = combined_rows.sort_values(["buffer", "lag_purge"])
        combined = "; ".join(
            f"B={int(row.buffer)}: coverage={_format_metric(row.coverage_95)}, bias={_format_metric(row.bias)}"
            for row in combined_rows.itertuples(index=False)
        )
        notes.append(
            "Combined serial-dependence + dynamic-bias stress remains a stress/failure diagnostic, "
            f"not a pure buffer proposition test: {combined}."
        )

    safe_rows = summary[summary["scenario"].isin(["oracle_linear_success", "linear_sparse_success"])]
    unsafe_rows = summary[summary["scenario"] == "buffer_lag_purge_sensitivity"]
    if not safe_rows.empty and not unsafe_rows.empty:
        safe_cov = float(safe_rows["coverage_95"].mean())
        unsafe_cov = float(unsafe_rows["coverage_95"].mean())
        separation = "separate safe from unsafe" if safe_cov > unsafe_cov else "do not cleanly separate safe from unsafe"
        notes.append(
            f"At smoke scale, diagnostics {separation}: mean safe-gate coverage={_format_metric(safe_cov)}, "
            f"combined-stress coverage={_format_metric(unsafe_cov)}."
        )
    else:
        notes.append("Smoke-scale safe/unsafe diagnostic separation could not be evaluated.")

    xonly_oracle = summary[summary["scenario"] == "buffer_isolation_xonly_oracle"]
    xonly_lasso = summary[summary["scenario"] == "buffer_isolation_xonly_linear_serial"]
    lagged_stress = summary[summary["scenario"] == "buffer_isolation_linear_serial"]
    if not xonly_oracle.empty and not xonly_lasso.empty:
        oracle_ok = (
            xonly_oracle["failure_count"].sum() == 0
            and float(xonly_oracle["coverage_95"].mean()) >= 0.80
            and abs(float(xonly_oracle["bias"].mean())) < 0.05
        )
        lasso_ok = (
            xonly_lasso["failure_count"].sum() == 0
            and float(xonly_lasso["coverage_95"].mean()) >= 0.80
            and abs(float(xonly_lasso["bias"].mean())) < 0.05
        )
        lagged_unsafe = (
            not lagged_stress.empty
            and (
                float(lagged_stress["coverage_95"].mean()) < 0.80
                or abs(float(lagged_stress["bias"].mean())) >= 0.05
            )
        )
        if oracle_ok and lasso_ok and lagged_unsafe:
            diagnosis = (
                "the previous buffer-isolation failure is primarily the lagged-outcome/"
                "serial-error control design; keep it as a failure-mode stress case."
            )
        elif oracle_ok and not lasso_ok:
            diagnosis = "the x-only oracle works but Lasso fails, pointing to nuisance learning/tuning."
        elif not oracle_ok:
            diagnosis = (
                "the x-only oracle fails, pointing to fold-specific transformation, score construction, "
                "or target-definition issues."
            )
        else:
            diagnosis = "the x-only matrix is inconclusive at smoke scale."
        notes.append(f"Debug classification: {diagnosis}")
    else:
        notes.append("Debug classification could not be evaluated because x-only oracle/Lasso rows are missing.")
    return notes


def write_outputs(
    *,
    replications: pd.DataFrame,
    summary: pd.DataFrame,
    outdir: Path,
    R_requested: int,
    seed: int,
    quick: bool,
) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    replications.to_csv(outdir / "replications.csv", index=False)
    summary.to_csv(outdir / "summary.csv", index=False)

    payload = {
        "notice": SMOKE_NOTICE,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "R_requested": int(R_requested),
        "seed": int(seed),
        "quick": bool(quick),
        "summary": _json_records(summary),
    }
    with open(outdir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    report_lines = [
        "# Core DML Smoke Diagnostics",
        "",
        SMOKE_NOTICE,
        "",
        f"- Created: {payload['created_at']}",
        f"- Requested replications per setting: {R_requested}",
        f"- Seed: {seed}",
        f"- Quick mode: {quick}",
        "",
        "## Summary",
        "",
        _simple_markdown_table(
            summary[
                [
                    "scenario",
                    "setting_id",
                    "R_completed",
                    "bias",
                    "mean_se",
                    "coverage_95",
                    "mean_abs_bias_to_se",
                    "mean_demeaning_gap",
                    "failure_count",
                ]
            ]
        ),
        "",
        "## Stop-rule notes",
        "",
        *[f"- {note}" for note in _stop_rule_notes(summary)],
        "",
        "Raw replication rows are in `replications.csv`; aggregate diagnostics are in `summary.csv` and `summary.json`.",
    ]
    with open(outdir / "run_report.md", "w", encoding="utf-8") as f:
        f.write("\n".join(report_lines) + "\n")


def run_and_write(
    *,
    R: int,
    seed: int,
    outdir: Path,
    quick: bool,
    quiet: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    replications = run_smoke_study(R=R, seed=seed, quick=quick, quiet=quiet)
    summary = aggregate_summary(replications, R_requested=R)
    write_outputs(
        replications=replications,
        summary=summary,
        outdir=outdir,
        R_requested=R,
        seed=seed,
        quick=quick,
    )
    return replications, summary


def parse_args(argv: Optional[Iterable[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--R", type=int, default=None, help="Replications per setting; defaults to 20 or 3 in --quick mode.")
    parser.add_argument("--seed", type=int, default=20260702)
    parser.add_argument("--outdir", type=Path, default=None)
    parser.add_argument("--quick", action="store_true", help="Run a tiny smoke pass with smaller panels.")
    parser.add_argument("--verbose", action="store_true", help="Do not suppress estimator progress output.")
    return parser.parse_args(argv)


def main(argv: Optional[Iterable[str]] = None) -> int:
    args = parse_args(argv)
    R = int(args.R if args.R is not None else (3 if args.quick else 20))
    if R < 1:
        raise ValueError("--R must be >= 1")
    outdir = Path(args.outdir) if args.outdir is not None else _timestamped_outdir()

    print(SMOKE_NOTICE)
    print(f"Writing outputs to: {outdir}")
    _, summary = run_and_write(
        R=R,
        seed=int(args.seed),
        outdir=outdir,
        quick=bool(args.quick),
        quiet=not bool(args.verbose),
    )
    print(summary.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
