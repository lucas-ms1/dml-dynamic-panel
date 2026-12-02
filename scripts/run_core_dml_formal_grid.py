"""
Formal simulation-grid scaffold for the reusable dynamic-panel DML estimator.

This runner is designed for pre-specified Monte Carlo grids. It separates
success regimes, diagnostic/stability regimes, and stress/failure regimes.
The default R is intended for a longer run; use --quick for a dry-run.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import sys
from dataclasses import asdict, dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.run_core_dml_smoke_diagnostics import (  # noqa: E402
    DgpSpec,
    OracleStaticSpec,
    SmokeJob,
    run_one_replication,
)
from src.dml.diagnostics import (  # noqa: E402
    bias_to_se,
    score_autocorrelation,
    score_leverage_summary,
    standardized_demeaning_gap,
)
from src.dml.dml_dynamic_panel import run_dml_dynamic_panel  # noqa: E402
from src.dml.block_time_folds import make_time_folds  # noqa: E402


GRID_NOTICE = (
    "Formal grid scaffold. Quick runs are dry-runs only; R>=500 runs are needed "
    "for final Monte Carlo evidence."
)


@dataclass(frozen=True)
class OverlapSpec:
    n_units: int = 60
    n_periods: int = 32
    p: int = 12
    theta0: float = 0.5
    rho_x: float = 0.35
    high_sigma: float = 2.5
    low_sigma: float = 0.03
    high_sigma_threshold: float = 1.65


@dataclass(frozen=True)
class NonlinearFailureSpec:
    n_units: int = 60
    n_periods: int = 32
    p: int = 24
    theta0: float = 0.5
    rho_x: float = 0.25
    confound_strength: float = 2.5
    sigma_u: float = 0.6
    sigma_v: float = 0.6


@dataclass(frozen=True)
class DynamicNickellSpec:
    n_units: int = 80
    n_periods: int = 20
    theta0: float = 0.5
    phi: float = 0.55
    beta_x: float = 0.45
    beta_d_x: float = 0.35
    pi_y: float = 0.45
    rho_x: float = 0.25
    sigma_u: float = 0.8
    sigma_v: float = 0.7
    burn_in: int = 30


@dataclass(frozen=True)
class ScenarioSpec:
    scenario_family: str
    scenario_id: str
    purpose: str
    expected_role: str
    diagnostic_should_flag: str
    stop_pivot_warning: str
    dgp_settings: Dict[str, Any]
    estimator_settings: Dict[str, Any]
    implemented: bool = True
    runner: str = "smoke"
    job: Optional[SmokeJob] = None
    overlap_spec: Optional[OverlapSpec] = None
    nonlinear_spec: Optional[NonlinearFailureSpec] = None
    nickell_spec: Optional[DynamicNickellSpec] = None


SUMMARY_COLUMNS = [
    "scenario_family",
    "scenario_id",
    "estimator_setting",
    "expected_role",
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
    "estimator_label",
    "n_units_design",
    "n_periods_design",
    "phi0",
    "mean_phi_hat",
    "phi_bias",
    "mean_phi_se",
    "phi_coverage_95",
]


REQUIRED_IMPLEMENTED_FAMILIES = {
    "dgp1_oracle_linear_success",
    "dgp1_sparse_linear_success",
    "dgp2_demeaning_leakage",
    "dgp3_xonly_buffer_serial",
    "dgp3_lagged_outcome_serial_stress",
    "dgp4_nickell_dynamic_stress",
    "dgp5_nonlinear_oracle_success",
    "dgp5_nonlinear_lasso_failure",
    "dgp6_overlap_leverage_stress",
}


def _settings_from_job(job: SmokeJob) -> Dict[str, Any]:
    return {
        "demeaning": job.demeaning,
        "buffer": int(job.buffer),
        "lag_purge": int(job.lag_purge),
        "effective_buffer": int(job.buffer + job.lag_purge),
        "k_folds": int(job.k_folds),
        "learner": job.learner,
    }


def build_scenario_registry(quick: bool = False) -> List[ScenarioSpec]:
    if quick:
        base = DgpSpec(n_units=14, n_periods=12, p=6)
        serial_base = DgpSpec(n_units=14, n_periods=18, p=6)
        oracle = OracleStaticSpec(n_units=14, n_periods=12, p=6)
        overlap = OverlapSpec(n_units=16, n_periods=16, p=6)
        nonlinear_hard = NonlinearFailureSpec(n_units=18, n_periods=16, p=10)
        nickell_n = 18
        nickell_t_values = (8, 12)
        k_folds = 2
    else:
        base = DgpSpec(n_units=60, n_periods=32, p=16)
        serial_base = DgpSpec(n_units=60, n_periods=40, p=16)
        oracle = OracleStaticSpec(n_units=60, n_periods=32, p=16)
        overlap = OverlapSpec(n_units=60, n_periods=32, p=12)
        nonlinear_hard = NonlinearFailureSpec(n_units=60, n_periods=32, p=24)
        nickell_n = 80
        nickell_t_values = (8, 20, 40)
        k_folds = 4

    linear = replace(base, nonlinear=False, rho_u=0.2, rho_v=0.2, rho_x=0.25)
    leakage = replace(linear, unit_trend=True)
    xonly_serial = replace(
        serial_base,
        nonlinear=False,
        phi_y=0.0,
        pi_y=0.0,
        rho_u=0.75,
        rho_v=0.75,
        rho_x=0.65,
        include_y_lag_control=False,
    )
    lagged_serial = replace(xonly_serial, include_y_lag_control=True)
    specs: List[ScenarioSpec] = []

    oracle_job = SmokeJob(
        scenario="dgp1_oracle_linear_success",
        setting_id="oracle_known_nuisance",
        dgp=oracle,
        demeaning="oracle",
        buffer=0,
        lag_purge=0,
        k_folds=1,
        learner="oracle",
    )
    specs.append(
        ScenarioSpec(
            scenario_family="dgp1_oracle_linear_success",
            scenario_id="oracle_known_nuisance",
            purpose="Verify score and clustered variance under known linear nuisances.",
            expected_role="success",
            diagnostic_should_flag="No diagnostic should fail; bias and coverage should be benign.",
            stop_pivot_warning="Material oracle bias or severe undercoverage after code audit.",
            dgp_settings=asdict(oracle),
            estimator_settings=_settings_from_job(oracle_job),
            job=oracle_job,
        )
    )

    sparse_job = SmokeJob(
        scenario="dgp1_sparse_linear_success",
        setting_id="fold_B1_L1",
        dgp=linear,
        demeaning="fold",
        buffer=1,
        lag_purge=1,
        k_folds=k_folds,
    )
    specs.append(
        ScenarioSpec(
            scenario_family="dgp1_sparse_linear_success",
            scenario_id="fold_B1_L1",
            purpose="Check fold-specific DML in sparse linear theory-covered conditions.",
            expected_role="success",
            diagnostic_should_flag="No large bias-to-SE, leverage, or score-autocorrelation warning.",
            stop_pivot_warning="Coverage far below nominal or persistent large bias.",
            dgp_settings=asdict(linear),
            estimator_settings=_settings_from_job(sparse_job),
            job=sparse_job,
        )
    )

    for demeaning in ("fold", "global"):
        job = SmokeJob(
            scenario="dgp2_demeaning_leakage",
            setting_id=f"{demeaning}_B1_L1",
            dgp=leakage,
            demeaning=demeaning,
            buffer=1,
            lag_purge=1,
            k_folds=k_folds,
        )
        specs.append(
            ScenarioSpec(
                scenario_family="dgp2_demeaning_leakage",
                scenario_id=f"{demeaning}_B1_L1",
                purpose="Compare fold-specific and global demeaning under unit trends.",
                expected_role="diagnostic",
                diagnostic_should_flag="Standardized demeaning gap when global and fold estimates diverge.",
                stop_pivot_warning="Fold-specific estimator fails while global-only estimator appears necessary.",
                dgp_settings=asdict(leakage),
                estimator_settings=_settings_from_job(job),
                job=job,
            )
        )

    for buffer in (0, 1, 2, 4):
        job = SmokeJob(
            scenario="dgp3_xonly_buffer_serial",
            setting_id=f"fold_B{buffer}_L1",
            dgp=xonly_serial,
            demeaning="fold",
            buffer=buffer,
            lag_purge=1,
            k_folds=k_folds,
        )
        specs.append(
            ScenarioSpec(
                scenario_family="dgp3_xonly_buffer_serial",
                scenario_id=f"fold_B{buffer}_L1",
                purpose="Pure x-only serial-dependence buffer diagnostic without lagged-outcome controls.",
                expected_role="diagnostic",
                diagnostic_should_flag="Score autocorrelation and stability across B, not monotone improvement.",
                stop_pivot_warning="Oracle/sparse x-only designs show large bias across all B.",
                dgp_settings=asdict(xonly_serial),
                estimator_settings=_settings_from_job(job),
                job=job,
            )
        )

    for buffer in (0, 1, 2, 4):
        job = SmokeJob(
            scenario="dgp3_lagged_outcome_serial_stress",
            setting_id=f"fold_B{buffer}_L1",
            dgp=lagged_serial,
            demeaning="fold",
            buffer=buffer,
            lag_purge=1,
            k_folds=k_folds,
        )
        specs.append(
            ScenarioSpec(
                scenario_family="dgp3_lagged_outcome_serial_stress",
                scenario_id=f"fold_B{buffer}_L1",
                purpose="Stress case: lagged outcome controls with serially correlated errors.",
                expected_role="stress",
                diagnostic_should_flag="Bias-to-SE and coverage failure should flag unsafe design.",
                stop_pivot_warning="Do not present as safe buffer theorem evidence.",
                dgp_settings=asdict(lagged_serial),
                estimator_settings=_settings_from_job(job),
                job=job,
            )
        )

    specs.append(
        ScenarioSpec(
            scenario_family="dgp5_nonlinear_oracle_success",
            scenario_id="oracle_true_nonlinear",
            purpose="Verify the nonlinear DGP target and score using true nuisance functions.",
            expected_role="success",
            diagnostic_should_flag="No diagnostic should fail; oracle bias and coverage should be benign.",
            stop_pivot_warning="Oracle failure means the nonlinear DGP target or score construction is wrong.",
            dgp_settings=asdict(nonlinear_hard),
            estimator_settings={
                "demeaning": "fold_oracle",
                "buffer": 1,
                "lag_purge": 1,
                "effective_buffer": 2,
                "k_folds": k_folds,
                "learner": "oracle_nonlinear",
            },
            runner="nonlinear_oracle",
            nonlinear_spec=nonlinear_hard,
        )
    )

    specs.append(
        ScenarioSpec(
            scenario_family="dgp5_nonlinear_lasso_failure",
            scenario_id="fold_B1_L1",
            purpose="Stress persistent nuisance misspecification with strong nonlinear confounding and Lasso.",
            expected_role="failure",
            diagnostic_should_flag="Lasso should show bias-to-SE stress or coverage loss despite the oracle passing.",
            stop_pivot_warning="If diagnostics do not flag systematic nonlinear failures, weaken failure-mode claim.",
            dgp_settings=asdict(nonlinear_hard),
            estimator_settings={
                "demeaning": "fold",
                "buffer": 1,
                "lag_purge": 1,
                "effective_buffer": 2,
                "k_folds": k_folds,
                "learner": "lasso_fixed",
            },
            runner="nonlinear_estimator",
            nonlinear_spec=nonlinear_hard,
        )
    )

    specs.append(
        ScenarioSpec(
            scenario_family="dgp6_overlap_leverage_stress",
            scenario_id="weak_overlap_fold_B1_L1",
            purpose="Create concentrated treatment-residual score weights to test overlap/leverage diagnostics.",
            expected_role="failure",
            diagnostic_should_flag="Low effective sample share and high max score-weight share.",
            stop_pivot_warning="If leverage metrics do not distinguish this from success designs, revise diagnostics.",
            dgp_settings=asdict(overlap),
            estimator_settings={
                "demeaning": "fold",
                "buffer": 1,
                "lag_purge": 1,
                "effective_buffer": 2,
                "k_folds": k_folds,
                "learner": "lasso_fixed",
            },
            runner="overlap",
            overlap_spec=overlap,
        )
    )

    for t_val in nickell_t_values:
        nickell = DynamicNickellSpec(n_units=nickell_n, n_periods=int(t_val))
        for estimator in ("fe_ols", "within_dml", "diff_gmm"):
            settings = {
                "estimator": estimator,
                "demeaning": "fold" if estimator == "within_dml" else estimator,
                "buffer": 0 if estimator == "within_dml" else 0,
                "lag_purge": 1 if estimator == "within_dml" else 0,
                "effective_buffer": 1 if estimator == "within_dml" else 0,
                "k_folds": min(k_folds, max(2, int(t_val) // 4)) if estimator == "within_dml" else 1,
                "learner": "lasso_fixed" if estimator == "within_dml" else estimator,
            }
            specs.append(
                ScenarioSpec(
                    scenario_family="dgp4_nickell_dynamic_stress",
                    scenario_id=f"T{int(t_val)}_{estimator}",
                    purpose=(
                        "Low-dimensional dynamic-panel stress: treatment is predetermined "
                        "through lagged outcome, so within estimators face short-T dynamic bias; "
                        "difference IV/GMM is included only as a benchmark."
                    ),
                    expected_role="stress",
                    diagnostic_should_flag=(
                        "Short T should show dynamic bias or instability; larger T should reduce "
                        "within-estimator dynamic stress."
                    ),
                    stop_pivot_warning=(
                        "If the short-T dynamic stress is not visible, weaken the Nickell caution "
                        "or revisit the DGP."
                    ),
                    dgp_settings=asdict(nickell),
                    estimator_settings=settings,
                    runner="nickell",
                    nickell_spec=nickell,
                )
            )
    return specs


def design_table(specs: List[ScenarioSpec]) -> pd.DataFrame:
    rows = []
    for spec in specs:
        rows.append(
            {
                "scenario_family": spec.scenario_family,
                "scenario_id": spec.scenario_id,
                "implemented": bool(spec.implemented),
                "purpose": spec.purpose,
                "expected_role": spec.expected_role,
                "dgp_settings": json.dumps(spec.dgp_settings, sort_keys=True),
                "estimator_settings": json.dumps(spec.estimator_settings, sort_keys=True),
                "diagnostic_should_flag": spec.diagnostic_should_flag,
                "stop_pivot_warning": spec.stop_pivot_warning,
            }
        )
    return pd.DataFrame(rows)


def _stable_seed(base_seed: int, scenario_family: str, scenario_id: str, rep: int) -> int:
    offset = sum(ord(ch) for ch in f"{scenario_family}:{scenario_id}") % 1000
    return int(base_seed + 1009 * int(rep) + offset)


def _generate_dynamic_nickell_panel(spec: DynamicNickellSpec, seed: int) -> tuple[pd.DataFrame, List[str], float]:
    """
    Low-dimensional dynamic panel with predetermined treatment.

    D_it depends on Y_i,t-1, so within estimators face a short-T dynamic-panel
    stress. The difference-IV benchmark instruments Delta Y_i,t-1 and Delta D_it
    with Y_i,t-2 and D_i,t-2, respectively.
    """
    rng = np.random.default_rng(seed)
    n_units = int(spec.n_units)
    n_periods = int(spec.n_periods)
    total_periods = int(spec.burn_in) + n_periods

    alpha = rng.normal(scale=0.8, size=n_units)
    gamma = rng.normal(scale=0.6, size=n_units)
    x = np.zeros((n_units, total_periods), dtype=float)
    y = np.zeros((n_units, total_periods), dtype=float)
    d = np.zeros((n_units, total_periods), dtype=float)
    u = rng.normal(scale=float(spec.sigma_u), size=(n_units, total_periods))
    v = rng.normal(scale=float(spec.sigma_v), size=(n_units, total_periods))

    for i in range(n_units):
        y_prev = rng.normal(scale=1.0)
        x_prev = rng.normal(scale=1.0)
        for tt in range(total_periods):
            x_it = float(spec.rho_x) * x_prev + rng.normal(scale=1.0)
            d_it = float(spec.pi_y) * y_prev + float(spec.beta_d_x) * x_it + gamma[i] + v[i, tt]
            y_it = (
                float(spec.theta0) * d_it
                + float(spec.phi) * y_prev
                + float(spec.beta_x) * x_it
                + alpha[i]
                + u[i, tt]
            )
            x[i, tt] = x_it
            d[i, tt] = d_it
            y[i, tt] = y_it
            x_prev = x_it
            y_prev = y_it

    start = int(spec.burn_in)
    dates = pd.date_range("2000-01-01", periods=n_periods, freq="MS")
    rows: List[Dict[str, Any]] = []
    for i in range(n_units):
        for t in range(n_periods):
            tt = start + t
            rows.append(
                {
                    "unit": i,
                    "date": dates[t],
                    "t": t,
                    "y": y[i, tt],
                    "d": d[i, tt],
                    "x": x[i, tt],
                    "y_lag1": y[i, tt - 1],
                    "d_lag1": d[i, tt - 1],
                    "x_lag1": x[i, tt - 1],
                    "y_lag2": y[i, tt - 2],
                    "d_lag2": d[i, tt - 2],
                    "x_lag2": x[i, tt - 2],
                }
            )
    return pd.DataFrame(rows), ["y_lag1", "x"], float(spec.theta0)


def _clustered_linear_cov(X: np.ndarray, residual: np.ndarray, units: np.ndarray) -> np.ndarray:
    xtx_inv = np.linalg.pinv(X.T @ X)
    uniq, inv = np.unique(units, return_inverse=True)
    meat = np.zeros((X.shape[1], X.shape[1]), dtype=float)
    for idx in range(len(uniq)):
        mask = inv == idx
        score = X[mask].T @ residual[mask]
        meat += np.outer(score, score)
    cov = xtx_inv @ meat @ xtx_inv
    if len(uniq) > 1:
        cov *= float(len(uniq) / (len(uniq) - 1))
    return cov


def _within_transform(values: np.ndarray, units: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    out = np.empty_like(values, dtype=float)
    for unit in np.unique(units):
        mask = units == unit
        out[mask] = values[mask] - np.nanmean(values[mask], axis=0)
    return out


def _iv_2sls_cluster(
    y: np.ndarray,
    X: np.ndarray,
    Z: np.ndarray,
    units: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    ztz_inv = np.linalg.pinv(Z.T @ Z)
    xz = X.T @ Z
    bread = xz @ ztz_inv @ xz.T
    bread_inv = np.linalg.pinv(bread)
    beta = bread_inv @ xz @ ztz_inv @ Z.T @ y
    resid = y - X @ beta

    uniq, inv = np.unique(units, return_inverse=True)
    meat_z = np.zeros((Z.shape[1], Z.shape[1]), dtype=float)
    for idx in range(len(uniq)):
        mask = inv == idx
        score_z = Z[mask].T @ resid[mask]
        meat_z += np.outer(score_z, score_z)
    middle = xz @ ztz_inv @ meat_z @ ztz_inv @ xz.T
    cov = bread_inv @ middle @ bread_inv
    if len(uniq) > 1:
        cov *= float(len(uniq) / (len(uniq) - 1))
    se = np.sqrt(np.maximum(np.diag(cov), 0.0))
    return beta, se


def _base_nickell_row(spec: ScenarioSpec, rep: int, seed: int) -> Dict[str, Any]:
    if spec.nickell_spec is None:
        raise ValueError("DGP4 scenario missing nickell_spec")
    settings = spec.estimator_settings
    return {
        "scenario_family": spec.scenario_family,
        "scenario_id": spec.scenario_id,
        "estimator_setting": spec.scenario_id,
        "estimator_label": str(settings["estimator"]),
        "expected_role": spec.expected_role,
        "rep": int(rep),
        "seed": int(seed),
        "theta0": float(spec.nickell_spec.theta0),
        "phi0": float(spec.nickell_spec.phi),
        "demeaning": str(settings["demeaning"]),
        "buffer": int(settings["buffer"]),
        "lag_purge": int(settings["lag_purge"]),
        "effective_buffer": int(settings["effective_buffer"]),
        "n_units_design": int(spec.nickell_spec.n_units),
        "n_periods_design": int(spec.nickell_spec.n_periods),
        "success": False,
        "error": "",
    }


def _finish_nickell_row(
    row: Dict[str, Any],
    *,
    theta_hat: float,
    theta_se: float,
    theta0: float,
    phi_hat: float = np.nan,
    phi_se: float = np.nan,
    phi0: float = np.nan,
    n_obs: int,
    n_units: int,
    n_periods: int,
) -> Dict[str, Any]:
    theta_diag = bias_to_se(theta_hat, theta0, theta_se)
    row.update(
        {
            "success": bool(np.isfinite(theta_hat) and np.isfinite(theta_se)),
            "theta_hat": float(theta_hat),
            "se": float(theta_se),
            "coverage_95": float(abs(float(theta_hat) - float(theta0)) <= 1.96 * float(theta_se))
            if np.isfinite(theta_se)
            else np.nan,
            "bias_to_se": float(theta_diag["value"]),
            "abs_bias_to_se": float(theta_diag["abs_value"]),
            "bias_to_se_flag": str(theta_diag["flag"]),
            "score_autocorr_lag1": np.nan,
            "effective_sample_share": np.nan,
            "max_score_weight_share": np.nan,
            "n_obs": int(n_obs),
            "n_units": int(n_units),
            "n_periods": int(n_periods),
            "demeaning_gap": np.nan,
            "abs_demeaning_gap": np.nan,
            "demeaning_gap_flag": "",
            "phi_hat": float(phi_hat) if np.isfinite(phi_hat) else np.nan,
            "phi_se": float(phi_se) if np.isfinite(phi_se) else np.nan,
            "phi_coverage_95": (
                float(abs(float(phi_hat) - float(phi0)) <= 1.96 * float(phi_se))
                if np.isfinite(phi_hat) and np.isfinite(phi_se) and np.isfinite(phi0)
                else np.nan
            ),
        }
    )
    return row


def _run_nickell_replication(
    spec: ScenarioSpec,
    rep: int,
    base_seed: int,
    *,
    quiet: bool = True,
) -> Dict[str, Any]:
    seed = _stable_seed(base_seed, spec.scenario_family, spec.scenario_id, rep)
    row = _base_nickell_row(spec, rep, seed)
    settings = spec.estimator_settings
    estimator = str(settings["estimator"])

    try:
        if spec.nickell_spec is None:
            raise ValueError("DGP4 scenario missing nickell_spec")
        df, _, theta0 = _generate_dynamic_nickell_panel(spec.nickell_spec, seed)
        phi0 = float(spec.nickell_spec.phi)
        n_units = int(df["unit"].nunique())
        n_periods = int(df["date"].nunique())

        if estimator == "fe_ols":
            work = df[df["t"] >= 1].copy()
            units = work["unit"].to_numpy()
            y = _within_transform(work[["y"]].to_numpy(), units).ravel()
            X = _within_transform(work[["d", "y_lag1", "x"]].to_numpy(), units)
            beta = np.linalg.pinv(X.T @ X) @ X.T @ y
            resid = y - X @ beta
            cov = _clustered_linear_cov(X, resid, units)
            se = np.sqrt(np.maximum(np.diag(cov), 0.0))
            return _finish_nickell_row(
                row,
                theta_hat=float(beta[0]),
                theta_se=float(se[0]),
                theta0=theta0,
                phi_hat=float(beta[1]),
                phi_se=float(se[1]),
                phi0=phi0,
                n_obs=int(len(work)),
                n_units=n_units,
                n_periods=n_periods,
            )

        if estimator == "diff_gmm":
            work = df.sort_values(["unit", "t"]).copy()
            for col in ["y", "d", "x", "y_lag1"]:
                work[f"d_{col}"] = work.groupby("unit")[col].diff()
            iv = work[work["t"] >= 2].dropna(subset=["d_y", "d_d", "d_x", "d_y_lag1", "y_lag2", "d_lag2"]).copy()
            y = iv["d_y"].to_numpy(dtype=float)
            X = iv[["d_d", "d_y_lag1", "d_x"]].to_numpy(dtype=float)
            Z = iv[["d_lag2", "y_lag2", "d_x"]].to_numpy(dtype=float)
            beta, se = _iv_2sls_cluster(y, X, Z, iv["unit"].to_numpy())
            return _finish_nickell_row(
                row,
                theta_hat=float(beta[0]),
                theta_se=float(se[0]),
                theta0=theta0,
                phi_hat=float(beta[1]),
                phi_se=float(se[1]),
                phi0=phi0,
                n_obs=int(len(iv)),
                n_units=n_units,
                n_periods=n_periods,
            )

        if estimator == "within_dml":
            kwargs = {
                "df": df,
                "unit_col": "unit",
                "time_col": "date",
                "y_col": "y",
                "d_col": "d",
                "w_cols": ["y_lag1", "x"],
                "k_folds": int(settings["k_folds"]),
                "buffer_periods": int(settings["buffer"]),
                "lag_purge_periods": int(settings["lag_purge"]),
                "demeaning": "fold",
                "learner": "lasso_fixed",
                "lasso_alpha_y": 0.001,
                "lasso_alpha_d": 0.001,
                "lasso_max_iter": 1500,
                "standardize": True,
                "impute": True,
                "seed": int(seed),
                "progress_prefix": f"{spec.scenario_family}:{spec.scenario_id}",
                "return_residuals": True,
            }
            if quiet:
                with contextlib.redirect_stdout(io.StringIO()):
                    result = run_dml_dynamic_panel(**kwargs)
            else:
                result = run_dml_dynamic_panel(**kwargs)
            residuals = result["residuals"]
            acf = score_autocorrelation(residuals, max_lag=1)
            leverage = score_leverage_summary(residuals)
            out = _finish_nickell_row(
                row,
                theta_hat=float(result["theta_hat"]),
                theta_se=float(result["se"]),
                theta0=theta0,
                n_obs=int(result["n_obs"]),
                n_units=int(result["n_units"]),
                n_periods=int(result["n_periods"]),
            )
            out["score_autocorr_lag1"] = float(acf.loc[acf["lag"] == 1, "autocorrelation"].iloc[0])
            out["effective_sample_share"] = float(leverage["effective_sample_share"])
            out["max_score_weight_share"] = float(leverage["max_weight_share"])
            return out

        raise ValueError(f"Unknown DGP4 estimator: {estimator}")
    except Exception as exc:
        row.update(_failure_payload(exc))
        return row


def _generate_overlap_panel(spec: OverlapSpec, seed: int) -> tuple[pd.DataFrame, List[str], float]:
    rng = np.random.default_rng(seed)
    n_units = int(spec.n_units)
    n_periods = int(spec.n_periods)
    p = int(spec.p)

    alpha = rng.normal(scale=0.6, size=n_units)
    gamma = rng.normal(scale=0.5, size=n_units)
    beta_g = np.zeros(p, dtype=float)
    beta_m = np.zeros(p, dtype=float)
    beta_g[: min(4, p)] = [0.45, -0.30, 0.20, -0.15][: min(4, p)]
    beta_m[: min(4, p)] = [0.40, 0.25, -0.25, 0.15][: min(4, p)]

    x = np.zeros((n_units, n_periods, p), dtype=float)
    for i in range(n_units):
        for t in range(n_periods):
            shock = rng.normal(size=p)
            x[i, t, :] = shock if t == 0 else float(spec.rho_x) * x[i, t - 1, :] + shock

    g = np.einsum("itp,p->it", x, beta_g)
    m = np.einsum("itp,p->it", x, beta_m)
    high_sigma = x[:, :, 0] > float(spec.high_sigma_threshold)
    sigma = np.where(high_sigma, float(spec.high_sigma), float(spec.low_sigma))
    v = sigma * rng.normal(size=(n_units, n_periods))
    u = rng.normal(scale=0.7, size=(n_units, n_periods))
    d = m + gamma[:, None] + v
    y = float(spec.theta0) * d + g + alpha[:, None] + u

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
                "sigma_d": sigma[i, t],
                "high_sigma": bool(high_sigma[i, t]),
            }
            for j in range(p):
                row[f"x{j}"] = x[i, t, j]
            rows.append(row)
    df = pd.DataFrame(rows)
    return df, [f"x{j}" for j in range(p)], float(spec.theta0)


def _hard_nonlinear_components(x: np.ndarray, strength: float) -> tuple[np.ndarray, np.ndarray]:
    h1 = np.sin(1.4 * x[..., 0])
    h2 = x[..., 1] * x[..., 2]
    h3 = (x[..., 3] > 0).astype(float) - 0.5
    h4 = x[..., 4] ** 2 - 1.0
    h5 = np.cos(x[..., 5] + 0.5 * x[..., 6])
    h6 = ((x[..., 7] * x[..., 8]) > 0).astype(float) - 0.5
    m = strength * (0.95 * h1 + 0.85 * h2 + 0.80 * h3 + 0.75 * h4 - 0.65 * h5 + 0.55 * h6)
    g = strength * (0.85 * h1 + 0.75 * h2 + 0.90 * h3 + 0.70 * h4 - 0.55 * h5 + 0.45 * h6)
    return g, m


def _generate_nonlinear_failure_panel(
    spec: NonlinearFailureSpec,
    seed: int,
) -> tuple[pd.DataFrame, List[str], float]:
    rng = np.random.default_rng(seed)
    n_units = int(spec.n_units)
    n_periods = int(spec.n_periods)
    p = int(spec.p)
    if p < 9:
        raise ValueError("NonlinearFailureSpec requires p >= 9")

    alpha = rng.normal(scale=0.7, size=n_units)
    gamma = rng.normal(scale=0.5, size=n_units)
    x = np.zeros((n_units, n_periods, p), dtype=float)
    for i in range(n_units):
        for t in range(n_periods):
            shock = rng.normal(size=p)
            x[i, t, :] = shock if t == 0 else float(spec.rho_x) * x[i, t - 1, :] + shock

    g0, m0 = _hard_nonlinear_components(x, strength=float(spec.confound_strength))
    v = rng.normal(scale=float(spec.sigma_v), size=(n_units, n_periods))
    u = rng.normal(scale=float(spec.sigma_u), size=(n_units, n_periods))
    d = m0 + gamma[:, None] + v
    y = float(spec.theta0) * d + g0 + alpha[:, None] + u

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
                "_g0": g0[i, t],
                "_m0": m0[i, t],
                "_u": u[i, t],
                "_v": v[i, t],
            }
            for j in range(p):
                row[f"x{j}"] = x[i, t, j]
            rows.append(row)
    df = pd.DataFrame(rows)
    return df, [f"x{j}" for j in range(p)], float(spec.theta0)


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


def _run_nonlinear_oracle_replication(
    spec: ScenarioSpec,
    rep: int,
    base_seed: int,
) -> Dict[str, Any]:
    if spec.nonlinear_spec is None:
        raise ValueError("nonlinear oracle scenario missing nonlinear_spec")

    seed = _stable_seed(base_seed, spec.scenario_family, spec.scenario_id, rep)
    settings = spec.estimator_settings
    row: Dict[str, Any] = {
        "scenario_family": spec.scenario_family,
        "scenario_id": spec.scenario_id,
        "estimator_setting": spec.scenario_id,
        "expected_role": spec.expected_role,
        "rep": int(rep),
        "seed": int(seed),
        "theta0": float(spec.nonlinear_spec.theta0),
        "demeaning": str(settings["demeaning"]),
        "buffer": int(settings["buffer"]),
        "lag_purge": int(settings["lag_purge"]),
        "effective_buffer": int(settings["effective_buffer"]),
        "success": False,
        "error": "",
    }

    try:
        df, _, theta0 = _generate_nonlinear_failure_panel(spec.nonlinear_spec, seed)
        unique_dates = sorted(df["date"].unique())
        folds = make_time_folds(
            unique_dates,
            k=int(settings["k_folds"]),
            buffer=int(settings["buffer"]),
            lag_purge=int(settings["lag_purge"]),
        )

        y_tilde_parts: List[np.ndarray] = []
        d_tilde_parts: List[np.ndarray] = []
        unit_parts: List[np.ndarray] = []
        time_parts: List[np.ndarray] = []
        fold_parts: List[np.ndarray] = []
        for fold_idx, fold in enumerate(folds, start=1):
            train_mask = df["date"].isin(fold["train_dates"])
            test_mask = df["date"].isin(fold["test_dates"])
            train_means = df.loc[train_mask].groupby("unit")[["_u", "_v"]].mean()
            test = df.loc[test_mask, ["unit", "date", "_u", "_v"]].copy()
            mean_pos = train_means.index.get_indexer(test["unit"])
            valid = mean_pos >= 0
            if not bool(np.all(valid)):
                test = test.loc[valid].copy()
                mean_pos = mean_pos[valid]
            means = train_means.to_numpy()[mean_pos]
            u_tilde = test["_u"].to_numpy(dtype=float) - means[:, 0]
            d_tilde = test["_v"].to_numpy(dtype=float) - means[:, 1]
            y_tilde = float(theta0) * d_tilde + u_tilde
            y_tilde_parts.append(y_tilde)
            d_tilde_parts.append(d_tilde)
            unit_parts.append(test["unit"].to_numpy())
            time_parts.append(test["date"].to_numpy())
            fold_parts.append(np.full(len(test), fold_idx, dtype=int))

        y_tilde = np.concatenate(y_tilde_parts)
        d_tilde = np.concatenate(d_tilde_parts)
        units = np.concatenate(unit_parts)
        times = np.concatenate(time_parts)
        residual_folds = np.concatenate(fold_parts)
        theta_hat = float(np.sum(d_tilde * y_tilde) / np.sum(d_tilde ** 2))
        se = _clustered_score_se(y_tilde, d_tilde, units, theta_hat)
        residuals = pd.DataFrame({
            "unit": units,
            "time": times,
            "fold": residual_folds,
            "y_tilde": y_tilde,
            "d_tilde": d_tilde,
        })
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
                "n_units": int(len(np.unique(units))),
                "n_periods": int(len(unique_dates)),
                "demeaning_gap": np.nan,
                "abs_demeaning_gap": np.nan,
                "demeaning_gap_flag": "",
            }
        )
    except Exception as exc:
        row.update(_failure_payload(exc))
    return row


def _run_nonlinear_estimator_replication(
    spec: ScenarioSpec,
    rep: int,
    base_seed: int,
    *,
    quiet: bool = True,
) -> Dict[str, Any]:
    if spec.nonlinear_spec is None:
        raise ValueError("nonlinear estimator scenario missing nonlinear_spec")

    seed = _stable_seed(base_seed, spec.scenario_family, spec.scenario_id, rep)
    settings = spec.estimator_settings
    row: Dict[str, Any] = {
        "scenario_family": spec.scenario_family,
        "scenario_id": spec.scenario_id,
        "estimator_setting": spec.scenario_id,
        "expected_role": spec.expected_role,
        "rep": int(rep),
        "seed": int(seed),
        "theta0": float(spec.nonlinear_spec.theta0),
        "demeaning": str(settings["demeaning"]),
        "buffer": int(settings["buffer"]),
        "lag_purge": int(settings["lag_purge"]),
        "effective_buffer": int(settings["effective_buffer"]),
        "success": False,
        "error": "",
    }

    try:
        df, w_cols, theta0 = _generate_nonlinear_failure_panel(spec.nonlinear_spec, seed)
        kwargs = {
            "df": df,
            "unit_col": "unit",
            "time_col": "date",
            "y_col": "y",
            "d_col": "d",
            "w_cols": w_cols,
            "k_folds": int(settings["k_folds"]),
            "buffer_periods": int(settings["buffer"]),
            "lag_purge_periods": int(settings["lag_purge"]),
            "demeaning": str(settings["demeaning"]),
            "learner": str(settings["learner"]),
            "lasso_alpha_y": 0.01,
            "lasso_alpha_d": 0.01,
            "lasso_max_iter": 1500,
            "standardize": True,
            "impute": True,
            "seed": int(seed),
            "progress_prefix": f"{spec.scenario_family}:{spec.scenario_id}",
            "return_residuals": True,
        }
        if quiet:
            with contextlib.redirect_stdout(io.StringIO()):
                result = run_dml_dynamic_panel(**kwargs)
        else:
            result = run_dml_dynamic_panel(**kwargs)

        residuals = result["residuals"]
        acf = score_autocorrelation(residuals, max_lag=1)
        leverage = score_leverage_summary(residuals)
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
                "score_autocorr_lag1": float(acf.loc[acf["lag"] == 1, "autocorrelation"].iloc[0]),
                "effective_sample_share": float(leverage["effective_sample_share"]),
                "max_score_weight_share": float(leverage["max_weight_share"]),
                "n_obs": int(result["n_obs"]),
                "n_units": int(result["n_units"]),
                "n_periods": int(result["n_periods"]),
                "demeaning_gap": np.nan,
                "abs_demeaning_gap": np.nan,
                "demeaning_gap_flag": "",
            }
        )
    except Exception as exc:
        row.update(_failure_payload(exc))
    return row


def _run_overlap_replication(
    spec: ScenarioSpec,
    rep: int,
    base_seed: int,
    *,
    quiet: bool = True,
) -> Dict[str, Any]:
    if spec.overlap_spec is None:
        raise ValueError("overlap scenario missing overlap_spec")

    seed = _stable_seed(base_seed, spec.scenario_family, spec.scenario_id, rep)
    settings = spec.estimator_settings
    row: Dict[str, Any] = {
        "scenario_family": spec.scenario_family,
        "scenario_id": spec.scenario_id,
        "estimator_setting": spec.scenario_id,
        "expected_role": spec.expected_role,
        "rep": int(rep),
        "seed": int(seed),
        "theta0": float(spec.overlap_spec.theta0),
        "demeaning": str(settings["demeaning"]),
        "buffer": int(settings["buffer"]),
        "lag_purge": int(settings["lag_purge"]),
        "effective_buffer": int(settings["effective_buffer"]),
        "success": False,
        "error": "",
    }

    try:
        df, w_cols, theta0 = _generate_overlap_panel(spec.overlap_spec, seed)
        kwargs = {
            "df": df,
            "unit_col": "unit",
            "time_col": "date",
            "y_col": "y",
            "d_col": "d",
            "w_cols": w_cols,
            "k_folds": int(settings["k_folds"]),
            "buffer_periods": int(settings["buffer"]),
            "lag_purge_periods": int(settings["lag_purge"]),
            "demeaning": str(settings["demeaning"]),
            "learner": str(settings["learner"]),
            "lasso_alpha_y": 0.01,
            "lasso_alpha_d": 0.01,
            "lasso_max_iter": 1500,
            "standardize": True,
            "impute": True,
            "seed": int(seed),
            "progress_prefix": f"{spec.scenario_family}:{spec.scenario_id}",
            "return_residuals": True,
        }
        if quiet:
            with contextlib.redirect_stdout(io.StringIO()):
                result = run_dml_dynamic_panel(**kwargs)
        else:
            result = run_dml_dynamic_panel(**kwargs)

        residuals = result["residuals"]
        acf = score_autocorrelation(residuals, max_lag=1)
        leverage = score_leverage_summary(residuals)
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
                "score_autocorr_lag1": float(acf.loc[acf["lag"] == 1, "autocorrelation"].iloc[0]),
                "effective_sample_share": float(leverage["effective_sample_share"]),
                "max_score_weight_share": float(leverage["max_weight_share"]),
                "n_obs": int(result["n_obs"]),
                "n_units": int(result["n_units"]),
                "n_periods": int(result["n_periods"]),
                "demeaning_gap": np.nan,
                "abs_demeaning_gap": np.nan,
                "demeaning_gap_flag": "",
                "high_sigma_share": float(df["high_sigma"].mean()),
            }
        )
    except Exception as exc:
        row.update(_failure_payload(exc))
    return row


def _failure_payload(exc: Exception) -> Dict[str, Any]:
    return {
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


def _augment_smoke_row(row: Dict[str, Any], spec: ScenarioSpec) -> Dict[str, Any]:
    out = dict(row)
    out["scenario_family"] = spec.scenario_family
    out["scenario_id"] = spec.scenario_id
    out["estimator_setting"] = spec.scenario_id
    out["expected_role"] = spec.expected_role
    out["buffer"] = int(out.get("buffer", spec.estimator_settings.get("buffer", 0)))
    out["lag_purge"] = int(out.get("lag_purge", spec.estimator_settings.get("lag_purge", 0)))
    out["effective_buffer"] = int(out.get("effective_buffer", out["buffer"] + out["lag_purge"]))
    out["demeaning"] = str(out.get("demeaning", spec.estimator_settings.get("demeaning", "")))
    return out


def run_spec_replication(
    spec: ScenarioSpec,
    rep: int,
    seed: int,
    *,
    quiet: bool = True,
) -> Dict[str, Any]:
    if not spec.implemented:
        raise ValueError(f"Scenario is pending and cannot be run: {spec.scenario_family}")
    if spec.runner == "overlap":
        return _run_overlap_replication(spec, rep=rep, base_seed=seed, quiet=quiet)
    if spec.runner == "nonlinear_oracle":
        return _run_nonlinear_oracle_replication(spec, rep=rep, base_seed=seed)
    if spec.runner == "nonlinear_estimator":
        return _run_nonlinear_estimator_replication(spec, rep=rep, base_seed=seed, quiet=quiet)
    if spec.runner == "nickell":
        return _run_nickell_replication(spec, rep=rep, base_seed=seed, quiet=quiet)
    if spec.job is None:
        raise ValueError(f"Implemented scenario missing SmokeJob: {spec.scenario_family}")
    row = run_one_replication(spec.job, rep=rep, base_seed=seed, quiet=quiet)
    return _augment_smoke_row(row, spec)


def _attach_demeaning_gaps(rows: List[Dict[str, Any]]) -> None:
    by_key: Dict[tuple[str, int], Dict[str, Dict[str, Any]]] = {}
    for row in rows:
        if row.get("scenario_family") != "dgp2_demeaning_leakage" or not row.get("success", False):
            continue
        key = (str(row["scenario_family"]), int(row["rep"]))
        by_key.setdefault(key, {})[str(row.get("demeaning"))] = row

    for rep_rows in by_key.values():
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


def select_scenarios(specs: List[ScenarioSpec], scenario_filter: Optional[str]) -> List[ScenarioSpec]:
    if scenario_filter is None or str(scenario_filter).strip() == "":
        return specs
    requested = {part.strip() for part in str(scenario_filter).split(",") if part.strip()}
    selected = [
        spec for spec in specs
        if spec.scenario_family in requested or spec.scenario_id in requested
    ]
    missing = sorted(requested - {s.scenario_family for s in selected} - {s.scenario_id for s in selected})
    if missing:
        raise ValueError(f"Unknown scenario filter entries: {missing}")
    return selected


def run_grid(
    *,
    R: int,
    seed: int,
    quick: bool = False,
    scenario_filter: Optional[str] = None,
    quiet: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    specs = select_scenarios(build_scenario_registry(quick=quick), scenario_filter)
    runnable = [spec for spec in specs if spec.implemented]
    rows: List[Dict[str, Any]] = []
    for rep in range(int(R)):
        rep_rows = [
            run_spec_replication(spec, rep=rep, seed=seed, quiet=quiet)
            for spec in runnable
        ]
        _attach_demeaning_gaps(rep_rows)
        rows.extend(rep_rows)
    replications = pd.DataFrame(rows)
    summary = aggregate_summary(replications, R_requested=R)
    return replications, summary, design_table(specs)


def aggregate_summary(replications: pd.DataFrame, R_requested: int) -> pd.DataFrame:
    group_cols = [
        "scenario_family",
        "scenario_id",
        "estimator_setting",
        "expected_role",
        "demeaning",
        "buffer",
        "lag_purge",
        "effective_buffer",
    ]
    rows: List[Dict[str, Any]] = []
    if replications.empty:
        return pd.DataFrame(columns=SUMMARY_COLUMNS)
    for keys, group in replications.groupby(group_cols, dropna=False, sort=False):
        success = group[group["success"].astype(bool)].copy()
        theta0 = float(group["theta0"].dropna().iloc[0]) if group["theta0"].notna().any() else np.nan
        mean_theta = float(success["theta_hat"].mean()) if not success.empty else np.nan
        phi0 = float(group["phi0"].dropna().iloc[0]) if "phi0" in group.columns and group["phi0"].notna().any() else np.nan
        mean_phi = float(success["phi_hat"].mean()) if "phi_hat" in success.columns and success["phi_hat"].notna().any() else np.nan
        rows.append(
            {
                "scenario_family": keys[0],
                "scenario_id": keys[1],
                "estimator_setting": keys[2],
                "expected_role": keys[3],
                "demeaning": keys[4],
                "buffer": int(keys[5]),
                "lag_purge": int(keys[6]),
                "effective_buffer": int(keys[7]),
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
                "estimator_label": str(success["estimator_label"].dropna().iloc[0])
                if "estimator_label" in success.columns and success["estimator_label"].notna().any()
                else str(keys[2]),
                "n_units_design": int(group["n_units_design"].dropna().iloc[0])
                if "n_units_design" in group.columns and group["n_units_design"].notna().any()
                else np.nan,
                "n_periods_design": int(group["n_periods_design"].dropna().iloc[0])
                if "n_periods_design" in group.columns and group["n_periods_design"].notna().any()
                else np.nan,
                "phi0": phi0,
                "mean_phi_hat": mean_phi,
                "phi_bias": float(mean_phi - phi0) if np.isfinite(mean_phi) and np.isfinite(phi0) else np.nan,
                "mean_phi_se": float(success["phi_se"].mean())
                if "phi_se" in success.columns and success["phi_se"].notna().any()
                else np.nan,
                "phi_coverage_95": float(success["phi_coverage_95"].mean())
                if "phi_coverage_95" in success.columns and success["phi_coverage_95"].notna().any()
                else np.nan,
            }
        )
    return pd.DataFrame(rows, columns=SUMMARY_COLUMNS)


def _timestamped_outdir() -> Path:
    return PROJECT_ROOT / "outputs" / "simulations" / "core_grid" / datetime.now().strftime("%Y%m%d_%H%M%S")


def _json_records(df: pd.DataFrame) -> List[Dict[str, Any]]:
    return json.loads(df.to_json(orient="records"))


def _markdown_table(df: pd.DataFrame) -> str:
    if df.empty:
        return "(no rows)"
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |"]
    lines.append("| " + " | ".join(["---"] * len(cols)) + " |")
    for _, row in df.iterrows():
        vals = []
        for col in cols:
            val = row[col]
            if isinstance(val, float):
                vals.append("" if not np.isfinite(val) else f"{val:.4g}")
            else:
                vals.append(str(val))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def write_outputs(
    *,
    replications: pd.DataFrame,
    summary: pd.DataFrame,
    design: pd.DataFrame,
    outdir: Path,
    R_requested: int,
    seed: int,
    quick: bool,
    scenario_filter: Optional[str],
) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    replications.to_csv(outdir / "replications.csv", index=False)
    summary.to_csv(outdir / "summary.csv", index=False)

    implemented = sorted(design.loc[design["implemented"], "scenario_family"].unique().tolist())
    pending = sorted(design.loc[~design["implemented"], "scenario_family"].unique().tolist())
    manifest = {
        "notice": GRID_NOTICE,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "R_requested": int(R_requested),
        "seed": int(seed),
        "quick": bool(quick),
        "scenario_filter": scenario_filter,
        "implemented_families": implemented,
        "pending_families": pending,
        "design_table": _json_records(design),
    }
    with open(outdir / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    payload = {
        "notice": GRID_NOTICE,
        "created_at": manifest["created_at"],
        "R_requested": int(R_requested),
        "seed": int(seed),
        "quick": bool(quick),
        "summary": _json_records(summary),
    }
    with open(outdir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    report_summary = summary[
        [
            "scenario_family",
            "scenario_id",
            "estimator_label",
            "expected_role",
            "n_periods_design",
            "R_completed",
            "bias",
            "mean_se",
            "coverage_95",
            "phi_bias",
            "phi_coverage_95",
            "mean_effective_sample_share",
            "mean_max_score_weight_share",
            "mean_demeaning_gap",
            "failure_count",
        ]
    ] if not summary.empty else summary
    design_short = design[
        [
            "scenario_family",
            "scenario_id",
            "implemented",
            "expected_role",
            "purpose",
            "diagnostic_should_flag",
            "stop_pivot_warning",
        ]
    ]
    report = [
        "# Core DML Formal Grid",
        "",
        GRID_NOTICE,
        "",
        f"- Created: {manifest['created_at']}",
        f"- Requested replications per setting: {R_requested}",
        f"- Seed: {seed}",
        f"- Quick mode: {quick}",
        f"- Scenario filter: {scenario_filter or '(all)'}",
        "",
        "## Implemented Families",
        "",
        ", ".join(implemented) if implemented else "(none)",
        "",
        "## Pending Families",
        "",
        ", ".join(pending) if pending else "(none)",
        "",
        "## Summary",
        "",
        _markdown_table(report_summary),
        "",
        "## Preanalysis Design Table",
        "",
        _markdown_table(design_short),
        "",
        "Raw replication rows are in `replications.csv`; aggregate diagnostics are in `summary.csv` and `summary.json`; design metadata is in `manifest.json`.",
    ]
    with open(outdir / "run_report.md", "w", encoding="utf-8") as f:
        f.write("\n".join(report) + "\n")


def run_and_write(
    *,
    R: int,
    seed: int,
    outdir: Path,
    quick: bool,
    scenario_filter: Optional[str],
    quiet: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    replications, summary, design = run_grid(
        R=R,
        seed=seed,
        quick=quick,
        scenario_filter=scenario_filter,
        quiet=quiet,
    )
    write_outputs(
        replications=replications,
        summary=summary,
        design=design,
        outdir=outdir,
        R_requested=R,
        seed=seed,
        quick=quick,
        scenario_filter=scenario_filter,
    )
    return replications, summary, design


def parse_args(argv: Optional[Iterable[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--R", type=int, default=None, help="Replications per setting; defaults to 500 or 2 in --quick mode.")
    parser.add_argument("--seed", type=int, default=20260702)
    parser.add_argument("--outdir", type=Path, default=None)
    parser.add_argument("--quick", action="store_true", help="Run tiny dry-run dimensions and replications.")
    parser.add_argument("--scenarios", type=str, default=None, help="Comma-separated scenario families or scenario ids to run.")
    parser.add_argument("--resume", action="store_true", help="If output files already exist, skip recomputation and print existing summary.")
    parser.add_argument("--verbose", action="store_true", help="Do not suppress estimator progress output.")
    return parser.parse_args(argv)


def main(argv: Optional[Iterable[str]] = None) -> int:
    args = parse_args(argv)
    R = int(args.R if args.R is not None else (2 if args.quick else 500))
    if R < 1:
        raise ValueError("--R must be >= 1")
    outdir = Path(args.outdir) if args.outdir is not None else _timestamped_outdir()
    expected_files = ["replications.csv", "summary.csv", "summary.json", "run_report.md", "manifest.json"]
    if args.resume and all((outdir / name).exists() for name in expected_files):
        print(f"Existing complete output found, skipping recomputation: {outdir}")
        print(pd.read_csv(outdir / "summary.csv").to_string(index=False))
        return 0

    print(GRID_NOTICE)
    print(f"Writing outputs to: {outdir}")
    _, summary, design = run_and_write(
        R=R,
        seed=int(args.seed),
        outdir=outdir,
        quick=bool(args.quick),
        scenario_filter=args.scenarios,
        quiet=not bool(args.verbose),
    )
    print(summary.to_string(index=False))
    pending = sorted(design.loc[~design["implemented"], "scenario_family"].unique().tolist())
    if pending:
        print(f"Pending families recorded in manifest: {', '.join(pending)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
