"""
Empirical validation runner: GMD panel + IMF monetary policy shocks.

Implements Algorithm 1 (blocked-time cross-fitted DML) from the paper:
  - Construct Y and lags, within-demean by unit.
  - Blocked-time cross-fitting (optional buffer).
  - Partialling-out (orthogonal) score for theta.
  - Unit-clustered variance estimator.

This script is intentionally small and laptop-friendly:
  - No robustness loops by default.
  - No checkpointing by default (set --checkpoint-dir to enable).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
import warnings
from dataclasses import asdict, dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
import yaml
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LassoCV, RidgeCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.exceptions import ConvergenceWarning

# Allow running as a script from repo root (adds project root to sys.path).
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.build_panel_gmd_imf import build_panel, transform_outcome, create_lags
from src.dml.block_time_folds import make_time_folds


@dataclass(frozen=True)
class DmlConfig:
    k_folds: int = 4
    buffer_periods: int = 0
    learner: str = "lasso"  # lasso | ridge | hgb
    seed: int = 42
    impute: bool = True
    standardize: bool = True
    trim_resid_treatment: bool = False
    trim_rule: str = "quantile"  # quantile | cutoff
    trim_q: float = 0.995
    trim_cutoff: float = 8.0
    trim_eps_var_frac: float = 1e-6
    trim_eps_var: Optional[float] = None
    # LassoCV tuning (lightweight defaults; overridden by YAML if present)
    lasso_alpha_min: float = 1e-4
    lasso_alpha_max: float = 10.0
    lasso_n_alphas: int = 30
    lasso_cv: int = 3
    lasso_max_iter: int = 2000
    n_jobs: Optional[int] = None
    # HGB tuning
    hgb_max_iter: int = 100


def _coerce_bool(value: Any, default: bool) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        v = value.strip().lower()
        if v in {"true", "1", "yes", "y"}:
            return True
        if v in {"false", "0", "no", "n"}:
            return False
    return bool(value)


def load_config(path: Path) -> Dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def parse_dml_config(config: Dict[str, Any]) -> DmlConfig:
    dml = config.get("dml", {}) or {}
    return DmlConfig(
        k_folds=int(dml.get("k_folds", 4)),
        buffer_periods=int(dml.get("buffer_periods", dml.get("buffer", 0))),
        learner=str(dml.get("learner", "lasso")).lower(),
        seed=int(dml.get("seed", 42)),
        impute=_coerce_bool(dml.get("impute", True), True),
        standardize=_coerce_bool(dml.get("standardize", True), True),
        trim_resid_treatment=_coerce_bool(dml.get("trim_resid_treatment", False), False),
        trim_rule=str(dml.get("trim_rule", "quantile")).lower(),
        trim_q=float(dml.get("trim_q", 0.995)),
        trim_cutoff=float(dml.get("trim_cutoff", 8.0)),
        trim_eps_var_frac=float(dml.get("trim_eps_var_frac", 1e-6)),
        trim_eps_var=None if dml.get("trim_eps_var", None) is None else float(dml.get("trim_eps_var")),
        lasso_alpha_min=float(dml.get("lasso_alpha_min", 1e-4)),
        lasso_alpha_max=float(dml.get("lasso_alpha_max", 10.0)),
        lasso_n_alphas=int(dml.get("lasso_n_alphas", 30)),
        lasso_cv=int(dml.get("lasso_cv", 3)),
        lasso_max_iter=int(dml.get("lasso_max_iter", 2000)),
        n_jobs=None if dml.get("n_jobs", None) is None else int(dml.get("n_jobs")),
        hgb_max_iter=int(dml.get("hgb_max_iter", 100)),
    )


def _make_nuisance_learner(kind: str, cfg: DmlConfig) -> Pipeline:
    steps: List[Tuple[str, Any]] = []
    if cfg.impute:
        steps.append(("imputer", SimpleImputer(strategy="median")))
    if cfg.standardize:
        steps.append(("scaler", StandardScaler()))

    if kind == "lasso":
        if cfg.lasso_alpha_min <= 0 or cfg.lasso_alpha_max <= 0:
            raise ValueError("lasso_alpha_min and lasso_alpha_max must be > 0")
        if cfg.lasso_alpha_max < cfg.lasso_alpha_min:
            raise ValueError("lasso_alpha_max must be >= lasso_alpha_min")
        alphas = np.logspace(
            np.log10(cfg.lasso_alpha_min),
            np.log10(cfg.lasso_alpha_max),
            cfg.lasso_n_alphas,
        )
        model = LassoCV(
            alphas=alphas,
            cv=cfg.lasso_cv,
            max_iter=cfg.lasso_max_iter,
            random_state=cfg.seed,
            n_jobs=cfg.n_jobs,
        )
        steps.append(("model", model))
    elif kind == "ridge":
        alphas = np.logspace(-4, 4, 30)
        model = RidgeCV(alphas=alphas)
        steps.append(("model", model))
    elif kind == "hgb":
        model = HistGradientBoostingRegressor(
            random_state=cfg.seed,
            max_iter=cfg.hgb_max_iter,
        )
        steps.append(("model", model))
    else:
        raise ValueError(f"Unknown learner '{kind}'. Use lasso|ridge|hgb.")

    return Pipeline(steps)


def _hash_settings(settings: Dict[str, Any]) -> str:
    payload = json.dumps(settings, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:12]


def stable_seed(master_seed: int, spec_id: str) -> int:
    payload = f"{master_seed}|{spec_id}".encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:8], "little") % (2**32)


def _normal_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _p_value_from_t(t_stat: float) -> float:
    if not np.isfinite(t_stat):
        return float("nan")
    return float(2.0 * (1.0 - _normal_cdf(abs(t_stat))))


def _ci_95(theta: float, se: float) -> List[float]:
    if not np.isfinite(theta) or not np.isfinite(se) or se <= 0:
        return [float("nan"), float("nan")]
    return [float(theta - 1.96 * se), float(theta + 1.96 * se)]


def _load_panel_metadata(processed_dir: Path) -> Dict[str, Any]:
    meta_path = processed_dir / "panel_gmd_imf_metadata.json"
    if meta_path.exists():
        return json.loads(meta_path.read_text(encoding="utf-8"))
    return {}


def _select_control_columns(
    df: pd.DataFrame, unit_col: str, time_col: str, y_col: str, d_col: str, y_lag_col: str
) -> List[str]:
    exclude = {unit_col, time_col, y_col, d_col, y_lag_col}
    exclude |= {c for c in df.columns if c.startswith(f"{y_col}_lag")}
    numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()
    return [c for c in numeric_cols if c not in exclude]


def _prepare_dml_data(
    df: pd.DataFrame,
    unit_col: str,
    time_col: str,
    y_col: str,
    d_col: str,
    control_cols: List[str],
    y_lag: int = 1,
) -> Tuple[pd.DataFrame, str]:
    df = df.copy()
    df[time_col] = pd.to_datetime(df[time_col])
    df = df.sort_values([unit_col, time_col]).reset_index(drop=True)

    y_lag_col = f"{y_col}_lag{y_lag}"
    if y_lag_col not in df.columns:
        df[y_lag_col] = df.groupby(unit_col)[y_col].shift(y_lag)

    # Keep only columns needed for estimation (smaller/faster)
    keep_cols = [unit_col, time_col, y_col, d_col, y_lag_col] + control_cols
    keep_cols = [c for c in keep_cols if c in df.columns]
    df = df[keep_cols]

    required = [y_col, d_col, y_lag_col]
    before = len(df)
    df = df.dropna(subset=required).reset_index(drop=True)
    if len(df) == 0:
        raise ValueError("No usable observations after requiring y, d, and y_lag1 to be non-missing.")
    dropped = before - len(df)
    if dropped:
        print(f"Dropped {dropped:,} rows due to missing y/d/y_lag1")

    return df, y_lag_col


def _winsorize_series(s: pd.Series, p: float) -> pd.Series:
    if p <= 0:
        return s
    if not (0 < p < 0.5):
        raise ValueError("winsorize p must be in (0, 0.5)")
    lo = float(s.quantile(p))
    hi = float(s.quantile(1 - p))
    return s.clip(lower=lo, upper=hi)


def _add_group_lags(
    df: pd.DataFrame,
    unit_col: str,
    time_col: str,
    col: str,
    n_lags: int,
) -> Tuple[pd.DataFrame, List[str]]:
    if n_lags <= 0:
        return df, []
    df = df.copy()
    df[time_col] = pd.to_datetime(df[time_col])
    df = df.sort_values([unit_col, time_col]).reset_index(drop=True)
    lag_cols: List[str] = []
    for lag in range(1, n_lags + 1):
        lag_col = f"{col}_lag{lag}"
        df[lag_col] = df.groupby(unit_col)[col].shift(lag)
        lag_cols.append(lag_col)
    return df, lag_cols


def _treatment_stats(series: pd.Series) -> Dict[str, float]:
    s = series.dropna().astype(float)
    if s.empty:
        return {
            "mean": float("nan"),
            "sd": float("nan"),
            "p1": float("nan"),
            "p5": float("nan"),
            "p50": float("nan"),
            "p95": float("nan"),
            "p99": float("nan"),
        }
    return {
        "mean": float(s.mean()),
        "sd": float(s.std(ddof=0)),
        "p1": float(s.quantile(0.01)),
        "p5": float(s.quantile(0.05)),
        "p50": float(s.quantile(0.50)),
        "p95": float(s.quantile(0.95)),
        "p99": float(s.quantile(0.99)),
    }


def _prepare_spec_data(
    df: pd.DataFrame,
    unit_col: str,
    time_col: str,
    outcome_col: str,
    outcome_transform: str,
    treatment_col: str,
    y_lags: int,
    control_base_cols: List[str],
    x_lags: int,
    w_d_lags: int,
    winsor_pct: float,
    standardize: bool,
) -> Tuple[pd.DataFrame, List[str], List[str], List[str], List[str], Dict[str, float], Dict[str, float]]:
    warnings_list: List[str] = []
    df = df.copy()
    df[time_col] = pd.to_datetime(df[time_col])
    df = df.sort_values([unit_col, time_col]).reset_index(drop=True)

    if outcome_col not in df.columns:
        raise ValueError(f"Outcome column '{outcome_col}' not found in panel.")

    df["Y"] = transform_outcome(df, outcome_col, outcome_transform, iso3_col=unit_col)
    if y_lags > 0:
        df = create_lags(df, "Y", y_lags, iso3_col=unit_col, date_col=time_col)
    y_lag_cols = [f"Y_lag{lag}" for lag in range(1, y_lags + 1)]

    required = ["Y", treatment_col] + y_lag_cols
    before = len(df)
    df = df.dropna(subset=required).reset_index(drop=True)
    dropped = before - len(df)
    if dropped:
        warnings_list.append(f"dropped_missing_y_d_lags_{dropped}")

    treatment_stats_raw = _treatment_stats(df[treatment_col])
    treatment_standardization = {"mean": float("nan"), "sd": float("nan")}

    if winsor_pct > 0:
        df[treatment_col] = _winsorize_series(df[treatment_col], winsor_pct)
        warnings_list.append(f"winsorized_treatment_p{winsor_pct}")
    if standardize:
        mean = float(df[treatment_col].mean())
        sd = float(df[treatment_col].std(ddof=0))
        if sd > 0:
            df[treatment_col] = (df[treatment_col] - mean) / sd
            treatment_standardization = {"mean": mean, "sd": sd}
            warnings_list.append("standardized_treatment")

    d_w_lag_cols: List[str] = []
    if w_d_lags > 0:
        df = create_lags(df, treatment_col, w_d_lags, iso3_col=unit_col, date_col=time_col)
        d_w_lag_cols = [f"{treatment_col}_lag{lag}" for lag in range(1, w_d_lags + 1)]
        before = len(df)
        df = df.dropna(subset=d_w_lag_cols).reset_index(drop=True)
        dropped = before - len(df)
        if dropped:
            warnings_list.append(f"dropped_missing_treatment_w_lags_{dropped}")

    control_cols = [c for c in control_base_cols if c in df.columns]
    if x_lags > 0:
        for col in list(control_cols):
            df = create_lags(df, col, x_lags, iso3_col=unit_col, date_col=time_col)
            for lag in range(1, x_lags + 1):
                lag_col = f"{col}_lag{lag}"
                if lag_col not in control_cols:
                    control_cols.append(lag_col)

    d_cols = [treatment_col]

    # W includes outcome, treatment-history, and control histories (paper Section 3/4).
    w_cols = y_lag_cols + d_w_lag_cols + [c for c in control_cols if c in df.columns]
    return df, y_lag_cols, d_cols, w_cols, warnings_list, treatment_stats_raw, treatment_standardization


@dataclass
class DmlResults:
    theta_hat: float | List[float]
    se: float | List[float]
    t_stat: float | List[float]
    n_obs: int
    n_obs_pre_trim: Optional[int]
    n_units: int
    n_periods: int
    learner: str
    k_folds: int
    buffer_periods: int
    d_cols: List[str]
    fold_diagnostics: List[Dict[str, Any]]
    trimming: Optional[Dict[str, Any]] = None
    theta_cum: Optional[float] = None
    se_cum: Optional[float] = None
    t_stat_cum: Optional[float] = None


def _compute_resid_treatment_trimming(
    D_tilde: np.ndarray,
    time_values: pd.Series,
    folds: List[Dict[str, Any]],
    cfg: DmlConfig,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    if D_tilde.ndim != 2:
        raise ValueError("D_tilde must be a 2D array.")
    n_obs, n_treat = D_tilde.shape
    var_total = np.var(D_tilde, axis=0, ddof=0)
    sd_total = np.sqrt(var_total)
    var_ref = float(np.nanmean(var_total)) if np.isfinite(var_total).any() else 0.0
    eps = cfg.trim_eps_var if cfg.trim_eps_var is not None else cfg.trim_eps_var_frac * var_ref

    fold_stats: List[Dict[str, Any]] = []
    low_var_folds = 0
    for fold_idx, fold in enumerate(folds, start=1):
        mask = time_values.isin(fold["test_dates"]).to_numpy()
        if mask.any():
            var_fold = np.var(D_tilde[mask], axis=0, ddof=0)
        else:
            var_fold = np.full(n_treat, np.nan)
        low_var = [bool(v < eps) if np.isfinite(v) else True for v in var_fold]
        if any(low_var):
            low_var_folds += 1
        fold_stats.append(
            {
                "fold": fold_idx,
                "var_d_tilde": [float(v) for v in var_fold],
                "low_var": low_var,
            }
        )

    safe_sd = np.where(sd_total > 0, sd_total, np.nan)
    z = D_tilde / safe_sd
    abs_z = np.abs(z)

    if cfg.trim_rule == "quantile":
        if not (0.0 < cfg.trim_q < 1.0):
            raise ValueError("trim_q must be in (0, 1) when trim_rule='quantile'.")
        cutoff = float(np.nanquantile(abs_z, cfg.trim_q)) if n_obs > 0 else float("inf")
        cutoff_source = f"quantile_{cfg.trim_q:.4f}"
    elif cfg.trim_rule == "cutoff":
        if cfg.trim_cutoff <= 0:
            raise ValueError("trim_cutoff must be > 0 when trim_rule='cutoff'.")
        cutoff = float(cfg.trim_cutoff)
        cutoff_source = "fixed_cutoff"
    else:
        raise ValueError("trim_rule must be 'quantile' or 'cutoff'.")

    if not np.isfinite(cutoff):
        cutoff = float("inf")

    keep = np.all(abs_z <= cutoff, axis=1)
    trimmed_n = int((~keep).sum())
    trimmed_frac = float(trimmed_n / n_obs) if n_obs > 0 else 0.0

    abs_z_flat = abs_z[np.isfinite(abs_z)]
    if abs_z_flat.size:
        qs = [0.5, 0.9, 0.95, 0.99, 0.995, 0.999]
        abs_z_summary = {f"q{int(q * 1000):03d}": float(np.quantile(abs_z_flat, q)) for q in qs}
        abs_z_summary["max"] = float(np.max(abs_z_flat))
    else:
        abs_z_summary = {k: float("nan") for k in ["q500", "q900", "q950", "q990", "q995", "q999", "max"]}

    stats = {
        "enabled": bool(cfg.trim_resid_treatment),
        "rule": cfg.trim_rule,
        "cutoff": float(cutoff),
        "cutoff_source": cutoff_source,
        "trim_q": float(cfg.trim_q),
        "trim_cutoff": float(cfg.trim_cutoff),
        "eps_var": float(eps),
        "eps_var_frac": float(cfg.trim_eps_var_frac),
        "n_obs_pre_trim": int(n_obs),
        "trimmed_n": trimmed_n,
        "trimmed_frac": trimmed_frac,
        "low_var_folds": int(low_var_folds),
        "fold_variances": fold_stats,
        "var_d_tilde": [float(v) for v in var_total],
        "sd_d_tilde": [float(v) for v in sd_total],
        "abs_z_summary": abs_z_summary,
    }
    return keep, stats


def dml_blocked_time_partialling_out(
    df: pd.DataFrame,
    unit_col: str,
    time_col: str,
    y_col: str,
    d_cols: List[str],
    w_cols: List[str],
    cfg: DmlConfig,
    checkpoint_dir: Optional[Path] = None,
    resume: bool = True,
) -> DmlResults:
    rng = np.random.default_rng(cfg.seed)
    _ = rng  # future use (placeholder)

    df = df.copy()
    df[time_col] = pd.to_datetime(df[time_col])
    df = df.sort_values([unit_col, time_col]).reset_index(drop=True)

    n_obs = len(df)
    n_units = int(df[unit_col].nunique())
    unique_dates = sorted(df[time_col].unique())
    n_periods = int(len(unique_dates))

    if not d_cols:
        raise ValueError("d_cols must be a non-empty list of treatment columns.")
    missing_d_cols = [c for c in d_cols if c not in df.columns]
    if missing_d_cols:
        raise ValueError(f"Missing treatment columns in df: {missing_d_cols}")

    cols_to_demean = [y_col] + d_cols + w_cols
    means = df.groupby(unit_col)[cols_to_demean].transform("mean")
    ddot = df[cols_to_demean] - means

    y_ddot = ddot[y_col].to_numpy(dtype=float)
    D_ddot = ddot[d_cols].to_numpy(dtype=float)
    W = ddot[w_cols].to_numpy(dtype=float)

    time_values = df[time_col]
    unit_values = df[unit_col].to_numpy()

    folds = make_time_folds(unique_dates, k=cfg.k_folds, buffer=cfg.buffer_periods)

    # Optional checkpointing (per-fold residuals)
    checkpoint_dir_path = Path(checkpoint_dir) if checkpoint_dir else None
    if checkpoint_dir_path:
        checkpoint_dir_path.mkdir(parents=True, exist_ok=True)
        meta = {
            "unit_col": unit_col,
            "time_col": time_col,
            "y_col": y_col,
            "d_cols": d_cols,
            "w_cols": w_cols,
            "cfg": asdict(cfg),
            "n_obs": int(n_obs),
            "time_min": str(time_values.min()),
            "time_max": str(time_values.max()),
        }
        meta_path = checkpoint_dir_path / "meta.json"
        if meta_path.exists() and resume:
            existing = json.loads(meta_path.read_text(encoding="utf-8"))
            if existing != meta:
                raise ValueError("Checkpoint metadata mismatch. Use a different checkpoint_dir or delete it.")
        else:
            meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    fold_diagnostics: List[Dict[str, Any]] = []
    # Cross-fitted residuals (one entry per observation)
    y_tilde = np.full(n_obs, np.nan, dtype=float)
    n_treat = int(len(d_cols))
    D_tilde = np.full((n_obs, n_treat), np.nan, dtype=float)

    for fold_idx, fold in enumerate(folds, start=1):
        test_mask = time_values.isin(fold["test_dates"]).to_numpy()
        train_mask = time_values.isin(fold["train_dates"]).to_numpy()

        train_n = int(train_mask.sum())
        test_n = int(test_mask.sum())
        fold_diagnostics.append(
            {
                "fold": fold_idx,
                "train_n": train_n,
                "test_n": test_n,
                "train_periods": len(fold["train_dates"]),
                "test_periods": len(fold["test_dates"]),
            }
        )
        print(f"Fold {fold_idx}/{cfg.k_folds}: train={train_n:,}, test={test_n:,}")
        if train_n == 0 or test_n == 0:
            raise ValueError("Encountered empty train/test fold; reduce k_folds or buffer_periods.")

        ckpt_file = checkpoint_dir_path / f"fold_{fold_idx:03d}.npz" if checkpoint_dir_path else None
        if ckpt_file and resume and ckpt_file.exists():
            data = np.load(ckpt_file)
            y_tilde[test_mask] = data["y_tilde"]
            D_tilde[test_mask] = data["D_tilde"]
            continue

        X_train = W[train_mask]
        y_train = y_ddot[train_mask]
        D_train = D_ddot[train_mask]
        X_test = W[test_mask]

        learner = cfg.learner
        model_y = _make_nuisance_learner(learner, cfg)

        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=ConvergenceWarning)
            model_y.fit(X_train, y_train)

        y_hat = model_y.predict(X_test)
        D_hat = np.empty((int(test_mask.sum()), n_treat), dtype=float)
        for j in range(n_treat):
            model_dj = _make_nuisance_learner(learner, cfg)
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=ConvergenceWarning)
                model_dj.fit(X_train, D_train[:, j])
            D_hat[:, j] = model_dj.predict(X_test)

        y_tilde[test_mask] = y_ddot[test_mask] - y_hat
        D_tilde[test_mask] = D_ddot[test_mask] - D_hat

        if ckpt_file:
            np.savez_compressed(ckpt_file, y_tilde=y_tilde[test_mask], D_tilde=D_tilde[test_mask])

    if np.isnan(y_tilde).any() or np.isnan(D_tilde).any():
        raise ValueError("Some observations were not assigned to any fold (missing residuals).")

    n_obs_pre_trim = int(n_obs)
    trim_mask = np.ones(n_obs, dtype=bool)
    trim_stats = None
    if cfg.trim_resid_treatment or cfg.trim_rule:
        trim_mask, trim_stats = _compute_resid_treatment_trimming(D_tilde, time_values, folds, cfg)
        if cfg.trim_resid_treatment:
            y_tilde = y_tilde[trim_mask]
            D_tilde = D_tilde[trim_mask]
            unit_values = unit_values[trim_mask]
            time_values = time_values[trim_mask]
            n_obs = int(len(y_tilde))
            n_units = int(np.unique(unit_values).size)
            n_periods = int(np.unique(time_values).size)

    # Fold-specific theta_k, then average (Algorithm 1)
    theta_ks: List[np.ndarray] = []
    for fold in folds:
        test_mask = time_values.isin(fold["test_dates"]).to_numpy()
        if not test_mask.any():
            raise ValueError("Empty fold after trimming; relax trimming or reduce folds.")
        D_test = D_tilde[test_mask]
        y_test = y_tilde[test_mask]
        G = D_test.T @ D_test
        if not np.all(np.isfinite(G)):
            raise ValueError("Non-finite D_test' D_test encountered in a fold.")
        if np.linalg.matrix_rank(G) < n_treat:
            raise ValueError("Degenerate residualized treatment in a fold (rank deficient D_test).")
        theta_k = np.linalg.solve(G, D_test.T @ y_test)
        theta_ks.append(theta_k)

    theta_hat_vec = np.mean(np.stack(theta_ks, axis=0), axis=0)

    # Unit-clustered variance (paper Section 4)
    n = float(n_obs)
    J_hat = -(D_tilde.T @ D_tilde) / n
    if np.linalg.matrix_rank(J_hat) < n_treat:
        raise ValueError("Degenerate Jacobian J_hat (rank deficient; no variation in residualized treatment).")
    J_inv = np.linalg.inv(J_hat)

    resid = y_tilde - D_tilde @ theta_hat_vec
    psi = D_tilde * resid[:, None]
    psi_df = pd.DataFrame(psi, columns=[f"psi_{j}" for j in range(n_treat)])
    psi_df["unit"] = unit_values
    S_i = psi_df.groupby("unit").sum(numeric_only=True).to_numpy(dtype=float)
    meat = (S_i.T @ S_i) / (n**2)
    V_hat = J_inv @ meat @ J_inv.T
    se_vec = np.sqrt(np.diag(V_hat))
    t_vec = np.divide(theta_hat_vec, se_vec, out=np.full_like(theta_hat_vec, np.nan), where=se_vec > 0)

    theta_hat: float | List[float]
    se: float | List[float]
    t_stat: float | List[float]
    theta_cum: Optional[float] = None
    se_cum: Optional[float] = None
    t_stat_cum: Optional[float] = None

    if n_treat == 1:
        theta_hat = float(theta_hat_vec[0])
        se = float(se_vec[0])
        t_stat = float(t_vec[0])
    else:
        theta_hat = [float(x) for x in theta_hat_vec.tolist()]
        se = [float(x) for x in se_vec.tolist()]
        t_stat = [float(x) for x in t_vec.tolist()]
        ones = np.ones((n_treat, 1), dtype=float)
        theta_cum = float((ones.T @ theta_hat_vec.reshape(-1, 1))[0, 0])
        var_cum = float((ones.T @ V_hat @ ones)[0, 0])
        se_cum = float(np.sqrt(max(var_cum, 0.0)))
        t_stat_cum = float(theta_cum / se_cum) if se_cum > 0 else float("nan")

    return DmlResults(
        theta_hat=theta_hat,
        se=se,
        t_stat=t_stat,
        n_obs=int(n_obs),
        n_obs_pre_trim=n_obs_pre_trim,
        n_units=n_units,
        n_periods=n_periods,
        learner=cfg.learner,
        k_folds=cfg.k_folds,
        buffer_periods=cfg.buffer_periods,
        d_cols=d_cols,
        theta_cum=theta_cum,
        se_cum=se_cum,
        t_stat_cum=t_stat_cum,
        fold_diagnostics=fold_diagnostics,
        trimming=trim_stats,
    )


def _build_results_schema(
    spec_id: str,
    outcome_name: str,
    outcome_transform: str,
    treatment_name: str,
    treatment_winsor_pct: float,
    treatment_standardize: bool,
    treatment_stats_raw: Dict[str, float],
    treatment_standardization: Dict[str, float],
    sample_window: Tuple[str, str],
    freq: str,
    y_lags: int,
    x_lags: int,
    w_d_lags: int,
    cfg: DmlConfig,
    results: DmlResults,
    runtime_seconds: float,
    warnings_list: List[str],
) -> Dict[str, Any]:
    theta_hat = results.theta_hat
    se = results.se
    t_stat = results.t_stat
    if isinstance(theta_hat, list):
        theta_main = float(theta_hat[0])
        se_main = float(se[0])
        t_main = float(t_stat[0])
        theta_vec = theta_hat
        se_vec = se
        t_vec = t_stat
    else:
        theta_main = float(theta_hat)
        se_main = float(se)
        t_main = float(t_stat)
        theta_vec = None
        se_vec = None
        t_vec = None

    return {
        "spec_id": spec_id,
        "estimand": (
            "Effect of IMF monetary policy shock on the transformed outcome "
            "within country, controlling for lagged outcomes, treatments, and controls."
        ),
        "identification": (
            "Blocked-time cross-fitted DML with unit fixed effects (within demeaning) "
            "and unit-clustered standard errors."
        ),
        "outcome_name": outcome_name,
        "outcome_transform": outcome_transform,
        "treatment_name": treatment_name,
        "treatment_preprocessing": {
            "winsor_pct": treatment_winsor_pct,
            "standardize": treatment_standardize,
        },
        "treatment_stats_raw": treatment_stats_raw,
        "treatment_standardization": treatment_standardization,
        "sample_window": {"start": sample_window[0], "end": sample_window[1]},
        "freq": freq,
        "n_obs": results.n_obs,
        "n_obs_pre_trim": results.n_obs_pre_trim,
        "n_countries": results.n_units,
        "n_periods": results.n_periods,
        "k_folds": results.k_folds,
        "buffer_periods": results.buffer_periods,
        "y_lags": y_lags,
        "x_lags": x_lags,
        "w_d_lags": w_d_lags,
        "learner": results.learner,
        "theta_hat": theta_main,
        "se": se_main,
        "t_stat": t_main,
        "p_value": _p_value_from_t(t_main),
        "ci_95": _ci_95(theta_main, se_main),
        "clustered_se": "unit-clustered",
        "theta_hat_vector": theta_vec,
        "se_vector": se_vec,
        "t_stat_vector": t_vec,
        "runtime_seconds": runtime_seconds,
        "warnings": warnings_list,
        "trimming": results.trimming if results.trimming is not None else {"enabled": False},
    }


def _write_outputs(out_dir: Path, results_schema: Dict[str, Any]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "tables").mkdir(parents=True, exist_ok=True)

    (out_dir / "results.json").write_text(json.dumps(results_schema, indent=2), encoding="utf-8")

    lines = [
        r"\begin{tabular}{lr}",
        r"\toprule",
        r"Statistic & Value \\",
        r"\midrule",
    ]
    theta = results_schema["theta_hat"]
    se = results_schema["se"]
    t_stat = results_schema["t_stat"]
    lines.extend(
        [
            rf"$\hat{{\theta}}$ & {theta:.6f} \\",
            rf"SE (unit-clustered) & {se:.6f} \\",
            rf"t-stat & {t_stat:.3f} \\",
        ]
    )
    lines.extend(
        [
            rf"Observations & {results_schema['n_obs']} \\",
            rf"Units & {results_schema['n_countries']} \\",
            rf"Time periods & {results_schema['n_periods']} \\",
            rf"Folds & {results_schema['k_folds']} \\",
            rf"Buffer periods & {results_schema['buffer_periods']} \\",
            rf"Learner & {results_schema['learner']} \\",
            r"\bottomrule",
            r"\end{tabular}",
            "",
        ]
    )
    latex = "\n".join(lines)
    (out_dir / "tables" / "empirical_validation_table.tex").write_text(latex, encoding="utf-8")


def _format_sci(value: float, sig_figs: int = 3) -> str:
    if not np.isfinite(value) or value == 0:
        return "$0$"
    exp = int(np.floor(np.log10(abs(value))))
    mantissa = value / (10 ** exp)
    mantissa_fmt = f"{mantissa:.{sig_figs - 1}f}"
    return rf"${mantissa_fmt} \times 10^{{{exp}}}$"


def _format_theta_se(theta: float, se: float) -> str:
    if not np.isfinite(theta) or not np.isfinite(se):
        return "--"
    return f"{_format_sci(theta)} ({_format_sci(se)})"


def _latex_escape(text: str | Path) -> str:
    if text is None:
        return ""
    s = str(text)
    replacements = {
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\^{}",
    }
    for target, repl in replacements.items():
        s = s.replace(target, repl)
    return s


def write_empirical_tables(results: List[Dict[str, Any]], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    main_spec = None
    for res in results:
        if res.get("spec_id") == "S0_base":
            main_spec = res
            break
    if main_spec is None and results:
        main_spec = results[0]

    def row_from(res: Dict[str, Any], label: str) -> str:
        theta_se = _format_theta_se(res["theta_hat"], res["se"])
        lags = f"{res['y_lags']}/{res['x_lags']}/{res.get('w_d_lags', 0)}"
        label_tex = _latex_escape(label)
        outcome_tex = _latex_escape(res["outcome_name"])
        learner_tex = _latex_escape(res["learner"])
        return (
            f"{label_tex} & {outcome_tex} & {theta_se} & {res['n_obs']} & "
            f"{res['n_countries']} & {res['n_periods']} & {learner_tex} & "
            f"{res['k_folds']} & {res['buffer_periods']} & {lags} \\\\"
        )

    main_lines = [
        r"\begin{tabular}{l l c r r r l r r c}",
        r"\toprule",
        r"Spec & Outcome & $\hat{\theta}$ (SE) & $n$ & Countries & Periods & Learner & K & Buffer & Lags (y/x/d$_W$) \\",
        r"\midrule",
    ]
    if main_spec:
        main_lines.append(row_from(main_spec, "S0"))
    main_lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\vspace{0.25em}",
            r"\begin{minipage}{0.95\linewidth}",
            r"\footnotesize \emph{Notes:} $n$ is the number of usable unit--time observations (after lag construction and missingness). Lags (y/x/d$_W$) denote outcome, control, and treatment-history lags included in $W_{it}$. Blocked-time cross-fitting with unit fixed effects and unit-clustered standard errors. In macro panels, residual common time shocks can induce cross-sectional dependence not covered by the baseline theory; consider time fixed effects and/or time/two-way clustered inference as robustness.",
            r"\end{minipage}",
            "",
        ]
    )
    (out_dir / "empirical_main_table.tex").write_text("\n".join(main_lines), encoding="utf-8")

    robust_lines = [
        r"\begin{tabular}{l l c r r r l r r c}",
        r"\toprule",
        r"Spec & Outcome & $\hat{\theta}$ (SE) & $n$ & Countries & Periods & Learner & K & Buffer & Lags (y/x/d$_W$) \\",
        r"\midrule",
    ]
    for res in results:
        robust_lines.append(row_from(res, res["spec_id"]))
    robust_lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\vspace{0.25em}",
            r"\begin{minipage}{0.95\linewidth}",
            r"\footnotesize \emph{Notes:} $n$ is the number of usable unit--time observations (after lag construction and missingness). Lags (y/x/d$_W$) denote outcome, control, and treatment-history lags included in $W_{it}$. Blocked-time cross-fitting with unit fixed effects and unit-clustered standard errors. In macro panels, residual common time shocks can induce cross-sectional dependence not covered by the baseline theory; consider time fixed effects and/or time/two-way clustered inference as robustness.",
            r"\end{minipage}",
            "",
        ]
    )
    (out_dir / "empirical_robustness_table.tex").write_text("\n".join(robust_lines), encoding="utf-8")


def run_spec(
    config: Dict[str, Any],
    panel_df: pd.DataFrame,
    panel_meta: Dict[str, Any],
    spec: Dict[str, Any],
    output_dir: Path,
    master_seed: int,
    force: bool = False,
) -> Dict[str, Any]:
    spec_id = spec["spec_id"]
    spec_dir = output_dir / "specs" / spec_id
    results_path = spec_dir / "results.json"
    log_path = spec_dir / "log.txt"
    if results_path.exists() and not force:
        return json.loads(results_path.read_text(encoding="utf-8"))

    spec_dir.mkdir(parents=True, exist_ok=True)
    start_time = time.perf_counter()
    warnings_list: List[str] = []

    unit_col = config["panel"].get("unit_col", "iso3")
    time_col = config["panel"].get("time_col", "date")
    d_col = config["variables"]["treatment_col"]

    control_base_cols = panel_meta.get("selected_controls_base", [])
    if not control_base_cols:
        control_base_cols = _select_control_columns(panel_df, unit_col, time_col, "Y", d_col, "Y_lag1")

    df_model, y_lag_cols, d_cols, w_cols, prep_warnings, treatment_stats_raw, treatment_standardization = _prepare_spec_data(
        df=panel_df,
        unit_col=unit_col,
        time_col=time_col,
        outcome_col=spec["outcome_name"],
        outcome_transform=spec["outcome_transform"],
        treatment_col=d_col,
        y_lags=spec["y_lags"],
        control_base_cols=control_base_cols,
        x_lags=spec["x_lags"],
        w_d_lags=int(spec.get("w_d_lags", config["dynamics"].get("w_d_lags", 0))),
        winsor_pct=spec.get("treatment_winsor_pct", 0.0),
        standardize=spec.get("treatment_standardize", False),
    )
    warnings_list.extend(prep_warnings)

    dml_cfg = parse_dml_config(config)
    dml_cfg = replace(
        dml_cfg,
        learner=spec["learner"],
        k_folds=spec["k_folds"],
        buffer_periods=spec["buffer_periods"],
        seed=stable_seed(master_seed, spec_id),
    )

    checkpoint_dir = output_dir / "checkpoints" / spec_id
    results = dml_blocked_time_partialling_out(
        df=df_model,
        unit_col=unit_col,
        time_col=time_col,
        y_col="Y",
        d_cols=d_cols,
        w_cols=w_cols,
        cfg=dml_cfg,
        checkpoint_dir=checkpoint_dir,
        resume=True,
    )
    runtime_seconds = time.perf_counter() - start_time

    results_schema = _build_results_schema(
        spec_id=spec_id,
        outcome_name=spec["outcome_name"],
        outcome_transform=spec["outcome_transform"],
        treatment_name=d_col,
        treatment_winsor_pct=spec.get("treatment_winsor_pct", 0.0),
        treatment_standardize=spec.get("treatment_standardize", False),
        treatment_stats_raw=treatment_stats_raw,
        treatment_standardization=treatment_standardization,
        sample_window=(str(config["panel"]["start"]), str(config["panel"]["end"])),
        freq=config["panel"]["freq"],
        y_lags=spec["y_lags"],
        x_lags=spec["x_lags"],
        w_d_lags=int(spec.get("w_d_lags", config["dynamics"].get("w_d_lags", 0))),
        cfg=dml_cfg,
        results=results,
        runtime_seconds=runtime_seconds,
        warnings_list=warnings_list,
    )
    _write_outputs(spec_dir, results_schema)
    log_path.write_text(
        json.dumps(
            {
                "spec": spec,
                "runtime_seconds": runtime_seconds,
                "n_obs": results_schema["n_obs"],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return results_schema


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/empirical_validation_gmd.yaml"),
        help="Path to YAML config",
    )
    parser.add_argument(
        "--rebuild-panel",
        action="store_true",
        help="Force rebuilding the processed panel",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/empirical_validation"),
        help="Base output directory",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=None,
        help="Optional checkpoint directory (enables resume)",
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Disable checkpoint resume (if checkpoint-dir is set)",
    )
    parser.add_argument(
        "--d-lags",
        type=int,
        default=0,
        help="Include treatment lags D_{t-1}..D_{t-L} as additional targets (reports each and their sum).",
    )
    parser.add_argument(
        "--w-d-lags",
        type=int,
        default=None,
        help="Number of treatment lags to include in W (nuisance controls). Defaults to dynamics.w_d_lags.",
    )
    parser.add_argument(
        "--learner",
        type=str,
        default=None,
        help="Override dml.learner from YAML (lasso|ridge|hgb).",
    )
    parser.add_argument(
        "--k-folds",
        type=int,
        default=None,
        help="Override dml.k_folds from YAML (smaller is faster).",
    )
    parser.add_argument(
        "--buffer-periods",
        type=int,
        default=None,
        help="Override dml.buffer_periods from YAML (>=0; >0 reduces leakage but drops data).",
    )
    parser.add_argument(
        "--trim-resid-treatment",
        action="store_true",
        help="Trim extreme residualized-treatment values after cross-fitting (default off).",
    )
    parser.add_argument(
        "--trim-rule",
        type=str,
        default=None,
        help="Trimming rule for residualized treatment: quantile or cutoff.",
    )
    parser.add_argument(
        "--trim-q",
        type=float,
        default=None,
        help="Quantile for |z| cutoff when trim-rule=quantile (e.g., 0.995).",
    )
    parser.add_argument(
        "--trim-cutoff",
        type=float,
        default=None,
        help="Fixed |z| cutoff when trim-rule=cutoff (e.g., 8).",
    )
    parser.add_argument(
        "--trim-eps-var",
        type=float,
        default=None,
        help="Absolute epsilon for low-variance diagnostic (overrides trim-eps-var-frac).",
    )
    parser.add_argument(
        "--trim-eps-var-frac",
        type=float,
        default=None,
        help="Epsilon as a fraction of Var(d_tilde) for low-variance diagnostic.",
    )
    parser.add_argument(
        "--treatment-winsor-pct",
        type=float,
        default=0.0,
        help="Winsorize treatment at both tails by this fraction (e.g., 0.01). Applied before creating lags.",
    )
    parser.add_argument(
        "--treatment-standardize",
        action="store_true",
        help="Standardize treatment to unit variance (global) for interpretability; does not affect t-stat.",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    dml_cfg = parse_dml_config(config)
    if args.learner is not None:
        dml_cfg = replace(dml_cfg, learner=str(args.learner).lower())
    if args.k_folds is not None:
        dml_cfg = replace(dml_cfg, k_folds=int(args.k_folds))
    if args.buffer_periods is not None:
        dml_cfg = replace(dml_cfg, buffer_periods=int(args.buffer_periods))
    if args.trim_resid_treatment:
        dml_cfg = replace(dml_cfg, trim_resid_treatment=True)
    if args.trim_rule is not None:
        dml_cfg = replace(dml_cfg, trim_rule=str(args.trim_rule).lower())
    if args.trim_q is not None:
        dml_cfg = replace(dml_cfg, trim_q=float(args.trim_q))
    if args.trim_cutoff is not None:
        dml_cfg = replace(dml_cfg, trim_cutoff=float(args.trim_cutoff))
    if args.trim_eps_var is not None:
        dml_cfg = replace(dml_cfg, trim_eps_var=float(args.trim_eps_var))
    if args.trim_eps_var_frac is not None:
        dml_cfg = replace(dml_cfg, trim_eps_var_frac=float(args.trim_eps_var_frac))

    data_paths = config["data_paths"]
    processed_dir = Path(data_paths["processed_dir"])
    panel_path = processed_dir / "panel_gmd_imf.parquet"

    if args.rebuild_panel or not panel_path.exists():
        print("=" * 60)
        print("Building processed panel...")
        print("=" * 60)
        build_panel(str(args.config))

    df = pd.read_parquet(panel_path)
    if len(df) == 0:
        raise ValueError(f"Panel at {panel_path} is empty. Rebuild with --rebuild-panel.")

    panel_meta = _load_panel_metadata(processed_dir)
    unit_col = config["panel"].get("unit_col", "iso3")
    time_col = config["panel"].get("time_col", "date")
    outcome_col = panel_meta.get("outcome_col", config["variables"]["outcome_candidates"][0])
    outcome_transform = config["variables"]["outcome_transform"]
    d_col = config["variables"]["treatment_col"]
    y_lags = int(config["dynamics"]["y_lags"])
    x_lags = int(config["dynamics"]["x_lags"])
    w_d_lags = int(config["dynamics"].get("w_d_lags", 0))
    if args.w_d_lags is not None:
        w_d_lags = int(args.w_d_lags)

    control_base_cols = panel_meta.get("selected_controls_base", [])
    if not control_base_cols:
        control_base_cols = _select_control_columns(df, unit_col, time_col, "Y", d_col, "Y_lag1")

    df_model, y_lag_cols, d_cols, w_cols, warnings_list, treatment_stats_raw, treatment_standardization = _prepare_spec_data(
        df=df,
        unit_col=unit_col,
        time_col=time_col,
        outcome_col=outcome_col,
        outcome_transform=outcome_transform,
        treatment_col=d_col,
        y_lags=y_lags,
        control_base_cols=control_base_cols,
        x_lags=x_lags,
        w_d_lags=w_d_lags,
        winsor_pct=args.treatment_winsor_pct,
        standardize=args.treatment_standardize,
    )

    df_model, d_lag_cols = _add_group_lags(df_model, unit_col, time_col, d_col, args.d_lags)
    d_cols = [d_col] + d_lag_cols
    before = len(df_model)
    df_model = df_model.dropna(subset=d_cols).reset_index(drop=True)
    if len(df_model) == 0:
        raise ValueError("No usable observations after requiring treatment lags to be non-missing.")
    dropped = before - len(df_model)
    if dropped:
        print(f"Dropped {dropped:,} rows due to missing treatment lag(s)")
        warnings_list.append(f"dropped_missing_treatment_lags_{dropped}")

    print("=" * 60)
    print("Empirical validation: DML estimation")
    print("=" * 60)
    print(f"Data: {len(df_model):,} obs | {df_model[unit_col].nunique()} units | {df_model[time_col].nunique()} periods")
    d_cols_label = ", ".join(d_cols) if len(d_cols) <= 6 else f"{d_cols[0]} (+{len(d_cols)-1} lags)"
    print(
        f"Outcome: {outcome_col} ({outcome_transform}) | Treatment(s): {d_cols_label} | "
        f"W lags (y/x/d_w)={y_lags}/{x_lags}/{w_d_lags} | W cols: {len(w_cols)}"
    )
    print(f"DML: learner={dml_cfg.learner} | folds={dml_cfg.k_folds} | buffer={dml_cfg.buffer_periods}")

    checkpoint_dir = args.checkpoint_dir
    if checkpoint_dir is None:
        settings_hash = _hash_settings(
            {
                "config": str(args.config),
                "dml": asdict(dml_cfg),
                "y_col": "Y",
                "d_cols": d_cols,
                "w_cols": w_cols,
                "n_obs": int(len(df_model)),
                "time_min": str(df_model[time_col].min()),
                "time_max": str(df_model[time_col].max()),
            }
        )
        checkpoint_dir = args.output_dir / "checkpoints" / settings_hash

    start_time = time.perf_counter()
    results = dml_blocked_time_partialling_out(
        df=df_model,
        unit_col=unit_col,
        time_col=time_col,
        y_col="Y",
        d_cols=d_cols,
        w_cols=w_cols,
        cfg=dml_cfg,
        checkpoint_dir=checkpoint_dir,
        resume=not args.no_resume,
    )
    runtime_seconds = time.perf_counter() - start_time

    run_stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = args.output_dir / "runs" / run_stamp
    results_schema = _build_results_schema(
        spec_id="S0_base",
        outcome_name=outcome_col,
        outcome_transform=outcome_transform,
        treatment_name=d_col,
        treatment_winsor_pct=args.treatment_winsor_pct,
        treatment_standardize=args.treatment_standardize,
        treatment_stats_raw=treatment_stats_raw,
        treatment_standardization=treatment_standardization,
        sample_window=(str(config["panel"]["start"]), str(config["panel"]["end"])),
        freq=config["panel"]["freq"],
        y_lags=y_lags,
        x_lags=x_lags,
        w_d_lags=w_d_lags,
        cfg=dml_cfg,
        results=results,
        runtime_seconds=runtime_seconds,
        warnings_list=warnings_list,
    )
    _write_outputs(out_dir, results_schema)
    write_empirical_tables([results_schema], Path("tables"))

    print("\n" + "=" * 60)
    print("Done")
    print("=" * 60)
    print(f"theta_hat = {results_schema['theta_hat']:.6f}")
    print(f"se        = {results_schema['se']:.6f}")
    print(f"t_stat    = {results_schema['t_stat']:.3f}")
    print(f"Outputs   = {out_dir}")
    print(f"Checkpoints = {checkpoint_dir}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
