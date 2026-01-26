"""
Double Machine Learning (DML) for Dynamic Panel Data.

This module implements DML estimation with cross-fitting for dynamic panel models,
using blocked time-based cross-validation to prevent data leakage.
"""

import json
import pandas as pd
import numpy as np
from typing import List, Dict, Optional
import sys
from pathlib import Path

# Add project root to path for imports
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LassoCV
from sklearn.ensemble import HistGradientBoostingRegressor
import statsmodels.api as sm
from statsmodels.regression.linear_model import OLS

from src.dml.block_time_folds import (
    make_time_folds,
    default_buffer_rules,
    suggest_buffer_length_acf,
)


def run_dml_dynamic_panel(
    df: pd.DataFrame,
    unit_col: str,
    time_col: str,
    y_col: str,
    d_col: str,
    w_cols: List[str],
    k_folds: int,
    buffer_periods: int,
    learner: str = 'lasso',
    demeaning: str = "global",
    standardize: bool = True,
    impute: bool = True,
    seed: int = 42,
    lasso_alpha_min: float = 1e-4,
    lasso_alpha_max: float = 10.0,
    lasso_n_alphas: int = 50,
    lasso_cv: int = 5,
    lasso_max_iter: int = 2000,
    n_jobs: Optional[int] = None,
    hgb_max_iter: int = 100,
    trim_resid_treatment: bool = False,
    trim_rule: str = "quantile",
    trim_q: float = 0.995,
    trim_cutoff: float = 8.0,
    trim_eps_var_frac: float = 1e-6,
    trim_eps_var: Optional[float] = None,
    copy_df: bool = True,
    reuse_demeaned: bool = False,
    suggest_buffer: bool = False,
    suggest_buffer_threshold: float = 0.05,
    suggest_buffer_max_lag: Optional[int] = None,
    checkpoint_dir: Optional[Path] = None,
    resume: bool = True,
    progress_prefix: str = "Fold progress"
) -> Dict:
    """
    Run DML estimation for dynamic panel data.
    
    Parameters
    ----------
    df : pd.DataFrame
        Panel data with unit, time, outcome, treatment, and controls
    unit_col : str
        Column name for unit identifier
    time_col : str
        Column name for time identifier
    y_col : str
        Column name for outcome variable
    d_col : str
        Column name for treatment variable
    w_cols : List[str]
        List of control variable column names (includes y_lag1 and controls+lags)
    k_folds : int
        Number of cross-validation folds
    buffer_periods : int
        Number of periods to exclude from training set adjacent to test block
    learner : str, default 'lasso'
        Machine learning model: 'lasso' or 'hgb'
    demeaning : str, default 'global'
        Within transformation scheme for $(Y,D,W)$ before nuisance learning.
        - 'global': demean by unit using all time periods (default; matches the paper's baseline).
        - 'fold': fold-specific demeaning using training-period means for each fold (strict fold purity).
    standardize : bool, default True
        Whether to standardize features
    impute : bool, default True
        Whether to impute missing values
    seed : int, default 42
        Random seed for reproducibility
    lasso_alpha_min : float, default 1e-4
        Minimum alpha for LassoCV grid
    lasso_alpha_max : float, default 10.0
        Maximum alpha for LassoCV grid
    lasso_n_alphas : int, default 50
        Number of alphas in LassoCV grid
    lasso_cv : int, default 5
        Number of CV folds for LassoCV
    lasso_max_iter : int, default 2000
        Maximum iterations for LassoCV solver
    n_jobs : int or None, default None
        Parallelism for LassoCV
    hgb_max_iter : int, default 100
        Maximum iterations for HistGradientBoostingRegressor
    copy_df : bool, default True
        Whether to copy input DataFrame before mutating
    reuse_demeaned : bool, default False
        Reuse existing demeaned columns if present
    suggest_buffer : bool, default False
        If True, print heuristic buffer suggestions (no default changes)
    suggest_buffer_threshold : float, default 0.05
        Threshold for |ACF(lag)| when suggest_buffer=True
    suggest_buffer_max_lag : int or None, default None
        Maximum lag for ACF heuristic when suggest_buffer=True
    
    Returns
    -------
    dict
        Dictionary containing:
        - theta_hat: DML coefficient estimate
        - se: Standard error (clustered by unit)
        - t_stat: t-statistic
        - n_obs: Number of observations
        - n_units: Number of units
        - n_periods: Number of time periods
        - var_d_tilde: Variance of residualized treatment
        - mean_abs_d_tilde: Mean absolute value of residualized treatment
        - fold_diagnostics: List of dicts with train/test sizes for each fold
        - trimming: Dict with trimming diagnostics and settings
    """
    np.random.seed(seed)
    demeaning = str(demeaning).strip().lower()
    if demeaning not in {"global", "fold"}:
        raise ValueError("demeaning must be one of {'global', 'fold'}.")

    # Normalize numeric tuning parameters (YAML can coerce to strings)
    lasso_alpha_min = 1e-4 if lasso_alpha_min is None else float(lasso_alpha_min)
    lasso_alpha_max = 10.0 if lasso_alpha_max is None else float(lasso_alpha_max)
    lasso_n_alphas = 50 if lasso_n_alphas is None else int(lasso_n_alphas)
    lasso_cv = 5 if lasso_cv is None else int(lasso_cv)
    lasso_max_iter = 2000 if lasso_max_iter is None else int(lasso_max_iter)
    hgb_max_iter = 100 if hgb_max_iter is None else int(hgb_max_iter)

    if lasso_alpha_min <= 0 or lasso_alpha_max <= 0:
        raise ValueError("lasso_alpha_min and lasso_alpha_max must be > 0")
    if lasso_alpha_max < lasso_alpha_min:
        raise ValueError("lasso_alpha_max must be >= lasso_alpha_min")
    
    # 1) Sort by (unit, time) and ensure time is datetime
    df = df.copy() if copy_df else df
    df[time_col] = pd.to_datetime(df[time_col])
    df = df.sort_values([unit_col, time_col]).reset_index(drop=True)
    
    # Check for required columns
    required_cols = [unit_col, time_col, y_col, d_col] + w_cols
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")
    
    demean_cols = [y_col, d_col] + w_cols
    w_ddot_cols = [f'{w_col}_ddot' for w_col in w_cols]

    # 2) Within transform: global (default) or fold-specific (strict fold purity)
    if demeaning == "global":
        needed_ddot_cols = ['y_ddot', 'd_ddot'] + w_ddot_cols
        if reuse_demeaned and all(col in df.columns for col in needed_ddot_cols):
            print("Reusing existing within-unit demeaned values...")
        else:
            print("Computing within-unit demeaned values (global)...")
            demeaned = df.groupby(unit_col)[demean_cols].transform(lambda x: x - x.mean())
            df['y_ddot'] = demeaned[y_col]
            df['d_ddot'] = demeaned[d_col]
            df[w_ddot_cols] = demeaned[w_cols].to_numpy()
        y_ddot_for_acf = df['y_ddot'].to_numpy()
    else:
        if reuse_demeaned:
            print("WARNING: reuse_demeaned=True ignored when demeaning='fold'.")
        print("Using fold-specific within demeaning (means computed on training dates per fold)...")
        y_ddot_for_acf = df.groupby(unit_col)[y_col].transform(lambda x: x - x.mean()).to_numpy()
    
    # 3) Create blocked-time folds using unique time values
    unique_dates = sorted(df[time_col].unique())
    n_periods = len(unique_dates)
    rule_suggestions = default_buffer_rules(n_periods)
    print(
        f"Suggested buffer rules for T={n_periods}: "
        f"Blog={rule_suggestions['Blog']}, Bsqrt={rule_suggestions['Bsqrt']}"
    )
    if suggest_buffer:
        tmp = df.copy()
        tmp["_y_ddot_for_acf"] = y_ddot_for_acf
        y_by_time = tmp.groupby(time_col)["_y_ddot_for_acf"].mean().sort_index().to_numpy()
        b_heur = suggest_buffer_length_acf(
            y_by_time,
            threshold=suggest_buffer_threshold,
            max_lag=suggest_buffer_max_lag,
        )
        print(
            "Heuristic buffer suggestion from ACF of demeaned Y "
            f"(threshold={suggest_buffer_threshold}): B={b_heur}"
        )
    print(f"Creating {k_folds} time-based folds with buffer={buffer_periods}...")
    folds = make_time_folds(unique_dates, k=k_folds, buffer=buffer_periods)

    # Checkpointing setup (optional)
    checkpoint_dir_path = Path(checkpoint_dir) if checkpoint_dir is not None else None
    if checkpoint_dir_path:
        checkpoint_dir_path.mkdir(parents=True, exist_ok=True)
        meta_path = checkpoint_dir_path / "checkpoint_meta.json"
        meta = {
            "unit_col": unit_col,
            "time_col": time_col,
            "y_col": y_col,
            "d_col": d_col,
            "w_cols": w_cols,
            "k_folds": k_folds,
            "buffer_periods": buffer_periods,
            "learner": learner,
            "standardize": standardize,
            "impute": impute,
            "seed": seed,
            "lasso_alpha_min": lasso_alpha_min,
            "lasso_alpha_max": lasso_alpha_max,
            "lasso_n_alphas": lasso_n_alphas,
            "lasso_cv": lasso_cv,
            "lasso_max_iter": lasso_max_iter,
            "n_jobs": n_jobs,
            "hgb_max_iter": hgb_max_iter,
            "n_rows": int(len(df)),
            "n_cols": int(df.shape[1]),
            "time_min": str(df[time_col].min()),
            "time_max": str(df[time_col].max())
        }
        if meta_path.exists() and resume:
            with open(meta_path, "r") as f:
                existing_meta = json.load(f)
            for key, value in meta.items():
                if key in existing_meta and existing_meta[key] != value:
                    raise ValueError("Checkpoint metadata does not match current run settings. "
                                     "Use a different checkpoint_dir or delete existing checkpoints.")
        else:
            with open(meta_path, "w") as f:
                json.dump(meta, f, indent=2)

    def render_progress(current: int, total: int, prefix: str = "Progress") -> None:
        if total <= 0:
            return
        bar_len = 30
        filled = int(bar_len * current / total)
        bar = "=" * filled + "-" * (bar_len - filled)
        pct = 100 * current / total
        sys.stdout.write(f"\r{prefix} [{bar}] {current}/{total} ({pct:5.1f}%)")
        sys.stdout.flush()
        if current >= total:
            print("")
    
    # 4) For each fold: fit nuisance models and collect residuals
    if demeaning == "global":
        X_all = df[w_ddot_cols].to_numpy()
        y_all = df['y_ddot'].to_numpy()
        d_all = df['d_ddot'].to_numpy()
        X_raw_all = None
        y_raw_all = None
        d_raw_all = None
    else:
        X_all = None
        y_all = None
        d_all = None
        X_raw_all = df[w_cols].to_numpy()
        y_raw_all = df[y_col].to_numpy()
        d_raw_all = df[d_col].to_numpy()
    unit_all = df[unit_col].to_numpy()
    time_all = df[time_col].to_numpy()
    y_tilde_list = []
    d_tilde_list = []
    unit_list = []
    fold_diagnostics = []
    total_folds = len(folds)
    processed_folds = 0
    render_progress(processed_folds, total_folds, prefix=progress_prefix)

    for fold_idx, fold in enumerate(folds):
        print(f"\nProcessing fold {fold_idx + 1}/{k_folds}...")
        
        # Get train and test masks
        train_mask = pd.Series(time_all).isin(fold['train_dates']).to_numpy()
        test_mask = pd.Series(time_all).isin(fold['test_dates']).to_numpy()
        
        train_size = train_mask.sum()
        test_size = test_mask.sum()
        fold_diagnostics.append({
            'fold': fold_idx + 1,
            'train_size': int(train_size),
            'test_size': int(test_size),
            'train_dates': len(fold['train_dates']),
            'test_dates': len(fold['test_dates'])
        })
        print(f"  Train: {train_size:,} obs, Test: {test_size:,} obs")
        
        if train_size == 0 or test_size == 0:
            print(f"  WARNING: Skipping fold {fold_idx + 1} due to empty train/test set")
            processed_folds += 1
            render_progress(processed_folds, total_folds, prefix=progress_prefix)
            continue

        checkpoint_file = None
        if checkpoint_dir_path:
            checkpoint_file = checkpoint_dir_path / f"fold_{fold_idx + 1:03d}.npz"
            if resume and checkpoint_file.exists():
                data = np.load(checkpoint_file, allow_pickle=True)
                y_tilde_list.extend(data["y_tilde"].tolist())
                d_tilde_list.extend(data["d_tilde"].tolist())
                unit_list.extend(data["units"].tolist())
                print(f"  Loaded checkpoint for fold {fold_idx + 1}")
                processed_folds += 1
                render_progress(processed_folds, total_folds, prefix=progress_prefix)
                continue
        
        # Get training data
        if demeaning == "global":
            X_train = X_all[train_mask]
            y_train = y_all[train_mask]
            d_train = d_all[train_mask]

            # Get test data
            X_test = X_all[test_mask]
            y_test = y_all[test_mask]
            d_test = d_all[test_mask]
        else:
            # Fold-specific means computed using training dates only.
            train_df = df.loc[train_mask, [unit_col] + demean_cols]
            means = train_df.groupby(unit_col)[demean_cols].mean()
            mean_index = means.index
            mean_values = means.to_numpy()

            unit_train = unit_all[train_mask]
            unit_test = unit_all[test_mask]

            train_pos = mean_index.get_indexer(unit_train)
            test_pos = mean_index.get_indexer(unit_test)
            if (train_pos < 0).any() or (test_pos < 0).any():
                raise ValueError(
                    "Fold-specific demeaning failed: some units have no training observations "
                    "in this fold. This can occur in highly unbalanced panels."
                )

            train_means = mean_values[train_pos]
            test_means = mean_values[test_pos]

            y_train = y_raw_all[train_mask] - train_means[:, 0]
            d_train = d_raw_all[train_mask] - train_means[:, 1]
            X_train = X_raw_all[train_mask] - train_means[:, 2:]

            y_test = y_raw_all[test_mask] - test_means[:, 0]
            d_test = d_raw_all[test_mask] - test_means[:, 1]
            X_test = X_raw_all[test_mask] - test_means[:, 2:]
        units_test = unit_all[test_mask]
        
        # 4a) Fit nuisance models on training dates
        # Build pipeline for m_y: E[y_ddot | W_ddot]
        steps_y = []
        if impute:
            steps_y.append(('imputer', SimpleImputer(strategy='median')))
        if standardize:
            steps_y.append(('scaler', StandardScaler()))
        
        if learner == 'lasso':
            # LassoCV with reasonable alphas
            alphas = np.logspace(np.log10(lasso_alpha_min), np.log10(lasso_alpha_max), lasso_n_alphas)
            steps_y.append((
                'model',
                LassoCV(
                    alphas=alphas,
                    max_iter=lasso_max_iter,
                    cv=lasso_cv,
                    random_state=seed,
                    n_jobs=n_jobs
                )
            ))
        elif learner == 'hgb':
            steps_y.append(('model', HistGradientBoostingRegressor(random_state=seed, max_iter=hgb_max_iter)))
        else:
            raise ValueError(f"Unknown learner: {learner}. Must be 'lasso' or 'hgb'")
        
        pipeline_y = Pipeline(steps_y)
        pipeline_y.fit(X_train, y_train)
        
        # Build pipeline for m_d: E[d_ddot | W_ddot]
        steps_d = []
        if impute:
            steps_d.append(('imputer', SimpleImputer(strategy='median')))
        if standardize:
            steps_d.append(('scaler', StandardScaler()))
        
        if learner == 'lasso':
            steps_d.append((
                'model',
                LassoCV(
                    alphas=alphas,
                    max_iter=lasso_max_iter,
                    cv=lasso_cv,
                    random_state=seed,
                    n_jobs=n_jobs
                )
            ))
        elif learner == 'hgb':
            steps_d.append(('model', HistGradientBoostingRegressor(random_state=seed, max_iter=hgb_max_iter)))
        
        pipeline_d = Pipeline(steps_d)
        pipeline_d.fit(X_train, d_train)
        
        # 4b) Predict on test dates and compute residuals
        yhat_test = pipeline_y.predict(X_test)
        dhat_test = pipeline_d.predict(X_test)
        
        y_tilde = y_test - yhat_test
        d_tilde = d_test - dhat_test
        
        # 4c) Collect residuals for test block only
        y_tilde_list.extend(y_tilde)
        d_tilde_list.extend(d_tilde)
        unit_list.extend(units_test)

        if checkpoint_file:
            np.savez_compressed(
                checkpoint_file,
                y_tilde=y_tilde,
                d_tilde=d_tilde,
                units=units_test
            )

        processed_folds += 1
        render_progress(processed_folds, total_folds, prefix=progress_prefix)
    
    # Stack all residuals
    y_tilde = np.array(y_tilde_list)
    d_tilde = np.array(d_tilde_list)
    units = np.array(unit_list)
    
    print(f"\nTotal residuals collected: {len(y_tilde):,}")

    n_obs_pre_trim = int(len(y_tilde))
    trimming = None
    keep_mask = np.ones(len(y_tilde), dtype=bool)
    if trim_rule:
        var_total = float(np.var(d_tilde, ddof=0))
        sd_total = float(np.sqrt(var_total))
        eps = float(trim_eps_var if trim_eps_var is not None else trim_eps_var_frac * var_total)
        if sd_total > 0:
            z = d_tilde / sd_total
        else:
            z = np.zeros_like(d_tilde, dtype=float)
        abs_z = np.abs(z)
        if trim_rule == "quantile":
            if not (0.0 < trim_q < 1.0):
                raise ValueError("trim_q must be in (0, 1) when trim_rule='quantile'.")
            cutoff = float(np.quantile(abs_z, trim_q)) if len(abs_z) else float("inf")
            cutoff_source = f"quantile_{trim_q:.4f}"
        elif trim_rule == "cutoff":
            if trim_cutoff <= 0:
                raise ValueError("trim_cutoff must be > 0 when trim_rule='cutoff'.")
            cutoff = float(trim_cutoff)
            cutoff_source = "fixed_cutoff"
        else:
            raise ValueError("trim_rule must be 'quantile' or 'cutoff'.")
        if not np.isfinite(cutoff):
            cutoff = float("inf")
        keep_mask = abs_z <= cutoff
        trimmed_n = int((~keep_mask).sum())
        trimmed_frac = float(trimmed_n / len(d_tilde)) if len(d_tilde) else 0.0
        abs_z_summary = {}
        if abs_z.size:
            qs = [0.5, 0.9, 0.95, 0.99, 0.995, 0.999]
            abs_z_summary = {f"q{int(q * 1000):03d}": float(np.quantile(abs_z, q)) for q in qs}
            abs_z_summary["max"] = float(np.max(abs_z))
        else:
            abs_z_summary = {k: float("nan") for k in ["q500", "q900", "q950", "q990", "q995", "q999", "max"]}
        trimming = {
            "enabled": bool(trim_resid_treatment),
            "rule": str(trim_rule),
            "cutoff": float(cutoff),
            "cutoff_source": cutoff_source,
            "trim_q": float(trim_q),
            "trim_cutoff": float(trim_cutoff),
            "eps_var": eps,
            "eps_var_frac": float(trim_eps_var_frac),
            "n_obs_pre_trim": n_obs_pre_trim,
            "trimmed_n": trimmed_n,
            "trimmed_frac": trimmed_frac,
            "var_d_tilde": var_total,
            "sd_d_tilde": sd_total,
            "abs_z_summary": abs_z_summary,
        }
        if trim_resid_treatment:
            y_tilde = y_tilde[keep_mask]
            d_tilde = d_tilde[keep_mask]
            units = units[keep_mask]
    
    # 5) After stacking residuals: theta_hat = sum(d_tilde*y_tilde) / sum(d_tilde^2)
    theta_hat = np.sum(d_tilde * y_tilde) / np.sum(d_tilde ** 2)
    
    # 6) Inference: compute country-clustered SE using statsmodels
    # Regress y_tilde on d_tilde with no intercept
    # cov_type='cluster' with groups = unit id
    print("\nComputing clustered standard errors...")
    
    # Create DataFrame for statsmodels
    df_residuals = pd.DataFrame({
        'y_tilde': y_tilde,
        'd_tilde': d_tilde,
        'unit': units
    })
    
    # OLS regression without intercept
    # Use numpy arrays to avoid automatic constant addition
    X = df_residuals[['d_tilde']].values
    y = df_residuals['y_tilde'].values
    
    # Fit OLS - statsmodels won't add constant if we use arrays
    # and don't call add_constant
    model = OLS(y, X)
    result = model.fit(cov_type='cluster', cov_kwds={'groups': df_residuals['unit']})
    
    # Extract standard error and t-statistic
    # The coefficient should be at index 0 (no intercept)
    se = float(result.bse[0])
    t_stat = float(result.tvalues[0])
    
    # Verify theta_hat matches OLS coefficient (should be very close)
    ols_theta = float(result.params[0])
    if abs(theta_hat - ols_theta) > 1e-10:
        print(f"WARNING: Manual theta_hat ({theta_hat:.10f}) differs from OLS ({ols_theta:.10f})")
        # Use OLS coefficient for consistency
        theta_hat = ols_theta
    
    # se and t_stat already extracted above
    
    # Additional diagnostics
    var_d_tilde = np.var(d_tilde)
    mean_abs_d_tilde = np.mean(np.abs(d_tilde))
    n_obs = len(y_tilde)
    n_units = len(np.unique(units))
    n_periods = len(unique_dates)
    
    results = {
        'theta_hat': float(theta_hat),
        'se': float(se),
        't_stat': float(t_stat),
        'demeaning': str(demeaning),
        'n_obs': int(n_obs),
        'n_obs_pre_trim': int(n_obs_pre_trim),
        'n_units': int(n_units),
        'n_periods': int(n_periods),
        'var_d_tilde': float(var_d_tilde),
        'mean_abs_d_tilde': float(mean_abs_d_tilde),
        'fold_diagnostics': fold_diagnostics,
        'trimming': trimming if trimming is not None else {"enabled": False}
    }
    
    print("\n" + "=" * 60)
    print("DML Estimation Results")
    print("=" * 60)
    print(f"Theta hat: {theta_hat:.6f}")
    print(f"Standard error: {se:.6f}")
    print(f"t-statistic: {t_stat:.4f}")
    print(f"Observations: {n_obs:,}")
    print(f"Units: {n_units}")
    print(f"Time periods: {n_periods}")
    print(f"Variance of d_tilde: {var_d_tilde:.6f}")
    print(f"Mean |d_tilde|: {mean_abs_d_tilde:.6f}")
    print("=" * 60)
    
    return results


if __name__ == "__main__":
    # Example usage / unit test
    print("Creating synthetic panel data for testing...")
    
    # Create synthetic panel data
    np.random.seed(42)
    n_units = 20
    n_periods = 50
    units = np.repeat(range(n_units), n_periods)
    periods = np.tile(range(n_periods), n_units)
    dates = pd.date_range('2000-01-01', periods=n_periods, freq='Q')
    dates = np.tile(dates, n_units)
    
    # Generate data with some structure
    w1 = np.random.randn(n_units * n_periods)
    w2 = np.random.randn(n_units * n_periods)
    y_lag1 = np.random.randn(n_units * n_periods)
    
    # Treatment with some correlation to controls
    d = 0.3 * w1 + 0.2 * w2 + np.random.randn(n_units * n_periods) * 0.5
    
    # Outcome with true effect theta = 0.5
    theta_true = 0.5
    y = theta_true * d + 0.4 * w1 + 0.3 * w2 + 0.2 * y_lag1 + np.random.randn(n_units * n_periods) * 0.5
    
    df_test = pd.DataFrame({
        'unit': units,
        'date': dates,
        'y': y,
        'd': d,
        'w1': w1,
        'w2': w2,
        'y_lag1': y_lag1
    })
    
    print(f"Test data: {len(df_test):,} observations, {df_test['unit'].nunique()} units")
    
    # Run DML
    results = run_dml_dynamic_panel(
        df=df_test,
        unit_col='unit',
        time_col='date',
        y_col='y',
        d_col='d',
        w_cols=['w1', 'w2', 'y_lag1'],
        k_folds=5,
        buffer_periods=1,
        learner='lasso',
        standardize=True,
        impute=False,  # No missing values in synthetic data
        seed=42
    )
    
    print(f"\nTrue theta: {theta_true}")
    print(f"Estimated theta: {results['theta_hat']:.6f}")
    print(f"Bias: {results['theta_hat'] - theta_true:.6f}")
