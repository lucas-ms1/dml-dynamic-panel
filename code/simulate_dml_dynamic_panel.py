import os
import argparse
import hashlib
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from collections import defaultdict
from joblib import Parallel, delayed

from sklearn.linear_model import ElasticNetCV, LassoCV, LinearRegression
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error, r2_score

# -----------------------------
# Helpers
# -----------------------------
def within_demean(arr, ids):
    """
    Demean arr within each id.
    arr: (n_obs,) or (n_obs, k)
    ids: (n_obs,)
    """
    arr = np.asarray(arr)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    df = pd.DataFrame(arr)
    df["__id__"] = ids
    out = df.groupby("__id__").transform(lambda x: x - x.mean())
    result = out.to_numpy()
    if result.shape[1] == 1:
        return result.ravel()
    return result

def _fmt_float_for_id(val):
    return str(val).replace(".", "p")

def make_gridcell_id(scen):
    rho = _fmt_float_for_id(scen["rho"])
    p = scen["p"]
    nonlinear = "nonlin" if scen["nonlinear"] else "lin"
    gamma = _fmt_float_for_id(scen["confound_strength"])
    return f"rho{rho}_p{p}_{nonlinear}_gamma{gamma}"

def stable_seed(master_seed, gridcell_id, rep_idx):
    payload = f"{master_seed}|{gridcell_id}|{rep_idx}".encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:8], "little") % (2**32)

def cluster_robust_se_linear(X, y, clusters, d_col_idx=None, use_pinv=True):
    """
    Compute cluster-robust standard errors for linear regression.
    
    Parameters:
    -----------
    X : array-like, shape (n, k)
        Design matrix (should NOT include intercept if data is demeaned)
    y : array-like, shape (n,)
        Outcome vector
    clusters : array-like, shape (n,)
        Cluster identifiers
    d_col_idx : int, optional
        Index of the D coefficient in the coefficient vector (for returning specific SE)
    use_pinv : bool, default True
        Use pseudoinverse for stability
    
    Returns:
    --------
    beta : array, shape (k,)
        Coefficient vector
    se : array or float
        Standard errors (if d_col_idx specified, returns SE for that coefficient only)
    se_valid : bool or array
        Boolean flag(s) indicating if SE is valid (finite and > 0)
    """
    X = np.asarray(X)
    y = np.asarray(y).ravel()
    clusters = np.asarray(clusters)
    
    n, k = X.shape
    
    # Fit OLS: beta = (X'X)^{-1} X'y
    if use_pinv:
        XtX_inv = np.linalg.pinv(X.T @ X)
    else:
        XtX_inv = np.linalg.inv(X.T @ X)
    
    beta = XtX_inv @ (X.T @ y)
    
    # Compute residuals
    residuals = y - X @ beta
    
    # Compute cluster-robust meat: sum_g (X_g' e_g)(X_g' e_g)'
    unique_clusters = np.unique(clusters)
    G = len(unique_clusters)
    
    meat = np.zeros((k, k))
    for g in unique_clusters:
        mask = (clusters == g)
        X_g = X[mask]
        e_g = residuals[mask]
        Xe_g = X_g.T @ e_g  # k×1 vector
        meat += np.outer(Xe_g, Xe_g)  # k×k matrix
    
    # Sandwich variance: (X'X)^{-1} * meat * (X'X)^{-1}
    V = XtX_inv @ meat @ XtX_inv
    
    # Finite-sample correction
    if G > 1:
        # Scale by G/(G-1) for cluster correction
        scale = G / (G - 1)
        # Additional degrees-of-freedom correction if n > k
        if n > k:
            scale *= (n - 1) / (n - k)
        V = V * scale
    
    # Extract standard errors
    se_all = np.sqrt(np.diag(V))
    
    # Check validity: finite and positive
    se_valid_all = (se_all > 0) & np.isfinite(se_all)
    
    if d_col_idx is not None:
        se = float(se_all[d_col_idx])
        se_valid = bool(se_valid_all[d_col_idx])
        return beta, se, se_valid
    else:
        return beta, se_all, se_valid_all

def make_panel(
    N=200,
    T=8,
    p=20,
    theta=1.0,
    rho=0.4,
    seed=0,
    nonlinear=True,
    nonlinear_kind="baseline",
    confound_strength=1.0,
    burn_in=0,
    d_ylag_coef=0.3,
):
    """
    Generate dynamic panel with nonlinear confounding in D and Y via X.

    y_it = rho y_{i,t-1} + theta d_it + g(X_it) + alpha_i + u_it
    d_it = h(X_it) + d_ylag_coef y_{i,t-1} + confound_strength * alpha_i + v_it

    where g and h are nonlinear if nonlinear=True (baseline or stress), else linear.
    """
    rng = np.random.default_rng(seed)
    alpha = rng.normal(0, 1, size=N)

    # coefficients for nonlinear maps
    b = rng.normal(0, 1, size=p)
    c = rng.normal(0, 1, size=p)

    records = []
    for i in range(N):
        y_prev = 0.0
        for t in range(1, T + burn_in + 1):
            x = rng.normal(0, 1, size=p)

            if nonlinear:
                # nonlinear index functions
                z1 = x @ b / np.sqrt(p)
                z2 = x @ c / np.sqrt(p)
                if nonlinear_kind == "stress":
                    # stronger non-additivity and thresholds to stress learners
                    h = (
                        0.6 * np.tanh(z1)
                        + 0.35 * (z2 ** 2)
                        + 0.45 * (z1 * z2) * (z2 > 0)
                        + 0.25 * np.sin(2.5 * z1)
                    )
                    g = (
                        0.5 * np.sin(z1)
                        + 0.25 * z2
                        + 0.35 * np.cos(2.0 * z2)
                        + 0.25 * (z1 ** 2) * (z1 > 0)
                    )
                else:
                    h = 0.8 * np.tanh(z1) + 0.3 * (z2 ** 2)
                    g = 0.6 * np.sin(z1) + 0.2 * z2
            else:
                # linear: use first few covariates
                h = 0.5 * (x[:min(5, p)] @ b[:min(5, p)]) / np.sqrt(min(5, p))
                g = 0.3 * (x[:min(5, p)] @ c[:min(5, p)]) / np.sqrt(min(5, p))

            v = rng.normal(0, 1)
            u = rng.normal(0, 1)

            d = confound_strength * h + d_ylag_coef * y_prev + confound_strength * 0.2 * alpha[i] + v
            y = rho * y_prev + theta * d + g + alpha[i] + u

            if t > burn_in:
                records.append((i, t - burn_in, y, d, *x))
            y_prev = y

    cols = ["i", "t", "y", "d"] + [f"x{j+1}" for j in range(p)]
    df = pd.DataFrame(records, columns=cols)
    return df

def blocked_time_folds(df, K=4, B=0):
    """
    Return a list of boolean masks for blocked-time folds with optional buffer.
    Holds out contiguous blocks of time across all i.
    B: buffer length (default 0, no buffer)
    Returns: (test_masks, train_masks) where each is a list of boolean arrays
    """
    if B < 0:
        raise ValueError("B must be nonnegative")
    times = np.sort(df["t"].unique())
    if K < 2:
        raise ValueError("K must be at least 2")
    if K > len(times):
        raise ValueError(f"K={K} exceeds number of time periods={len(times)}")
    blocks = np.array_split(times, K)
    test_masks = []
    train_masks = []
    for k, test_block in enumerate(blocks):
        test_mask = df["t"].isin(test_block).to_numpy()
        test_masks.append(test_mask)
        
        # Compute buffer: times within B periods of test block
        if B > 0:
            t_min = int(np.min(test_block))
            t_max = int(np.max(test_block))
            in_buffer_window = (times >= (t_min - B)) & (times <= (t_max + B))
            buffer_times = times[in_buffer_window & ~np.isin(times, test_block)]
            buffer_mask = df["t"].isin(buffer_times).to_numpy()
            # Training set: all times except test and buffer
            train_mask = ~(test_mask | buffer_mask)
        else:
            # No buffer: training set is complement of test
            train_mask = ~test_mask
        
        train_masks.append(train_mask)
    
    return test_masks, train_masks


def _parse_int_csv(arg, *, name):
    if arg is None:
        return None
    if isinstance(arg, (list, tuple, np.ndarray)):
        return [int(x) for x in arg]
    text = str(arg).strip()
    if text == "":
        return []
    try:
        return [int(x.strip()) for x in text.split(",") if x.strip() != ""]
    except ValueError as exc:
        raise ValueError(f"Invalid {name} list: {arg!r}") from exc


def _buffer_rule_value(rule_name, T):
    if rule_name == "B0":
        return 0
    if rule_name == "Blog":
        return int(max(1, np.ceil(np.log(max(3, T)))))
    if rule_name == "Bsqrt":
        return int(max(1, np.floor(np.sqrt(T))))
    raise ValueError(f"Unknown buffer rule: {rule_name}")


def _fold_train_sizes_for_TKB(T, K, B):
    df_t = pd.DataFrame({"t": np.arange(2, T + 1)})
    _, train_masks = blocked_time_folds(df_t, K=K, B=B)
    sizes = [int(mask.sum()) for mask in train_masks]
    shares = [float(mask.mean()) for mask in train_masks]
    return {
        "train_sizes": sizes,
        "train_share_mean": float(np.mean(shares)),
        "train_share_min": float(np.min(shares)),
    }


def _largest_feasible_buffer_at_most(*, T, K, B_target):
    """
    Reduce B_target until each fold has at least 1 training time period.
    Returns the largest feasible B <= B_target.
    """
    for b in range(int(B_target), -1, -1):
        info = _fold_train_sizes_for_TKB(T, K, b)
        if min(info["train_sizes"]) > 0:
            return b, info
    info = _fold_train_sizes_for_TKB(T, K, 0)
    return 0, info

def fit_learner(
    learner,
    X_train,
    y_train,
    rf_min_leaf=10,
    rf_max_depth=None,
    rf_n_estimators=300,
    gbm_max_iter=80,
    gbm_max_depth=3,
    gbm_learning_rate=0.05,
):
    if learner == "lasso":
        model = LassoCV(cv=5, n_alphas=50, random_state=0, max_iter=10000)
        model.fit(X_train, y_train)
        return model
    if learner == "elasticnet":
        model = ElasticNetCV(
            l1_ratio=[0.1, 0.5, 0.9],
            n_alphas=50,
            cv=5,
            random_state=0,
            max_iter=20000,
        )
        model.fit(X_train, y_train)
        return model
    if learner == "gbm":
        model = HistGradientBoostingRegressor(
            max_depth=gbm_max_depth,
            learning_rate=gbm_learning_rate,
            max_iter=gbm_max_iter,
            random_state=0,
        )
        model.fit(X_train, y_train)
        return model
    if learner == "rf":
        model = RandomForestRegressor(
            n_estimators=rf_n_estimators,
            min_samples_leaf=rf_min_leaf,
            max_depth=rf_max_depth,
            random_state=0,
            n_jobs=-1,
        )
        model.fit(X_train, y_train)
        return model
    if learner == "ols":
        model = LinearRegression()
        model.fit(X_train, y_train)
        return model
    raise ValueError("unknown learner")


def _prepare_dml_inputs(df, y_lags=1, x_lags=1, w_d_lags=1):
    df = df.sort_values(["i", "t"]).copy()

    y_lag_cols = []
    for lag in range(1, max(0, int(y_lags)) + 1):
        col = f"y_lag{lag}"
        df[col] = df.groupby("i")["y"].shift(lag)
        y_lag_cols.append(col)

    d_lag_cols = []
    for lag in range(1, max(0, int(w_d_lags)) + 1):
        col = f"d_lag{lag}"
        df[col] = df.groupby("i")["d"].shift(lag)
        d_lag_cols.append(col)

    base_x_cols = [c for c in df.columns if c.startswith("x") and "_lag" not in c]
    x_lag_cols = []
    if int(x_lags) > 0:
        for col in base_x_cols:
            for lag in range(1, int(x_lags) + 1):
                lag_col = f"{col}_lag{lag}"
                df[lag_col] = df.groupby("i")[col].shift(lag)
                x_lag_cols.append(lag_col)

    required = ["y", "d"] + y_lag_cols + d_lag_cols + base_x_cols + x_lag_cols
    df = df.dropna(subset=required).copy()

    ids = df["i"].to_numpy()
    y = df["y"].to_numpy().reshape(-1, 1)
    d = df["d"].to_numpy().reshape(-1, 1)

    y_dd = within_demean(y, ids).ravel()
    d_dd = within_demean(d, ids).ravel()

    W_blocks = []
    if y_lag_cols:
        ylag = df[y_lag_cols].to_numpy()
        ylag_dd = within_demean(ylag, ids)
        W_blocks.append(ylag_dd)
    if d_lag_cols:
        dlag = df[d_lag_cols].to_numpy()
        dlag_dd = within_demean(dlag, ids)
        W_blocks.append(dlag_dd)

    X_cols = base_x_cols + x_lag_cols
    if X_cols:
        X = df[X_cols].to_numpy()
        X_dd = within_demean(X, ids)
        W_blocks.append(X_dd)
    else:
        X_dd = np.empty((len(df), 0))

    if not W_blocks:
        raise ValueError("W is empty: specify at least one of y_lags, w_d_lags, or x_lags.")
    W = np.column_stack(W_blocks)
    return df, ids, y_dd, d_dd, W


def make_panel_linear_known(
    N=200, T=8, p=10, theta=1.0, rho=0.4, seed=0, confound_strength=1.0, beta_y=None, beta_d=None
):
    """
    Linear DGP with known coefficients, used for oracle/OLS baselines.
    """
    rng = np.random.default_rng(seed)
    alpha = rng.normal(0, 1, size=N)

    if beta_y is None:
        beta_y = rng.normal(0, 1, size=p) / np.sqrt(p)
    if beta_d is None:
        beta_d = rng.normal(0, 1, size=p) / np.sqrt(p)

    records = []
    for i in range(N):
        y_prev = 0.0
        for t in range(1, T + 1):
            x = rng.normal(0, 1, size=p)
            v = rng.normal(0, 1)
            u = rng.normal(0, 1)

            h = x @ beta_d
            g = x @ beta_y

            d = confound_strength * h + 0.3 * y_prev + confound_strength * 0.2 * alpha[i] + v
            y = rho * y_prev + theta * d + g + alpha[i] + u

            records.append((i, t, y, d, *x))
            y_prev = y

    cols = ["i", "t", "y", "d"] + [f"x{j+1}" for j in range(p)]
    df = pd.DataFrame(records, columns=cols)
    return df, beta_y, beta_d


def dml_partialling_out(
    df,
    K=4,
    B=0,
    learner="lasso",
    rf_min_leaf=10,
    rf_max_depth=None,
    rf_n_estimators=300,
    gbm_max_iter=80,
    gbm_max_depth=3,
    gbm_learning_rate=0.05,
    y_lags=1,
    x_lags=1,
    w_d_lags=1,
    return_diagnostics=False,
    return_debug=False,
):
    """
    DML partialling-out estimator for theta with blocked-time cross-fitting and optional buffer.
    Returns (theta_hat, se) or (theta_hat, se, diagnostics_dict) if return_diagnostics=True.
    If return_debug=True, includes a debug dictionary with SE components.
    B: buffer length (default 0, no buffer)
    """
    df, ids, y_dd, d_dd, W = _prepare_dml_inputs(
        df, y_lags=y_lags, x_lags=x_lags, w_d_lags=w_d_lags
    )

    test_masks, train_masks = blocked_time_folds(df, K=K, B=B)

    thetas = []
    psi = []
    diagnostics = {"mY_oos_mse": [], "mD_oos_mse": [], "mY_oos_r2": [], "mD_oos_r2": [], "dtil_var": []}

    for k, (test_mask, train_mask) in enumerate(zip(test_masks, train_masks)):

        W_tr, W_te = W[train_mask], W[test_mask]
        y_tr, y_te = y_dd[train_mask], y_dd[test_mask]
        d_tr, d_te = d_dd[train_mask], d_dd[test_mask]

        mY = fit_learner(
            learner,
            W_tr,
            y_tr,
            rf_min_leaf=rf_min_leaf,
            rf_max_depth=rf_max_depth,
            rf_n_estimators=rf_n_estimators,
            gbm_max_iter=gbm_max_iter,
            gbm_max_depth=gbm_max_depth,
            gbm_learning_rate=gbm_learning_rate,
        )
        mD = fit_learner(
            learner,
            W_tr,
            d_tr,
            rf_min_leaf=rf_min_leaf,
            rf_max_depth=rf_max_depth,
            rf_n_estimators=rf_n_estimators,
            gbm_max_iter=gbm_max_iter,
            gbm_max_depth=gbm_max_depth,
            gbm_learning_rate=gbm_learning_rate,
        )

        yhat = mY.predict(W_te)
        dhat = mD.predict(W_te)

        ytil = y_te - yhat
        dtil = d_te - dhat

        if return_diagnostics:
            diagnostics["mY_oos_mse"].append(mean_squared_error(y_te, yhat))
            diagnostics["mD_oos_mse"].append(mean_squared_error(d_te, dhat))
            diagnostics["mY_oos_r2"].append(r2_score(y_te, yhat))
            diagnostics["mD_oos_r2"].append(r2_score(d_te, dhat))
            diagnostics["dtil_var"].append(np.var(dtil))

        theta_k = (dtil @ ytil) / (dtil @ dtil)
        thetas.append(theta_k)

        psi_k = dtil * (ytil - theta_k * dtil)
        psi.append((df.loc[test_mask, "i"].to_numpy(), psi_k))

    theta_hat = float(np.mean(thetas))

    # Compute cluster-robust SE
    sums = {}
    for test_mask, train_mask in zip(test_masks, train_masks):
        W_tr, W_te = W[train_mask], W[test_mask]
        y_tr, y_te = y_dd[train_mask], y_dd[test_mask]
        d_tr, d_te = d_dd[train_mask], d_dd[test_mask]

        mY = fit_learner(
            learner,
            W_tr,
            y_tr,
            rf_min_leaf=rf_min_leaf,
            rf_max_depth=rf_max_depth,
            rf_n_estimators=rf_n_estimators,
            gbm_max_iter=gbm_max_iter,
            gbm_max_depth=gbm_max_depth,
            gbm_learning_rate=gbm_learning_rate,
        )
        mD = fit_learner(
            learner,
            W_tr,
            d_tr,
            rf_min_leaf=rf_min_leaf,
            rf_max_depth=rf_max_depth,
            rf_n_estimators=rf_n_estimators,
            gbm_max_iter=gbm_max_iter,
            gbm_max_depth=gbm_max_depth,
            gbm_learning_rate=gbm_learning_rate,
        )

        yhat = mY.predict(W_te)
        dhat = mD.predict(W_te)

        ytil = y_te - yhat
        dtil = d_te - dhat

        psi_it = dtil * (ytil - theta_hat * dtil)
        ids_te = df.loc[test_mask, "i"].to_numpy()
        for i_id, val in zip(ids_te, psi_it):
            sums[i_id] = sums.get(i_id, 0.0) + float(val)

    dtil_sq_sum = 0.0
    n = len(df)
    for test_mask, train_mask in zip(test_masks, train_masks):
        W_tr, W_te = W[train_mask], W[test_mask]
        d_tr, d_te = d_dd[train_mask], d_dd[test_mask]
        mD = fit_learner(
            learner,
            W_tr,
            d_tr,
            rf_min_leaf=rf_min_leaf,
            rf_max_depth=rf_max_depth,
            rf_n_estimators=rf_n_estimators,
            gbm_max_iter=gbm_max_iter,
            gbm_max_depth=gbm_max_depth,
            gbm_learning_rate=gbm_learning_rate,
        )
        dhat = mD.predict(W_te)
        dtil = d_te - dhat
        dtil_sq_sum += float(np.sum(dtil ** 2))

    Jhat = -(dtil_sq_sum / n)
    meat = sum(v * v for v in sums.values()) / (n * n)
    Vhat = (1.0 / (Jhat * Jhat)) * meat
    se = float(np.sqrt(Vhat))

    debug = None
    if return_debug:
        debug = {
            "Jhat": float(Jhat),
            "meat": float(meat),
            "Vhat": float(Vhat),
            "n": int(n),
            "dtil_sq_sum": float(dtil_sq_sum),
            "cluster_sums": np.array(list(sums.values()), dtype=float),
        }

    if return_diagnostics and return_debug:
        diag_summary = {k: np.mean(v) for k, v in diagnostics.items()}
        return theta_hat, se, diag_summary, debug
    if return_diagnostics:
        diag_summary = {k: np.mean(v) for k, v in diagnostics.items()}
        return theta_hat, se, diag_summary
    if return_debug:
        return theta_hat, se, debug
    return theta_hat, se


def dml_partialling_out_oracle(
    df,
    beta_y,
    beta_d,
    confound_strength,
    rho,
    theta,
    K=4,
    B=0,
    return_debug=False,
    y_lags=1,
    x_lags=1,
    w_d_lags=1,
):
    """
    Oracle DML: use known linear nuisance functions to compute residuals.
    """
    df, ids, y_dd, d_dd, _ = _prepare_dml_inputs(
        df, y_lags=max(1, y_lags), x_lags=x_lags, w_d_lags=w_d_lags
    )
    base_x_cols = [c for c in df.columns if c.startswith("x") and "_lag" not in c]
    ylag_dd = within_demean(df[["y_lag1"]].to_numpy(), ids).ravel()
    X_dd = within_demean(df[base_x_cols].to_numpy(), ids)
    test_masks, train_masks = blocked_time_folds(df, K=K, B=B)

    thetas = []
    for test_mask, _ in zip(test_masks, train_masks):
        dhat = 0.3 * ylag_dd[test_mask] + confound_strength * (X_dd[test_mask] @ beta_d)
        yhat = rho * ylag_dd[test_mask] + X_dd[test_mask] @ beta_y + theta * dhat
        ytil = y_dd[test_mask] - yhat
        dtil = d_dd[test_mask] - dhat
        theta_k = (dtil @ ytil) / (dtil @ dtil)
        thetas.append(theta_k)

    theta_hat = float(np.mean(thetas))

    sums = {}
    for test_mask, _ in zip(test_masks, train_masks):
        dhat = 0.3 * ylag_dd[test_mask] + confound_strength * (X_dd[test_mask] @ beta_d)
        yhat = rho * ylag_dd[test_mask] + X_dd[test_mask] @ beta_y + theta * dhat
        ytil = y_dd[test_mask] - yhat
        dtil = d_dd[test_mask] - dhat
        psi_it = dtil * (ytil - theta_hat * dtil)
        ids_te = df.loc[test_mask, "i"].to_numpy()
        for i_id, val in zip(ids_te, psi_it):
            sums[i_id] = sums.get(i_id, 0.0) + float(val)

    dtil_sq_sum = 0.0
    n = len(df)
    for test_mask, _ in zip(test_masks, train_masks):
        dhat = 0.3 * ylag_dd[test_mask] + confound_strength * (X_dd[test_mask] @ beta_d)
        dtil = d_dd[test_mask] - dhat
        dtil_sq_sum += float(np.sum(dtil ** 2))

    Jhat = -(dtil_sq_sum / n)
    meat = sum(v * v for v in sums.values()) / (n * n)
    Vhat = (1.0 / (Jhat * Jhat)) * meat
    se = float(np.sqrt(Vhat))

    if return_debug:
        debug = {
            "Jhat": float(Jhat),
            "meat": float(meat),
            "Vhat": float(Vhat),
            "n": int(n),
            "dtil_sq_sum": float(dtil_sq_sum),
            "cluster_sums": np.array(list(sums.values()), dtype=float),
        }
        return theta_hat, se, debug
    return theta_hat, se

def orthogonal_no_split(df, learner="lasso", rf_min_leaf=10, rf_max_depth=None, y_lags=1, x_lags=1, w_d_lags=1):
    """
    Orthogonal score without cross-fitting: partialling-out on full sample.
    Returns (theta_hat, se) with cluster-robust SE.
    """
    df, ids, y_dd, d_dd, W = _prepare_dml_inputs(
        df, y_lags=y_lags, x_lags=x_lags, w_d_lags=w_d_lags
    )

    mY = fit_learner(learner, W, y_dd, rf_min_leaf=rf_min_leaf, rf_max_depth=rf_max_depth)
    mD = fit_learner(learner, W, d_dd, rf_min_leaf=rf_min_leaf, rf_max_depth=rf_max_depth)

    ytil = y_dd - mY.predict(W)
    dtil = d_dd - mD.predict(W)

    theta_hat = float((dtil @ ytil) / (dtil @ dtil))

    # Cluster-robust SE
    psi_it = dtil * (ytil - theta_hat * dtil)
    sums = defaultdict(float)
    for i_id, val in zip(ids, psi_it):
        sums[i_id] += float(val)

    n = len(df)
    dtil_sq_sum = float(np.sum(dtil ** 2))
    Jhat = -(dtil_sq_sum / n)
    meat = sum(v * v for v in sums.values()) / (n * n)
    Vhat = (1.0 / (Jhat * Jhat)) * meat
    se = float(np.sqrt(Vhat))

    return theta_hat, se

def post_ml(df, learner="lasso", rf_min_leaf=10, rf_max_depth=None, y_lags=1, x_lags=1, w_d_lags=1):
    """
    Post-ML (non-orthogonal): estimate Y on (D, W) with ML, report D coefficient.
    
    For Lasso: Post-lasso OLS on selected support + D, then cluster-robust SE.
    For RF: Fit RF for Y on W only, then regress y - yhat(W) on D, compute cluster SE.
    
    Returns (theta_hat, se, se_valid) with cluster-robust SE.
    """
    df, ids, y_dd, d_dd, W = _prepare_dml_inputs(
        df, y_lags=y_lags, x_lags=x_lags, w_d_lags=w_d_lags
    )

    if learner == "lasso":
        # Post-Lasso: Y ~ D + W with Lasso, then refit OLS on selected support
        Z = np.column_stack([d_dd, W])
        
        # Step 1: Lasso on full model
        model = LassoCV(cv=5, n_alphas=50, random_state=0, max_iter=10000)
        model.fit(Z, y_dd)
        
        # Step 2: Post-lasso OLS on selected variables (always include D)
        selected = np.abs(model.coef_) > 1e-6
        # Force D (index 0) to be included
        selected[0] = True
        
        if np.sum(selected) > 0:
            Z_selected = Z[:, selected]
            # Use cluster-robust helper for post-lasso OLS
            beta, se, se_valid = cluster_robust_se_linear(
                Z_selected, y_dd, ids, d_col_idx=0, use_pinv=True
            )
            # Map back: D is first in Z, so if it's selected, beta[0] is theta
            if selected[0]:
                theta_hat = float(beta[0])
            else:
                # D was not selected, use Lasso coefficient
                theta_hat = float(model.coef_[0])
        else:
            # Fallback: use Lasso coefficient directly
            theta_hat = float(model.coef_[0])
            # Compute SE using simple OLS on D only
            beta, se, se_valid = cluster_robust_se_linear(
                d_dd.reshape(-1, 1), y_dd, ids, d_col_idx=0, use_pinv=True
            )
            theta_hat = float(beta[0])
    
    elif learner == "rf":
        # Post-ML(RF): Fit RF for Y on W only, then regress residual on D
        # Step 1: Fit RF for Y on W (excluding D)
        model = RandomForestRegressor(
            n_estimators=300,
            min_samples_leaf=rf_min_leaf,
            max_depth=rf_max_depth,
            random_state=0,
            n_jobs=-1,
        )
        model.fit(W, y_dd)
        
        # Step 2: Compute residual y - yhat(W)
        yhat_W = model.predict(W)
        y_resid = y_dd - yhat_W
        
        # Step 3: Regress residual on D only (non-orthogonal w.r.t. D's confounding)
        beta, se, se_valid = cluster_robust_se_linear(
            d_dd.reshape(-1, 1), y_resid, ids, d_col_idx=0, use_pinv=True
        )
        theta_hat = float(beta[0])
    
    else:
        # OLS baseline
        Z = np.column_stack([d_dd, W])
        beta, se, se_valid = cluster_robust_se_linear(
            Z, y_dd, ids, d_col_idx=0, use_pinv=True
        )
        theta_hat = float(beta[0])

    if not se_valid:
        se = np.nan  # Mark as invalid rather than inf

    return theta_hat, se, se_valid

def fe_ols(df, y_lags=1, x_lags=1, w_d_lags=1):
    """
    Simple fixed-effects OLS (within) on (d, W) linearly, where W includes lagged histories.
    Data is already within-demeaned, so no intercept needed.
    Returns (theta_hat, se, se_valid) with cluster-robust SE.
    """
    df, ids, y_dd, d_dd, W = _prepare_dml_inputs(
        df, y_lags=y_lags, x_lags=x_lags, w_d_lags=w_d_lags
    )

    # Design matrix: [d, W] - no intercept (data is demeaned)
    Z = np.column_stack([d_dd, W])
    
    # Use cluster-robust helper; d is at index 0
    beta, se, se_valid = cluster_robust_se_linear(
        Z, y_dd, ids, d_col_idx=0, use_pinv=True
    )
    theta_hat = float(beta[0])
    
    if not se_valid:
        se = np.nan  # Mark as invalid rather than inf
    
    return theta_hat, se, se_valid

def run_mc_scenario(
    R,
    N,
    T,
    p,
    theta,
    rho,
    seed,
    learners,
    nonlinear=True,
    nonlinear_kind="baseline",
    confound_strength=1.0,
    rf_min_leaf=10,
    rf_max_depth=None,
    rep_indices=None,
    gridcell_id="default",
    y_lags=1,
    x_lags=1,
    w_d_lags=1,
):
    """
    Run Monte Carlo for a single scenario.
    Returns DataFrame with results and diagnostics.
    """
    rows = []
    all_diagnostics = []

    if rep_indices is None:
        rep_indices = range(R)

    for r in rep_indices:
        rep_seed = stable_seed(seed, gridcell_id, r)
        df = make_panel(
            N=N, T=T, p=p, theta=theta, rho=rho,
            seed=rep_seed,
            nonlinear=nonlinear,
            nonlinear_kind=nonlinear_kind,
            confound_strength=confound_strength
        )

        row = {"rep": r}

        # FE-OLS
        fe, fe_se, fe_se_valid = fe_ols(df, y_lags=y_lags, x_lags=x_lags, w_d_lags=w_d_lags)
        row["fe_ols"] = fe
        row["fe_ols_se"] = fe_se if fe_se_valid else np.nan

        # Post-ML (non-orthogonal)
        if "lasso" in learners:
            post_lasso, post_lasso_se, post_lasso_se_valid = post_ml(
                df,
                learner="lasso",
                rf_min_leaf=rf_min_leaf,
                rf_max_depth=rf_max_depth,
                y_lags=y_lags,
                x_lags=x_lags,
                w_d_lags=w_d_lags,
            )
            row["post_ml_lasso"] = post_lasso
            row["post_ml_lasso_se"] = post_lasso_se if post_lasso_se_valid else np.nan

        if "rf" in learners:
            post_rf, post_rf_se, post_rf_se_valid = post_ml(
                df,
                learner="rf",
                rf_min_leaf=rf_min_leaf,
                rf_max_depth=rf_max_depth,
                y_lags=y_lags,
                x_lags=x_lags,
                w_d_lags=w_d_lags,
            )
            row["post_ml_rf"] = post_rf
            row["post_ml_rf_se"] = post_rf_se if post_rf_se_valid else np.nan

        # Orthogonal-no-split
        if "lasso" in learners:
            ortho_lasso, ortho_lasso_se = orthogonal_no_split(
                df,
                learner="lasso",
                rf_min_leaf=rf_min_leaf,
                rf_max_depth=rf_max_depth,
                y_lags=y_lags,
                x_lags=x_lags,
                w_d_lags=w_d_lags,
            )
            row["ortho_no_split_lasso"] = ortho_lasso
            row["ortho_no_split_lasso_se"] = ortho_lasso_se

        if "rf" in learners:
            ortho_rf, ortho_rf_se = orthogonal_no_split(
                df,
                learner="rf",
                rf_min_leaf=rf_min_leaf,
                rf_max_depth=rf_max_depth,
                y_lags=y_lags,
                x_lags=x_lags,
                w_d_lags=w_d_lags,
            )
            row["ortho_no_split_rf"] = ortho_rf
            row["ortho_no_split_rf_se"] = ortho_rf_se

        # DML (cross-fitted)
        if "lasso" in learners:
            dml_lasso, dml_lasso_se, diag_lasso = dml_partialling_out(
                df,
                K=4,
                learner="lasso",
                rf_min_leaf=rf_min_leaf,
                rf_max_depth=rf_max_depth,
                y_lags=y_lags,
                x_lags=x_lags,
                w_d_lags=w_d_lags,
                return_diagnostics=True,
            )
            row["dml_lasso"] = dml_lasso
            row["dml_lasso_se"] = dml_lasso_se
            all_diagnostics.append({**diag_lasso, "method": "dml_lasso", "rep": r})

        if "rf" in learners:
            dml_rf, dml_rf_se, diag_rf = dml_partialling_out(
                df,
                K=4,
                learner="rf",
                rf_min_leaf=rf_min_leaf,
                rf_max_depth=rf_max_depth,
                y_lags=y_lags,
                x_lags=x_lags,
                w_d_lags=w_d_lags,
                return_diagnostics=True,
            )
            row["dml_rf"] = dml_rf
            row["dml_rf_se"] = dml_rf_se
            all_diagnostics.append({**diag_rf, "method": "dml_rf", "rep": r})

        rows.append(row)

    out = pd.DataFrame(rows)
    diag_df = pd.DataFrame(all_diagnostics) if all_diagnostics else pd.DataFrame()
    return out, diag_df

def compute_inference_metrics(df, theta_true, method_col, se_col=None):
    """
    Compute inference metrics for a method.
    Returns dict with bias, RMSE, empirical SD, mean SE, coverage, size.
    """
    theta_hat = df[method_col].to_numpy()
    
    metrics = {
        "bias": float(np.mean(theta_hat - theta_true)),
        "rmse": float(np.sqrt(np.mean((theta_hat - theta_true) ** 2))),
        "emp_sd": float(np.std(theta_hat, ddof=1)),
    }

    if se_col and se_col in df.columns:
        se_hat = df[se_col].to_numpy()
        # Filter out NaN and inf values
        valid_mask = ~(np.isnan(se_hat) | np.isinf(se_hat) | (se_hat <= 0))
        
        if np.sum(valid_mask) > 0:
            se_hat_valid = se_hat[valid_mask]
            theta_hat_valid = theta_hat[valid_mask]
            metrics["mean_se"] = float(np.mean(se_hat_valid))
            
            # Coverage: 95% CI (only for valid SEs)
            ci_lower = theta_hat_valid - 1.96 * se_hat_valid
            ci_upper = theta_hat_valid + 1.96 * se_hat_valid
            coverage = np.mean((theta_true >= ci_lower) & (theta_true <= ci_upper))
            metrics["coverage"] = float(coverage)
            # MCSE for coverage
            n_valid = len(theta_hat_valid)
            metrics["coverage_mcse"] = float(np.sqrt(coverage * (1 - coverage) / n_valid))
            
            # Size under null: rejection rate at 5%
            # Test H0: theta = 0
            t_stat = np.abs(theta_hat_valid / se_hat_valid)
            size = np.mean(t_stat > 1.96)
            metrics["size"] = float(size)
        else:
            # All SEs are invalid - return NaN (not 0.0)
            metrics["mean_se"] = np.nan
            metrics["coverage"] = np.nan
            metrics["coverage_mcse"] = np.nan
            metrics["size"] = np.nan
    else:
        metrics["mean_se"] = np.nan
        metrics["coverage"] = np.nan
        metrics["coverage_mcse"] = np.nan
        metrics["size"] = np.nan

    return metrics


def compute_extended_metrics(theta_true, theta_hat, se_hat):
    theta_hat = np.asarray(theta_hat, dtype=float)
    se_hat = np.asarray(se_hat, dtype=float)

    theta_finite = np.isfinite(theta_hat)
    se_finite = np.isfinite(se_hat)
    valid_se = se_finite & (se_hat > 0)
    valid = theta_finite & valid_se

    n_total = len(theta_hat)
    n_theta_invalid = int(np.sum(~theta_finite))
    n_se_invalid = int(np.sum(~valid_se))
    n_valid = int(np.sum(valid))

    metrics = {
        "n_total": n_total,
        "n_valid": n_valid,
        "n_theta_invalid": n_theta_invalid,
        "n_se_invalid": n_se_invalid,
    }

    if n_valid == 0:
        metrics.update(
            {
                "mean_theta": np.nan,
                "bias": np.nan,
                "rmse": np.nan,
                "sd": np.nan,
                "mean_se": np.nan,
                "median_se": np.nan,
                "mean_ci_len": np.nan,
                "se_ratio": np.nan,
                "mean_t": np.nan,
                "median_abs_t": np.nan,
                "frac_abs_t_gt_1p96": np.nan,
                "coverage": np.nan,
            }
        )
        return metrics

    theta_v = theta_hat[valid]
    se_v = se_hat[valid]

    bias = float(np.mean(theta_v - theta_true))
    rmse = float(np.sqrt(np.mean((theta_v - theta_true) ** 2)))
    sd = float(np.std(theta_v, ddof=1)) if len(theta_v) > 1 else np.nan
    mean_se = float(np.mean(se_v))
    median_se = float(np.median(se_v))
    mean_ci_len = float(np.mean(2 * 1.96 * se_v))
    se_ratio = float(mean_se / sd) if np.isfinite(sd) and sd > 0 else np.nan

    t_stats = (theta_v - theta_true) / se_v
    mean_t = float(np.mean(t_stats))
    median_abs_t = float(np.median(np.abs(t_stats)))
    frac_abs_t = float(np.mean(np.abs(t_stats) > 1.96))

    ci_lower = theta_v - 1.96 * se_v
    ci_upper = theta_v + 1.96 * se_v
    coverage = float(np.mean((theta_true >= ci_lower) & (theta_true <= ci_upper)))

    metrics.update(
        {
            "mean_theta": float(np.mean(theta_v)),
            "bias": bias,
            "rmse": rmse,
            "sd": sd,
            "mean_se": mean_se,
            "median_se": median_se,
            "mean_ci_len": mean_ci_len,
            "se_ratio": se_ratio,
            "mean_t": mean_t,
            "median_abs_t": median_abs_t,
            "frac_abs_t_gt_1p96": frac_abs_t,
            "coverage": coverage,
        }
    )
    return metrics

def summarize_scenario(df, theta_true, learners):
    """
    Summarize results for a scenario.
    Returns DataFrame with metrics for each method.
    """
    results = []

    # FE-OLS
    metrics = compute_inference_metrics(df, theta_true, "fe_ols", "fe_ols_se")
    results.append({"method": "FE-OLS", **metrics})

    if "lasso" in learners:
        # Post-ML Lasso
        metrics = compute_inference_metrics(df, theta_true, "post_ml_lasso", "post_ml_lasso_se")
        results.append({"method": "Post-ML (Lasso)", **metrics})

        # Orthogonal-no-split Lasso
        metrics = compute_inference_metrics(df, theta_true, "ortho_no_split_lasso", "ortho_no_split_lasso_se")
        results.append({"method": "Orthogonal-no-split (Lasso)", **metrics})

        # DML Lasso
        metrics = compute_inference_metrics(df, theta_true, "dml_lasso", "dml_lasso_se")
        results.append({"method": "DML (Lasso)", **metrics})

    if "rf" in learners:
        # Post-ML RF
        metrics = compute_inference_metrics(df, theta_true, "post_ml_rf", "post_ml_rf_se")
        results.append({"method": "Post-ML (RF)", **metrics})

        # Orthogonal-no-split RF
        metrics = compute_inference_metrics(df, theta_true, "ortho_no_split_rf", "ortho_no_split_rf_se")
        results.append({"method": "Orthogonal-no-split (RF)", **metrics})

        # DML RF
        metrics = compute_inference_metrics(df, theta_true, "dml_rf", "dml_rf_se")
        results.append({"method": "DML (RF)", **metrics})

    return pd.DataFrame(results)

def get_scenario_grid(grid_type="small"):
    """
    Return list of scenario dictionaries.
    Each scenario has: rho, p, nonlinear, confound_strength, label
    """
    if grid_type == "small":
        scenarios = [
            {"rho": 0.0, "p": 50, "nonlinear": True, "confound_strength": 1.0, "label": "rho=0.0, p=50, nonlinear"},
            {"rho": 0.5, "p": 50, "nonlinear": True, "confound_strength": 1.0, "label": "rho=0.5, p=50, nonlinear"},
            {"rho": 0.8, "p": 50, "nonlinear": True, "confound_strength": 1.0, "label": "rho=0.8, p=50, nonlinear"},
            {"rho": 0.4, "p": 200, "nonlinear": True, "confound_strength": 1.0, "label": "rho=0.4, p=200, nonlinear"},
            {"rho": 0.4, "p": 50, "nonlinear": False, "confound_strength": 1.0, "label": "rho=0.4, p=50, linear"},
            {"rho": 0.4, "p": 50, "nonlinear": True, "confound_strength": 2.0, "label": "rho=0.4, p=50, strong confound"},
        ]
    elif grid_type == "full":
        rhos = [0.0, 0.4, 0.5, 0.8]
        ps = [50, 200]
        nonlinear_flags = [True, False]
        gammas = [1.0, 2.0]
        scenarios = []
        for rho in rhos:
            for p in ps:
                for nonlinear in nonlinear_flags:
                    for gamma in gammas:
                        conf_label = "nonlinear" if nonlinear else "linear"
                        scenarios.append({
                            "rho": rho,
                            "p": p,
                            "nonlinear": nonlinear,
                            "confound_strength": gamma,
                            "label": f"rho={rho}, p={p}, {conf_label}, gamma={gamma}",
                        })
    else:
        raise ValueError(f"Unknown grid_type: {grid_type}")

    return scenarios

def _load_completed_reps(partial_dir):
    completed = set()
    if not os.path.isdir(partial_dir):
        return completed
    for name in os.listdir(partial_dir):
        if not name.endswith(".csv"):
            continue
        path = os.path.join(partial_dir, name)
        try:
            reps = pd.read_csv(path, usecols=["rep"])["rep"].tolist()
            completed.update(int(r) for r in reps)
        except Exception:
            continue
    return completed

def _load_all_partials(partial_dir):
    frames = []
    if not os.path.isdir(partial_dir):
        return pd.DataFrame()
    for name in os.listdir(partial_dir):
        if not name.endswith(".csv"):
            continue
        path = os.path.join(partial_dir, name)
        try:
            frames.append(pd.read_csv(path))
        except Exception:
            continue
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    if "rep" in df.columns:
        df = df.drop_duplicates(subset=["rep"], keep="first")
    return df

def _run_and_write_chunk(
    rep_indices,
    scen,
    N,
    T,
    theta,
    seed,
    learners,
    rf_min_leaf,
    rf_max_depth,
    partial_path,
    y_lags,
    x_lags,
    w_d_lags,
):
    gridcell_id = make_gridcell_id(scen)
    df, _ = run_mc_scenario(
        R=len(rep_indices), N=N, T=T, p=scen["p"], theta=theta, rho=scen["rho"],
        seed=seed, learners=learners,
        nonlinear=scen["nonlinear"],
        confound_strength=scen["confound_strength"],
        rf_min_leaf=rf_min_leaf,
        rf_max_depth=rf_max_depth,
        rep_indices=rep_indices,
        gridcell_id=gridcell_id,
        y_lags=y_lags,
        x_lags=x_lags,
        w_d_lags=w_d_lags,
    )
    df.to_csv(partial_path, index=False)
    return len(rep_indices)

def run_grid_mc(
    R,
    N,
    T,
    theta,
    seed,
    grid_type,
    learners,
    rf_min_leaf=10,
    rf_max_depth=None,
    n_jobs=1,
    chunk_size=10,
    checkpoint_every=10,
    out_dir=None,
    y_lags=1,
    x_lags=1,
    w_d_lags=1,
):
    """
    Run Monte Carlo for all scenarios in grid.
    Returns DataFrame with results across scenarios.
    """
    scenarios = get_scenario_grid(grid_type)
    all_results = []
    base_out = out_dir or os.path.join("outputs", "simulations")

    for scen in scenarios:
        gridcell_id = make_gridcell_id(scen)
        partial_dir = os.path.join(base_out, "partials", gridcell_id)
        os.makedirs(partial_dir, exist_ok=True)
        completed = _load_completed_reps(partial_dir)
        remaining = [r for r in range(R) if r not in completed]
        print(f"Running scenario: {scen['label']} (completed {len(completed)}/{R})")

        if remaining:
            if n_jobs < 1:
                n_jobs = 1
            if n_jobs == 1 and checkpoint_every and checkpoint_every > 0:
                effective_chunk = checkpoint_every
            else:
                effective_chunk = max(1, chunk_size)

            chunks = [remaining[i:i + effective_chunk] for i in range(0, len(remaining), effective_chunk)]
            tasks = []
            for chunk in chunks:
                start = min(chunk)
                end = max(chunk)
                partial_path = os.path.join(partial_dir, f"partial_{start}_{end}.csv")
                if os.path.exists(partial_path):
                    continue
                tasks.append((chunk, partial_path))

            scen_start = time.perf_counter()
            if n_jobs == 1:
                done = len(completed)
                for chunk, partial_path in tasks:
                    _run_and_write_chunk(
                        chunk,
                        scen,
                        N,
                        T,
                        theta,
                        seed,
                        learners,
                        rf_min_leaf,
                        rf_max_depth,
                        partial_path,
                        y_lags,
                        x_lags,
                        w_d_lags,
                    )
                    done += len(chunk)
                    print(f"  Progress: {done}/{R} reps complete")
            else:
                results = Parallel(n_jobs=n_jobs)(
                    delayed(_run_and_write_chunk)(
                        chunk,
                        scen,
                        N,
                        T,
                        theta,
                        seed,
                        learners,
                        rf_min_leaf,
                        rf_max_depth,
                        partial_path,
                        y_lags,
                        x_lags,
                        w_d_lags,
                    )
                    for chunk, partial_path in tasks
                )
                total_done = len(completed) + sum(results)
                print(f"  Progress: {total_done}/{R} reps complete")
            scen_elapsed = time.perf_counter() - scen_start
            print(f"  Scenario runtime: {scen_elapsed:.2f}s")
        else:
            print("  All replications already completed; loading partials.")

        df = _load_all_partials(partial_dir)
        if df.empty or len(df) < R:
            raise RuntimeError(f"Scenario {scen['label']} incomplete: {len(df)}/{R} reps found in {partial_dir}")

        summary = summarize_scenario(df, theta, learners)
        summary["scenario"] = scen["label"]
        summary["rho"] = scen["rho"]
        summary["p"] = scen["p"]
        summary["nonlinear"] = scen["nonlinear"]
        summary["confound_strength"] = scen["confound_strength"]
        all_results.append(summary)

    return pd.concat(all_results, ignore_index=True)

def create_output_tables(results_df, output_dir="tables"):
    """
    Create LaTeX tables from results.
    """
    os.makedirs(output_dir, exist_ok=True)

    # Main grid table
    methods = results_df["method"].unique()
    scenarios = results_df["scenario"].unique()

    # Store coverage values for consistency check
    coverage_dict = {}  # {(scenario, method): coverage_value}

    # Create table with scenarios as rows, methods as columns
    table_rows = []
    for scen in scenarios:
        scen_data = results_df[results_df["scenario"] == scen]
        row = {"Scenario": scen}
        for method in methods:
            method_data = scen_data[scen_data["method"] == method]
            if len(method_data) > 0:
                m = method_data.iloc[0]
                # Format: bias (RMSE) [coverage]
                # Handle NaN coverage
                if np.isnan(m['coverage']):
                    row[method] = f"{m['bias']:.3f} ({m['rmse']:.3f}) [--]"
                    coverage_dict[(scen, method)] = np.nan
                else:
                    coverage_val = float(m['coverage'])
                    row[method] = f"{m['bias']:.3f} ({m['rmse']:.3f}) [{coverage_val:.2f}]"
                    coverage_dict[(scen, method)] = coverage_val
            else:
                row[method] = "---"
                coverage_dict[(scen, method)] = np.nan
        table_rows.append(row)

    tab_df = pd.DataFrame(table_rows)

    # Write main table
    tex = "\\begin{tabular}{l" + "c" * len(methods) + "}\n"
    tex += "\\toprule\n"
    tex += "Scenario & " + " & ".join(methods) + " \\\\\n"
    tex += "\\midrule\n"
    for _, row in tab_df.iterrows():
        tex += row["Scenario"] + " & " + " & ".join([row[m] for m in methods]) + " \\\\\n"
    tex += "\\bottomrule\n"
    tex += "\\end{tabular}\n"

    with open(f"{output_dir}/sim_grid_results.tex", "w", encoding="utf-8") as f:
        f.write(tex)

    # Create detailed table with all metrics
    detailed_rows = []
    for _, row in results_df.iterrows():
        detailed_rows.append({
            "Scenario": row["scenario"],
            "Method": row["method"],
            "Bias": f"{row['bias']:.4f}",
            "RMSE": f"{row['rmse']:.4f}",
            "Emp. SD": f"{row['emp_sd']:.4f}",
            "Mean SE": f"{row['mean_se']:.4f}" if not np.isnan(row['mean_se']) else "NA",
            "Coverage": f"{row['coverage']:.3f}" if not np.isnan(row['coverage']) else "NA",
            "Size": f"{row['size']:.3f}" if not np.isnan(row['size']) else "NA",
        })

    detailed_df = pd.DataFrame(detailed_rows)
    tex_detailed = detailed_df.to_latex(
        index=False,
        float_format="%.4f",
        escape=False,
        column_format="llccccccc",
    )

    with open(f"{output_dir}/sim_grid_results_detailed.tex", "w", encoding="utf-8") as f:
        f.write(tex_detailed)
    
    # Create MCSE table for coverage (using stored coverage values for consistency)
    create_mcse_table(results_df, output_dir, coverage_dict=coverage_dict)
    
    # Create SE ratio diagnostics table
    create_se_ratio_table(results_df, output_dir)

def create_mcse_table(results_df, output_dir="tables", coverage_dict=None):
    """
    Create LaTeX table with coverage and MCSE.
    If coverage_dict is provided, use those exact coverage values for consistency.
    """
    os.makedirs(output_dir, exist_ok=True)
    
    methods = results_df["method"].unique()
    scenarios = results_df["scenario"].unique()
    
    # Sanity check: verify coverage values match if coverage_dict provided
    max_diff = 0.0
    if coverage_dict is not None:
        for scen in scenarios:
            scen_data = results_df[results_df["scenario"] == scen]
            for method in methods:
                method_data = scen_data[scen_data["method"] == method]
                if len(method_data) > 0:
                    m = method_data.iloc[0]
                    stored_coverage = coverage_dict.get((scen, method), np.nan)
                    df_coverage = m.get('coverage', np.nan)
                    if not (np.isnan(stored_coverage) and np.isnan(df_coverage)):
                        if np.isnan(stored_coverage) or np.isnan(df_coverage):
                            print(f"WARNING: Coverage mismatch (NaN) for {scen}, {method}")
                        else:
                            diff = abs(stored_coverage - df_coverage)
                            max_diff = max(max_diff, diff)
                            if diff > 0.001:  # Allow tiny floating point differences
                                print(f"WARNING: Coverage mismatch for {scen}, {method}: "
                                      f"stored={stored_coverage:.4f}, df={df_coverage:.4f}, diff={diff:.4f}")
    
    if max_diff > 0.001:
        print(f"WARNING: Maximum coverage difference = {max_diff:.6f}")
        print("Using stored coverage values from main table for consistency.")
    
    tex = "\\begin{tabular}{l" + "c" * len(methods) + "}\n"
    tex += "\\toprule\n"
    tex += "Scenario & " + " & ".join(methods) + " \\\\\n"
    tex += "\\midrule\n"
    
    for scen in scenarios:
        scen_data = results_df[results_df["scenario"] == scen]
        row_parts = [scen]
        for method in methods:
            method_data = scen_data[scen_data["method"] == method]
            if len(method_data) > 0:
                m = method_data.iloc[0]
                # Use stored coverage if available, otherwise use from dataframe
                if coverage_dict is not None and (scen, method) in coverage_dict:
                    coverage_val = coverage_dict[(scen, method)]
                else:
                    coverage_val = m.get('coverage', np.nan)
                
                if np.isnan(coverage_val) or 'coverage_mcse' not in m or np.isnan(m.get('coverage_mcse', np.nan)):
                    row_parts.append("--")
                else:
                    mcse = m.get('coverage_mcse', 0.0)
                    row_parts.append(f"{coverage_val:.2f} ({mcse:.2f})")
            else:
                row_parts.append("---")
        tex += " & ".join(row_parts) + " \\\\\n"
    
    tex += "\\bottomrule\n"
    tex += "\\end{tabular}\n"
    
    with open(f"{output_dir}/sim_coverage_mcse.tex", "w", encoding="utf-8") as f:
        f.write(tex)
    
    # Final sanity check: assert perfect match
    if coverage_dict is not None:
        assert max_diff < 0.001, f"Coverage mismatch detected: max_diff={max_diff:.6f}"
        print("Coverage values match between main table and MCSE table")

def create_se_ratio_table(results_df, output_dir="tables"):
    """
    Create LaTeX table with SE ratios (mean reported SE / empirical SD).
    """
    os.makedirs(output_dir, exist_ok=True)
    
    methods = results_df["method"].unique()
    scenarios = results_df["scenario"].unique()
    
    # Build table with scenarios as rows, methods as columns
    tex = "\\begin{table}[ht]\n"
    tex += "\\centering\n"
    tex += "\\caption{Inference diagnostics: SE ratios (mean reported SE / empirical SD).}\n"
    tex += "\\label{tab:sim_inference_diagnostics}\n"
    tex += "\\small\n"
    tex += "{\n"
    tex += "\\setlength{\\tabcolsep}{3.5pt}\n"
    tex += "\\renewcommand{\\arraystretch}{0.95}\n"
    tex += "\\begin{tabular}{l" + "c" * len(methods) + "}\n"
    tex += "\\toprule\n"
    tex += "Scenario & " + " & ".join(methods) + " \\\\\n"
    tex += "\\midrule\n"
    
    for scen in scenarios:
        scen_data = results_df[results_df["scenario"] == scen]
        row_parts = [scen]
        for method in methods:
            method_data = scen_data[scen_data["method"] == method]
            if len(method_data) > 0:
                m = method_data.iloc[0]
                mean_se = m.get('mean_se', np.nan)
                emp_sd = m.get('emp_sd', np.nan)
                
                # Compute SE ratio: mean_se / emp_sd
                # Handle missing/zero cases
                if np.isnan(mean_se) or np.isnan(emp_sd) or emp_sd <= 0:
                    row_parts.append("--")
                else:
                    se_ratio = mean_se / emp_sd
                    row_parts.append(f"{se_ratio:.2f}")
            else:
                row_parts.append("---")
        tex += " & ".join(row_parts) + " \\\\\n"
    
    tex += "\\bottomrule\n"
    tex += "\\end{tabular}\n"
    tex += "}\n"
    tex += "\\vspace{0.25em}\n"
    tex += "\\begin{minipage}{0.9\\linewidth}\n"
    tex += "\\footnotesize \\emph{Notes:} Entries show the ratio of mean reported standard error to empirical standard deviation across $R=200$ replications. "
    tex += "Ratios less than 1 suggest SE underestimation (a likely driver of undercoverage). "
    tex += "Entries marked as ``--'' indicate standard errors were not available or empirical SD was missing/zero.\n"
    tex += "\\end{minipage}\n"
    tex += "\\end{table}\n"
    
    with open(f"{output_dir}/sim_inference_diagnostics.tex", "w", encoding="utf-8") as f:
        f.write(tex)
    
    print(f"Wrote SE ratio diagnostics table to {output_dir}/sim_inference_diagnostics.tex")

def run_buffer_sensitivity(
    R=200,
    N=200,
    T=8,
    p=50,
    theta=1.0,
    rho=0.8,
    seed=123,
    buffer_values=[0, 1, 2],
    learner="lasso",
    confound_strength=2.0,
    nonlinear=True,
    y_lags=1,
    x_lags=1,
    w_d_lags=1,
):
    """
    Run buffer sensitivity experiment for DML.
    Returns DataFrame with results for each buffer value.
    """
    scenarios = get_scenario_grid("full")
    # Find rho=0.8 scenario with strong confounding by default
    target_scen = None
    for scen in scenarios:
        if scen["rho"] == rho and scen["p"] == p and scen["confound_strength"] == confound_strength and scen["nonlinear"] == nonlinear:
            target_scen = scen
            break
    
    if target_scen is None:
        # Use provided defaults if not found in grid
        target_scen = {"rho": rho, "p": p, "nonlinear": nonlinear, "confound_strength": confound_strength}
    
    all_results = []
    for B in buffer_values:
        print(f"Running buffer sensitivity: B={B}, rho={rho}")
        rows = []
        for r in range(R):
            rep_seed = stable_seed(seed, f"buffer_B{B}_{make_gridcell_id(target_scen)}", r)
            df = make_panel(
                N=N, T=T, p=target_scen["p"], theta=theta, 
                rho=target_scen["rho"], seed=rep_seed,
                nonlinear=target_scen["nonlinear"],
                confound_strength=target_scen.get("confound_strength", 1.0)
            )
            theta_hat, se = dml_partialling_out(
                df,
                K=4,
                B=B,
                learner=learner,
                y_lags=y_lags,
                x_lags=x_lags,
                w_d_lags=w_d_lags,
            )
            rows.append({
                "rep": r,
                "B": B,
                "theta_hat": theta_hat,
                "se": se,
            })
        
        df_mc = pd.DataFrame(rows)
        metrics = compute_inference_metrics(df_mc, theta, "theta_hat", "se")
        metrics["B"] = B
        all_results.append(metrics)
    
    return pd.DataFrame(all_results)

def create_buffer_sensitivity_table(buffer_results_df, output_dir="tables"):
    """
    Create LaTeX table for buffer sensitivity results.
    """
    os.makedirs(output_dir, exist_ok=True)
    
    tex = "\\begin{tabular}{lccc}\n"
    tex += "\\toprule\n"
    tex += "$B$ & Bias & RMSE & Coverage \\\\\n"
    tex += "\\midrule\n"
    
    for _, row in buffer_results_df.iterrows():
        cov_str = f"{row['coverage']:.2f}" if not np.isnan(row['coverage']) else "--"
        tex += f"{int(row['B'])} & {row['bias']:.3f} & {row['rmse']:.3f} & {cov_str} \\\\\n"
    
    tex += "\\bottomrule\n"
    tex += "\\end{tabular}\n"
    
    with open(f"{output_dir}/sim_buffer_sensitivity.tex", "w", encoding="utf-8") as f:
        f.write(tex)


def run_t_buffer_scaling_experiment(
    *,
    R=200,
    N=200,
    N_values=None,
    T_values=(8, 12, 20, 40, 80),
    p=50,
    theta=1.0,
    rho=0.8,
    rho_values=None,
    seed=123,
    learner="lasso",
    confound_strength=2.0,
    confound_strength_values=None,
    nonlinear=True,
    nonlinear_kind="baseline",
    K=4,
    buffer_rules=("B0", "Blog", "Bsqrt"),
    n_jobs=1,
    dgp_type="nonlinear",
    learner_mode="ml",
    oracle_beta_seed=1234,
    debug_config=None,
    debug_path=None,
    burn_in=0,
    d_ylag_coef=0.3,
    y_lags=1,
    x_lags=1,
    w_d_lags=1,
):
    """
    Vary T and choose a buffer B_T that grows with T (B_T -> infty, B_T/T -> 0),
    to better align Monte Carlo evidence with Assumption ass:asymptotic.

    Returns a DataFrame with one row per (T, rule).
    """
    if n_jobs is None or n_jobs < 1:
        n_jobs = 1

    if N_values is None:
        N_values = [N]
    if rho_values is None:
        rho_values = [rho]
    if confound_strength_values is None:
        confound_strength_values = [confound_strength]

    if dgp_type not in {"nonlinear", "linear"}:
        raise ValueError("dgp_type must be 'nonlinear' or 'linear'")

    if learner_mode not in {"ml", "oracle"}:
        raise ValueError("learner_mode must be 'ml' or 'oracle'")

    debug_store = None
    if debug_config is not None and debug_path is not None:
        debug_store = {
            "theta_hat": [],
            "se": [],
            "Jhat": [],
            "meat": [],
            "Vhat": [],
            "dtil_sq_sum": [],
            "cluster_sums": [],
            "mY_oos_mse": [],
            "mD_oos_mse": [],
        }

    # Fixed coefficients for linear oracle/OLS runs.
    beta_y = None
    beta_d = None
    if dgp_type == "linear":
        beta_seed = stable_seed(oracle_beta_seed, f"beta_p{p}", 0)
        rng = np.random.default_rng(beta_seed)
        beta_y = rng.normal(0, 1, size=p) / np.sqrt(p)
        beta_d = rng.normal(0, 1, size=p) / np.sqrt(p)

    summary_rows = []

    for N_i in N_values:
        for rho_i in rho_values:
            for gamma_i in confound_strength_values:
                # Precompute fold feasibility and (possibly truncated) buffers for each T and rule.
                rule_cfgs = {}
                for T in T_values:
                    cfg_T = {}
                    for rule in buffer_rules:
                        B_target = _buffer_rule_value(rule, T)
                        B, fold_info = _largest_feasible_buffer_at_most(T=T, K=K, B_target=B_target)
                        cfg_T[rule] = {
                            "B": int(B),
                            "B_target": int(B_target),
                            "train_share": float(fold_info["train_share_mean"]),
                            "train_share_min": float(fold_info["train_share_min"]),
                            "feasible": bool(min(fold_info["train_sizes"]) > 0),
                        }
                    rule_cfgs[T] = cfg_T

                def _one_rep(T, rep_idx):
                    rep_seed = stable_seed(
                        seed, f"tbuf_T{T}_N{N_i}_rho{rho_i}_p{p}_g{gamma_i}", rep_idx
                    )
                    if dgp_type == "linear":
                        df, _, _ = make_panel_linear_known(
                            N=N_i,
                            T=T,
                            p=p,
                            theta=theta,
                            rho=rho_i,
                            seed=rep_seed,
                            confound_strength=gamma_i,
                            beta_y=beta_y,
                            beta_d=beta_d,
                        )
                    else:
                        df = make_panel(
                            N=N_i,
                            T=T,
                            p=p,
                            theta=theta,
                            rho=rho_i,
                            seed=rep_seed,
                            nonlinear=nonlinear,
                            nonlinear_kind=nonlinear_kind,
                            confound_strength=gamma_i,
                            burn_in=burn_in,
                            d_ylag_coef=d_ylag_coef,
                        )

                    out = []
                    for rule, cfg in rule_cfgs[T].items():
                        if not cfg["feasible"]:
                            out.append((rule, np.nan, np.nan, None, None))
                            continue

                        if learner_mode == "oracle":
                            theta_hat, se, debug = dml_partialling_out_oracle(
                                df,
                                beta_y=beta_y,
                                beta_d=beta_d,
                                confound_strength=gamma_i,
                                rho=rho_i,
                                theta=theta,
                                K=K,
                                B=cfg["B"],
                                y_lags=y_lags,
                                x_lags=x_lags,
                                w_d_lags=w_d_lags,
                                return_debug=True,
                            )
                            diag = None
                        else:
                            if debug_config is not None:
                                want_debug = (
                                    debug_config.get("T") == T
                                    and debug_config.get("rule") == rule
                                    and debug_config.get("N", N_i) == N_i
                                    and debug_config.get("rho", rho_i) == rho_i
                                    and debug_config.get("confound_strength", gamma_i) == gamma_i
                                )
                            else:
                                want_debug = False

                            if want_debug or debug_store is not None:
                                theta_hat, se, diag, debug = dml_partialling_out(
                                    df,
                                    K=K,
                                    B=cfg["B"],
                                    learner=learner,
                                    rf_min_leaf=10,
                                    rf_max_depth=None,
                                    y_lags=y_lags,
                                    x_lags=x_lags,
                                    w_d_lags=w_d_lags,
                                    return_diagnostics=True,
                                    return_debug=True,
                                )
                            else:
                                theta_hat, se, diag = dml_partialling_out(
                                    df,
                                    K=K,
                                    B=cfg["B"],
                                    learner=learner,
                                    rf_min_leaf=10,
                                    rf_max_depth=None,
                                    y_lags=y_lags,
                                    x_lags=x_lags,
                                    w_d_lags=w_d_lags,
                                    return_diagnostics=True,
                                )
                                debug = None

                        out.append((rule, theta_hat, se, diag, debug))
                    return rep_idx, out

                for T in T_values:
                    rep_results = (
                        Parallel(n_jobs=n_jobs)(delayed(_one_rep)(T, r) for r in range(R))
                        if n_jobs > 1
                        else [_one_rep(T, r) for r in range(R)]
                    )

                    # Build a tidy replication-level DataFrame for metrics.
                    rep_rows = []
                    for rep_idx, out in rep_results:
                        for rule, theta_hat, se, diag, debug in out:
                            rep_rows.append(
                                {
                                    "rep": rep_idx,
                                    "rule": rule,
                                    "theta_hat": theta_hat,
                                    "se": se,
                                    "mY_oos_mse": None if diag is None else diag.get("mY_oos_mse"),
                                    "mD_oos_mse": None if diag is None else diag.get("mD_oos_mse"),
                                }
                            )

                            if debug_store is not None and debug is not None:
                                if (
                                    debug_config is not None
                                    and debug_config.get("T") == T
                                    and debug_config.get("rule") == rule
                                    and debug_config.get("N", N_i) == N_i
                                    and debug_config.get("rho", rho_i) == rho_i
                                    and debug_config.get("confound_strength", gamma_i) == gamma_i
                                ):
                                    debug_store["theta_hat"].append(theta_hat)
                                    debug_store["se"].append(se)
                                    debug_store["Jhat"].append(debug["Jhat"])
                                    debug_store["meat"].append(debug["meat"])
                                    debug_store["Vhat"].append(debug["Vhat"])
                                    debug_store["dtil_sq_sum"].append(debug["dtil_sq_sum"])
                                    debug_store["cluster_sums"].append(debug["cluster_sums"])
                                    if diag is not None:
                                        debug_store["mY_oos_mse"].append(diag.get("mY_oos_mse"))
                                        debug_store["mD_oos_mse"].append(diag.get("mD_oos_mse"))

                    rep_df = pd.DataFrame(rep_rows)

                    for rule in buffer_rules:
                        cfg = rule_cfgs[T][rule]
                        if not cfg["feasible"]:
                            metrics = compute_extended_metrics(theta, [], [])
                        else:
                            df_mc = rep_df[rep_df["rule"] == rule]
                            metrics = compute_extended_metrics(theta, df_mc["theta_hat"], df_mc["se"])

                        summary_rows.append(
                            {
                                "N": int(N_i),
                                "T": int(T),
                                "rho": float(rho_i),
                                "confound_strength": float(gamma_i),
                                "rule": rule,
                                "B": int(cfg["B"]),
                                "B_target": int(cfg["B_target"]),
                                "B_over_T": float(cfg["B"] / T),
                                "train_share": float(cfg["train_share"]),
                                "train_share_min": float(cfg["train_share_min"]),
                                **metrics,
                            }
                        )

    if debug_store is not None and debug_path is not None and debug_store["theta_hat"]:
        np.savez(
            debug_path,
            theta_hat=np.asarray(debug_store["theta_hat"]),
            se=np.asarray(debug_store["se"]),
            Jhat=np.asarray(debug_store["Jhat"]),
            meat=np.asarray(debug_store["meat"]),
            Vhat=np.asarray(debug_store["Vhat"]),
            dtil_sq_sum=np.asarray(debug_store["dtil_sq_sum"]),
            cluster_sums=np.asarray(debug_store["cluster_sums"], dtype=float),
            mY_oos_mse=np.asarray(debug_store["mY_oos_mse"], dtype=float),
            mD_oos_mse=np.asarray(debug_store["mD_oos_mse"], dtype=float),
        )

    return pd.DataFrame(summary_rows)


def create_t_buffer_scaling_outputs(
    results_df,
    *,
    output_dir_tables="tables",
    output_dir_figures="figures",
    make_figure=True,
    basename="sim_t_buffer_scaling",
):
    os.makedirs(output_dir_tables, exist_ok=True)
    os.makedirs(output_dir_figures, exist_ok=True)

    # Table
    columns = [
        "T",
        "rule",
        "B",
        "train_share",
        "mean_theta",
        "bias",
        "rmse",
        "sd",
        "mean_se",
        "median_se",
        "se_ratio",
        "mean_ci_len",
        "mean_t",
        "median_abs_t",
        "frac_abs_t_gt_1p96",
        "coverage",
        "n_theta_invalid",
        "n_se_invalid",
    ]
    group_cols = []
    if results_df["N"].nunique() > 1:
        group_cols.append("N")
    if results_df["rho"].nunique() > 1:
        group_cols.append("rho")
    if results_df["confound_strength"].nunique() > 1:
        group_cols.append("confound_strength")

    tex_cols = group_cols + columns
    col_spec = "".join(["r"] * len(tex_cols))
    label_map = {
        "N": "$N$",
        "T": "$T$",
        "rho": "$\\rho$",
        "confound_strength": "$\\gamma$",
        "rule": "Rule",
        "B": "$B$",
        "train_share": "Train share",
        "mean_theta": "Mean $\\hat\\theta$",
        "bias": "Bias",
        "rmse": "RMSE",
        "sd": "SD",
        "mean_se": "Mean SE",
        "median_se": "Median SE",
        "se_ratio": "SE/SD",
        "mean_ci_len": "Mean CI len",
        "mean_t": "Mean $t$",
        "median_abs_t": "Median $|t|$",
        "frac_abs_t_gt_1p96": "Frac $|t|>1.96$",
        "coverage": "Coverage",
        "n_theta_invalid": "Bad $\\hat\\theta$",
        "n_se_invalid": "Bad SE",
    }

    tex = f"\\begin{{tabular}}{{{col_spec}}}\n"
    tex += "\\toprule\n"
    tex += " & ".join(label_map.get(c, c) for c in tex_cols) + " \\\\\n"
    tex += "\\midrule\n"
    for _, row in results_df.sort_values(group_cols + ["T", "rule"]).iterrows():
        b_disp = str(int(row["B"]))
        if "B_target" in row and np.isfinite(row["B_target"]) and int(row["B_target"]) != int(row["B"]):
            b_disp = f"{int(row['B'])} (target {int(row['B_target'])})"
        values = []
        for col in tex_cols:
            if col == "B":
                values.append(b_disp)
            elif col in {"T", "N", "n_theta_invalid", "n_se_invalid"}:
                values.append(str(int(row[col])))
            elif col in {"rho", "confound_strength"}:
                values.append(f"{row[col]:.2f}")
            elif col == "rule":
                values.append(str(row[col]))
            elif col in {"train_share", "mean_theta", "bias", "rmse", "sd", "mean_se", "median_se",
                         "se_ratio", "mean_ci_len", "mean_t", "median_abs_t", "frac_abs_t_gt_1p96", "coverage"}:
                values.append("--" if np.isnan(row[col]) else f"{row[col]:.2f}")
            else:
                values.append(str(row[col]))
        tex += " & ".join(values) + " \\\\\n"
    tex += "\\bottomrule\n"
    tex += "\\end{tabular}\n"

    with open(os.path.join(output_dir_tables, f"{basename}.tex"), "w", encoding="utf-8") as f:
        f.write(tex)

    if make_figure:
        # Figure: coverage vs T by rule
        plt.figure(figsize=(7, 4))
        for rule in results_df["rule"].unique():
            sub = results_df[results_df["rule"] == rule].sort_values("T")
            plt.plot(sub["T"], sub["coverage"], marker="o", label=rule, alpha=0.9)
        plt.axhline(0.95, color="red", linestyle="--", linewidth=1.5, label="Nominal 0.95")
        plt.xlabel("T")
        plt.ylabel("Coverage")
        plt.title("Coverage vs T for growing buffers")
        plt.legend()
        plt.grid(True, alpha=0.25)
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir_figures, f"{basename}_coverage.pdf"))
        plt.close()


def create_n_scaling_outputs(
    results_df,
    *,
    output_dir_tables="tables",
    output_dir_figures="figures",
    basename="sim_n_scaling_nonlinear",
):
    """
    Create table + bias/coverage plot for N-scaling checks.
    """
    os.makedirs(output_dir_tables, exist_ok=True)
    os.makedirs(output_dir_figures, exist_ok=True)

    columns = ["N", "learner", "mean_theta", "bias", "mean_se", "se_ratio", "coverage"]
    col_spec = "rr" + "r" * (len(columns) - 2)
    label_map = {
        "N": "$N$",
        "learner": "Learner",
        "mean_theta": "Mean $\\hat\\theta$",
        "bias": "Bias",
        "mean_se": "Mean SE",
        "se_ratio": "SE/SD",
        "coverage": "Coverage",
    }

    tex = f"\\begin{{tabular}}{{{col_spec}}}\n"
    tex += "\\toprule\n"
    tex += " & ".join(label_map.get(c, c) for c in columns) + " \\\\\n"
    tex += "\\midrule\n"
    for _, row in results_df.sort_values(["learner", "N"]).iterrows():
        values = []
        for col in columns:
            if col == "N":
                values.append(str(int(row[col])))
            elif col == "learner":
                values.append(str(row[col]))
            else:
                values.append("--" if np.isnan(row[col]) else f"{row[col]:.2f}")
        tex += " & ".join(values) + " \\\\\n"
    tex += "\\bottomrule\n"
    tex += "\\end{tabular}\n"

    with open(os.path.join(output_dir_tables, f"{basename}.tex"), "w", encoding="utf-8") as f:
        f.write(tex)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for learner in results_df["learner"].unique():
        sub = results_df[results_df["learner"] == learner].sort_values("N")
        axes[0].plot(sub["N"], sub["bias"], marker="o", label=learner, alpha=0.9)
        axes[1].plot(sub["N"], sub["coverage"], marker="o", label=learner, alpha=0.9)

    axes[0].axhline(0.0, color="black", linestyle="--", linewidth=1)
    axes[0].set_xlabel("N")
    axes[0].set_ylabel("Bias")
    axes[0].set_title("Bias vs N")
    axes[0].grid(True, alpha=0.25)

    axes[1].axhline(0.95, color="red", linestyle="--", linewidth=1.2, label="Nominal 0.95")
    axes[1].set_xlabel("N")
    axes[1].set_ylabel("Coverage")
    axes[1].set_title("Coverage vs N")
    axes[1].set_ylim([0, 1.05])
    axes[1].grid(True, alpha=0.25)
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir_figures, f"{basename}_bias_coverage.pdf"))
    plt.close()

def run_nuisance_mismatch_experiment(
    *,
    R=200,
    N=200,
    T=8,
    p=50,
    theta=1.0,
    rho=0.8,
    confound_strength=2.0,
    seed=123,
    learners=("lasso", "rf", "gbm"),
    rf_n_estimators=300,
    gbm_max_iter=80,
):
    """
    Compare DML performance under baseline vs stress nonlinearity for different learners.
    Returns a DataFrame with bias/RMSE/coverage by (dgp_kind, learner).
    """
    rows = []
    for dgp_kind in ("baseline", "stress"):
        for learner in learners:
            rep_rows = []
            grid_id = f"mismatch_{dgp_kind}_{learner}_rho{rho}_p{p}_g{confound_strength}"
            for r in range(R):
                rep_seed = stable_seed(seed, grid_id, r)
                df = make_panel(
                    N=N,
                    T=T,
                    p=p,
                    theta=theta,
                    rho=rho,
                    seed=rep_seed,
                    nonlinear=True,
                    nonlinear_kind=dgp_kind,
                    confound_strength=confound_strength,
                )
                theta_hat, se = dml_partialling_out(
                    df,
                    K=4,
                    learner=learner,
                    rf_n_estimators=rf_n_estimators,
                    gbm_max_iter=gbm_max_iter,
                    y_lags=1,
                    x_lags=1,
                    w_d_lags=1,
                )
                rep_rows.append({"theta_hat": theta_hat, "se": se})
            df_mc = pd.DataFrame(rep_rows)
            metrics = compute_inference_metrics(df_mc, theta, "theta_hat", "se")
            rows.append(
                {
                    "dgp_kind": dgp_kind,
                    "learner": learner,
                    **metrics,
                }
            )
    return pd.DataFrame(rows)


def create_nuisance_mismatch_figure(results_df, output_dir="figures", filename="sim_nuisance_mismatch_stress.pdf"):
    """
    Create a compact figure comparing bias and coverage across learners under baseline vs stress DGPs.
    """
    os.makedirs(output_dir, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.6))

    learners = ["lasso", "rf", "gbm"]
    dgp_kinds = ["baseline", "stress"]
    labels = {"baseline": "Baseline nonlinear", "stress": "Stress nonlinear"}
    x = np.arange(len(learners))
    width = 0.35

    for idx, dgp_kind in enumerate(dgp_kinds):
        sub = results_df[results_df["dgp_kind"] == dgp_kind].set_index("learner")
        bias_vals = [sub.loc[learner, "bias"] if learner in sub.index else np.nan for learner in learners]
        cov_vals = [sub.loc[learner, "coverage"] if learner in sub.index else np.nan for learner in learners]
        offset = (idx - 0.5) * width
        axes[0].bar(x + offset, bias_vals, width, label=labels[dgp_kind], alpha=0.85)
        axes[1].bar(x + offset, cov_vals, width, label=labels[dgp_kind], alpha=0.85)

    axes[0].axhline(0.0, color="black", linestyle="--", linewidth=1)
    axes[0].set_ylabel("Bias")
    axes[0].set_title("Bias by learner")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([s.upper() for s in learners])
    axes[0].grid(True, axis="y", alpha=0.25)

    axes[1].axhline(0.95, color="red", linestyle="--", linewidth=1.2, label="Nominal 0.95")
    axes[1].set_ylabel("Coverage")
    axes[1].set_ylim([0, 1.05])
    axes[1].set_title("Coverage by learner")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([s.upper() for s in learners])
    axes[1].grid(True, axis="y", alpha=0.25)

    handles, labels_out = axes[1].get_legend_handles_labels()
    axes[1].legend(handles, labels_out, loc="lower right", fontsize=8)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, filename))
    plt.close()

def create_output_figures(results_df, output_dir="figures"):
    """
    Create figures from results.
    """
    os.makedirs(output_dir, exist_ok=True)

    # Coverage plot
    methods = results_df["method"].unique()
    scenarios = results_df["scenario"].unique()

    fig, ax = plt.subplots(figsize=(10, 6))
    x_pos = np.arange(len(scenarios))
    width = 0.15

    for i, method in enumerate(methods):
        method_data = results_df[results_df["method"] == method]
        coverages = []
        for scen in scenarios:
            scen_method = method_data[method_data["scenario"] == scen]
            if len(scen_method) > 0:
                cov = scen_method.iloc[0]["coverage"]
                coverages.append(cov if not np.isnan(cov) else 0.0)
            else:
                coverages.append(0.0)
        ax.bar(x_pos + i * width, coverages, width, label=method, alpha=0.8)

    ax.axhline(0.95, color="red", linestyle="--", linewidth=2, label="Nominal 95%")
    ax.set_xlabel("Scenario")
    ax.set_ylabel("Coverage")
    ax.set_title("Coverage of 95% Confidence Intervals by Method and Scenario")
    ax.set_xticks(x_pos + width * (len(methods) - 1) / 2)
    ax.set_xticklabels(scenarios, rotation=45, ha="right")
    ax.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
    ax.set_ylim([0, 1.1])
    plt.tight_layout()
    plt.savefig(f"{output_dir}/sim_coverage_plot.pdf")
    plt.close()

    # Bias/RMSE plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    # Bias plot
    for method in methods:
        method_data = results_df[results_df["method"] == method]
        biases = []
        for scen in scenarios:
            scen_method = method_data[method_data["scenario"] == scen]
            if len(scen_method) > 0:
                biases.append(scen_method.iloc[0]["bias"])
            else:
                biases.append(0.0)
        ax1.plot(scenarios, biases, marker="o", label=method, alpha=0.8)

    ax1.axhline(0, color="black", linestyle="--", linewidth=1)
    ax1.set_xlabel("Scenario")
    ax1.set_ylabel("Bias")
    ax1.set_title("Bias by Method and Scenario")
    ax1.set_xticks(range(len(scenarios)))
    ax1.set_xticklabels(scenarios, rotation=45, ha="right")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # RMSE plot
    for method in methods:
        method_data = results_df[results_df["method"] == method]
        rmses = []
        for scen in scenarios:
            scen_method = method_data[method_data["scenario"] == scen]
            if len(scen_method) > 0:
                rmses.append(scen_method.iloc[0]["rmse"])
            else:
                rmses.append(0.0)
        ax2.plot(scenarios, rmses, marker="o", label=method, alpha=0.8)

    ax2.set_xlabel("Scenario")
    ax2.set_ylabel("RMSE")
    ax2.set_title("RMSE by Method and Scenario")
    ax2.set_xticks(range(len(scenarios)))
    ax2.set_xticklabels(scenarios, rotation=45, ha="right")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(f"{output_dir}/sim_bias_rmse_plot.pdf")
    plt.close()

def main():
    parser = argparse.ArgumentParser(description="Monte Carlo simulation for DML dynamic panel")
    parser.add_argument("--R", type=int, default=200, help="Number of replications (default: 200)")
    parser.add_argument("--seed", type=int, default=123, help="Random seed (default: 123)")
    parser.add_argument("--grid", type=str, default="small", choices=["small", "full"],
                        help="Scenario grid: 'small' (6 scenarios) or 'full' (32 scenarios) (default: small)")
    parser.add_argument("--learners", type=str, default="lasso", choices=["lasso", "rf", "both"],
                        help="Learners to use: 'lasso', 'rf', or 'both' (default: lasso)")
    parser.add_argument("--rf_min_leaf", type=int, default=10, help="RF min_samples_leaf (default: 10)")
    parser.add_argument("--rf_max_depth", type=int, default=None, help="RF max_depth (default: None)")
    parser.add_argument("--n_jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1),
                        help="Number of parallel jobs (default: max(1, cpu_count()-1))")
    parser.add_argument("--chunk_size", type=int, default=10,
                        help="Replications per parallel chunk (default: 10)")
    parser.add_argument("--checkpoint_every", type=int, default=10,
                        help="Write partials every N reps in serial mode (default: 10)")
    parser.add_argument("--out_dir", type=str, default=None,
                        help="Optional output base dir for checkpoints/partials")
    parser.add_argument("--no_plots", action="store_true", 
                        help="Skip figure generation (faster, for table-only runs)")
    parser.add_argument(
        "--y_lags",
        type=int,
        default=1,
        help="Number of outcome lags to include in W (default: 1).",
    )
    parser.add_argument(
        "--x_lags",
        type=int,
        default=1,
        help="Number of control lags to include in W (default: 1).",
    )
    parser.add_argument(
        "--w_d_lags",
        type=int,
        default=1,
        help="Number of treatment-history lags to include in W (default: 1).",
    )

    parser.add_argument(
        "--run_t_buffer_experiment",
        action="store_true",
        help="Run an additional T/B_T scaling experiment (better matches asymptotic theory).",
    )
    parser.add_argument(
        "--only_t_buffer_experiment",
        action="store_true",
        help="Skip the main scenario grid and run only the T/B_T scaling experiment.",
    )
    parser.add_argument(
        "--only_mismatch",
        action="store_true",
        help="Run only the nuisance misspecification stress test and skip other outputs.",
    )
    parser.add_argument(
        "--mismatch_rf_estimators",
        type=int,
        default=300,
        help="RF trees for mismatch stress test (default: 300).",
    )
    parser.add_argument(
        "--mismatch_gbm_max_iter",
        type=int,
        default=80,
        help="GBM boosting iterations for mismatch stress test (default: 80).",
    )
    parser.add_argument(
        "--t_buffer_T_values",
        type=str,
        default="8,12,20,40,80",
        help="Comma-separated T values for the scaling experiment (default: 8,12,20,40,80).",
    )
    parser.add_argument(
        "--t_buffer_rules",
        type=str,
        default="B0,Blog,Bsqrt",
        help="Comma-separated buffer rules among {B0,Blog,Bsqrt} (default: B0,Blog,Bsqrt).",
    )
    parser.add_argument(
        "--t_buffer_R",
        type=int,
        default=None,
        help="Replications for the scaling experiment (default: use --R).",
    )

    args = parser.parse_args()

    # Fixed parameters
    N = 200
    T = 8
    theta = 1.0

    # Parse learners
    if args.learners == "both":
        learners = ["lasso", "rf"]
    else:
        learners = [args.learners]

    if args.only_mismatch:
        print("Running nuisance misspecification stress test only...")
        mismatch_df = run_nuisance_mismatch_experiment(
            R=args.R,
            N=N,
            T=T,
            p=50,
            theta=theta,
            rho=0.8,
            confound_strength=2.0,
            seed=args.seed,
            learners=("lasso", "rf", "gbm"),
            rf_n_estimators=args.mismatch_rf_estimators,
            gbm_max_iter=args.mismatch_gbm_max_iter,
        )
        create_nuisance_mismatch_figure(
            mismatch_df,
            output_dir="figures",
            filename="sim_nuisance_mismatch_stress.pdf",
        )
        return

    if args.only_t_buffer_experiment:
        args.run_t_buffer_experiment = True

    if not args.only_t_buffer_experiment:
        print(f"Running Monte Carlo with R={args.R}, grid={args.grid}, learners={learners}")
        print(f"RF tuning: min_leaf={args.rf_min_leaf}, max_depth={args.rf_max_depth}")
        print(f"Parallel: n_jobs={args.n_jobs}, chunk_size={args.chunk_size}, checkpoint_every={args.checkpoint_every}")
        print(f"W lags (y/x/d_w)={args.y_lags}/{args.x_lags}/{args.w_d_lags}")
        if args.no_plots:
            print("Skipping figure generation (--no_plots flag set)")

        # Run grid MC
        results_df = run_grid_mc(
            R=args.R, N=N, T=T, theta=theta, seed=args.seed,
            grid_type=args.grid, learners=learners,
            rf_min_leaf=args.rf_min_leaf, rf_max_depth=args.rf_max_depth,
            n_jobs=args.n_jobs,
            chunk_size=args.chunk_size,
            checkpoint_every=args.checkpoint_every,
            out_dir=args.out_dir,
            y_lags=args.y_lags,
            x_lags=args.x_lags,
            w_d_lags=args.w_d_lags,
        )

        # Create outputs
        create_output_tables(results_df)
        
        if not args.no_plots:
            create_output_figures(results_df)
        else:
            print("Skipping figure generation...")
        
        print("\nRunning nuisance misspecification stress test (baseline vs stress nonlinearity)...")
        mismatch_df = run_nuisance_mismatch_experiment(
            R=args.R,
            N=N,
            T=T,
            p=50,
            theta=theta,
            rho=0.8,
            confound_strength=2.0,
            seed=args.seed,
            learners=("lasso", "rf", "gbm"),
            rf_n_estimators=args.mismatch_rf_estimators,
            gbm_max_iter=args.mismatch_gbm_max_iter,
        )
        create_nuisance_mismatch_figure(
            mismatch_df,
            output_dir="figures",
            filename="sim_nuisance_mismatch_stress.pdf",
        )

        # Run buffer sensitivity experiment
        print("\nRunning buffer sensitivity experiment (rho=0.8, p=50, gamma=2.0)...")
        buffer_results = run_buffer_sensitivity(
            R=args.R, N=N, T=T, p=50, theta=theta, rho=0.8, seed=args.seed,
            buffer_values=[0, 1, 2], learner="lasso", confound_strength=2.0, nonlinear=True,
            y_lags=args.y_lags, x_lags=args.x_lags, w_d_lags=args.w_d_lags
        )
        create_buffer_sensitivity_table(buffer_results)

    if args.run_t_buffer_experiment:
        t_vals = _parse_int_csv(args.t_buffer_T_values, name="t_buffer_T_values")
        rules = [x.strip() for x in str(args.t_buffer_rules).split(",") if x.strip() != ""]
        R_tb = int(args.t_buffer_R) if args.t_buffer_R is not None else int(args.R)
        print(
            f"\nRunning T/B_T scaling experiment (R={R_tb}, learner=lasso, rules={rules}, T_values={t_vals})..."
        )
        tbuf_results = run_t_buffer_scaling_experiment(
            R=R_tb,
            N=N,
            T_values=tuple(t_vals),
            p=50,
            theta=theta,
            rho=0.8,
            seed=args.seed,
            learner="lasso",
            confound_strength=2.0,
            nonlinear=True,
            K=4,
            buffer_rules=tuple(rules),
            n_jobs=args.n_jobs,
            y_lags=args.y_lags,
            x_lags=args.x_lags,
            w_d_lags=args.w_d_lags,
        )
        create_t_buffer_scaling_outputs(
            tbuf_results,
            output_dir_tables="tables",
            output_dir_figures="figures",
            make_figure=not args.no_plots,
            basename="sim_t_buffer_scaling",
        )
        if args.no_plots:
            print("Wrote scaling experiment table: tables/sim_t_buffer_scaling.tex (figure skipped: --no_plots)")
        else:
            print(
                "Wrote scaling experiment outputs: tables/sim_t_buffer_scaling.tex, "
                "figures/sim_t_buffer_scaling_coverage.pdf"
            )

    if not args.only_t_buffer_experiment:
        print(f"\nCompleted! Results written to tables/")
        if not args.no_plots:
            print("Results also written to figures/")
        print(f"\nSummary statistics:")
        print(results_df.groupby(["scenario", "method"])[["bias", "rmse", "coverage"]].mean())

        # Also run the old simulation to preserve old outputs
        if not args.no_plots:
            print("\nRunning legacy simulation to preserve old outputs...")
            legacy_run_mc(
                R=60,
                N=200,
                T=8,
                p=20,
                theta=1.0,
                rho=0.4,
                seed=123,
                y_lags=args.y_lags,
                x_lags=args.x_lags,
                w_d_lags=args.w_d_lags,
            )
            print("Legacy outputs preserved: tables/sim_results.tex, figures/sim_hist.pdf")
        else:
            print("\nSkipping legacy simulation (--no_plots flag set)")

def legacy_run_mc(R=100, N=200, T=8, p=20, theta=1.0, rho=0.4, seed=123, y_lags=1, x_lags=1, w_d_lags=1):
    """
    Legacy MC function to preserve old outputs.
    Uses old naive_plugin (which is actually orthogonal-no-split).
    """
    rng = np.random.default_rng(seed)

    rows = []
    for r in range(R):
        df = make_panel(N=N, T=T, p=p, theta=theta, rho=rho, seed=int(rng.integers(0, 10**9)), nonlinear=True, confound_strength=1.0)

        fe, _, _ = fe_ols(df, y_lags=y_lags, x_lags=x_lags, w_d_lags=w_d_lags)  # Get theta_hat, ignore SE for legacy
        plug_lasso = orthogonal_no_split(
            df, learner="lasso", y_lags=y_lags, x_lags=x_lags, w_d_lags=w_d_lags
        )[0]  # Old naive_plugin
        dml_lasso, se_lasso = dml_partialling_out(
            df, K=4, learner="lasso", y_lags=y_lags, x_lags=x_lags, w_d_lags=w_d_lags
        )
        dml_rf, se_rf = dml_partialling_out(
            df, K=4, learner="rf", y_lags=y_lags, x_lags=x_lags, w_d_lags=w_d_lags
        )

        rows.append({
            "rep": r,
            "fe_ols": fe,
            "plugin_lasso": plug_lasso,
            "dml_lasso": dml_lasso,
            "se_lasso": se_lasso,
            "dml_rf": dml_rf,
            "se_rf": se_rf,
        })

    df_mc = pd.DataFrame(rows)
    
    def legacy_summarize(df, theta_true):
        def summ(col):
            x = df[col].to_numpy()
            return {
                "mean": float(np.mean(x)),
                "sd": float(np.std(x, ddof=1)),
                "bias": float(np.mean(x) - theta_true),
                "rmse": float(np.sqrt(np.mean((x - theta_true) ** 2))),
            }

        s = {
            "FE-OLS (linear X)": summ("fe_ols"),
            "Naive plug-in (Lasso)": summ("plugin_lasso"),
            "DML (Lasso, cross-fit)": summ("dml_lasso"),
            "DML (RF, cross-fit)": summ("dml_rf"),
        }
        return pd.DataFrame(s).T

    tab = legacy_summarize(df_mc, theta)
    
    os.makedirs("tables", exist_ok=True)
    os.makedirs("figures", exist_ok=True)
    
    tab = tab.rename(index={
        "FE-OLS (linear X)": "FE-OLS (linear controls)",
        "Naive plug-in (Lasso)": "Naive plug-in (Lasso, no split)",
        "DML (Lasso, cross-fit)": "DML (Lasso, blocked-time)",
        "DML (RF, cross-fit)": "DML (RF, blocked-time)",
    })
    
    tex = tab.to_latex(
        float_format="%.3f",
        escape=False,
        index=True,
        header=True,
        bold_rows=False,
        column_format="lcccc",
        longtable=False,
        caption=False,
        label=False,
    )
    
    with open("tables/sim_results.tex", "w", encoding="utf-8") as f:
        f.write(tex)
    
    plt.figure()
    plt.hist(df_mc["fe_ols"], bins=20, alpha=0.7, label="FE-OLS")
    plt.hist(df_mc["plugin_lasso"], bins=20, alpha=0.7, label="Naive plug-in (Lasso)")
    plt.hist(df_mc["dml_lasso"], bins=20, alpha=0.7, label="DML (Lasso)")
    plt.hist(df_mc["dml_rf"], bins=20, alpha=0.7, label="DML (RF)")
    plt.axvline(theta, linestyle="--", linewidth=2, label="True $\\theta_0$")
    plt.xlabel("Estimate")
    plt.ylabel("Frequency")
    plt.legend()
    plt.tight_layout()
    plt.savefig("figures/sim_hist.pdf")
    plt.close()

if __name__ == "__main__":
    main()
