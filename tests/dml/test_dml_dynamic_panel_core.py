import numpy as np
import pandas as pd

from src.dml.dml_dynamic_panel import run_dml_dynamic_panel


def _small_balanced_panel(seed=123, n_units=8, n_periods=12):
    rng = np.random.default_rng(seed)
    units = np.repeat(np.arange(n_units), n_periods)
    period_idx = np.tile(np.arange(n_periods), n_units)
    dates = np.tile(pd.date_range("2000-01-01", periods=n_periods, freq="MS"), n_units)

    unit_fe = rng.normal(scale=0.5, size=n_units)
    w1 = rng.normal(size=n_units * n_periods)
    w2 = rng.normal(size=n_units * n_periods) + 0.05 * period_idx
    d = 0.6 * w1 - 0.3 * w2 + unit_fe[units] + rng.normal(scale=0.4, size=n_units * n_periods)
    y = 0.8 * d + 0.4 * w1 + 0.2 * w2 + unit_fe[units] + rng.normal(scale=0.4, size=n_units * n_periods)

    return pd.DataFrame(
        {
            "unit": units,
            "date": dates,
            "y": y,
            "d": d,
            "w1": w1,
            "w2": w2,
        }
    )


def _run_smoke(**kwargs):
    return run_dml_dynamic_panel(
        df=_small_balanced_panel(),
        unit_col="unit",
        time_col="date",
        y_col="y",
        d_col="d",
        w_cols=["w1", "w2"],
        k_folds=3,
        buffer_periods=kwargs.pop("buffer_periods", 0),
        learner="lasso_fixed",
        lasso_alpha_y=0.01,
        lasso_alpha_d=0.01,
        lasso_max_iter=1000,
        standardize=True,
        impute=True,
        progress_prefix="test",
        **kwargs,
    )


def test_run_dml_dynamic_panel_defaults_to_fold_demeaning():
    res = _run_smoke(lag_purge_periods=1)

    assert res["demeaning"] == "fold"
    assert np.isfinite(res["theta_hat"])
    assert res["lag_purge_periods"] == 1
    assert res["effective_buffer_periods"] == 1


def test_run_dml_dynamic_panel_global_demeaning_still_works():
    res = _run_smoke(demeaning="global")

    assert res["demeaning"] == "global"
    assert np.isfinite(res["theta_hat"])


def test_fold_ols_matches_closed_form_slope_and_clustered_se():
    n_units, n_dates = 8, 12
    panel = _small_balanced_panel(n_units=n_units, n_periods=n_dates)
    result = run_dml_dynamic_panel(
        df=panel, unit_col="unit", time_col="date", y_col="y", d_col="d",
        w_cols=["w1"], k_folds=3, buffer_periods=1, lag_purge_periods=1,
        learner="ols", demeaning="fold", impute=False, standardize=False,
    )

    # Reconstruct the two training-only regressions directly for each time block.
    raw = panel[["w1", "y", "d"]].to_numpy().reshape(n_units, n_dates, 3)
    residuals = np.empty((n_units, n_dates, 2))
    dates = np.arange(n_dates)
    for test_dates in np.split(dates, 3):
        train = (dates < test_dates[0] - 2) | (dates > test_dates[-1] + 2)
        centered = raw - raw[:, train].mean(axis=1, keepdims=True)
        design = centered[:, train, 0].reshape(-1)
        targets = centered[:, train, 1:].reshape(-1, 2)
        slopes = (design @ targets) / (design @ design)
        held_out = centered[:, test_dates]
        residuals[:, test_dates] = held_out[:, :, 1:] - held_out[:, :, :1] * slopes

    y_resid, d_resid = residuals[:, :, 0], residuals[:, :, 1]
    denominator = np.sum(d_resid**2)
    slope = np.sum(d_resid * y_resid) / denominator
    unit_score = (d_resid * (y_resid - slope * d_resid)).sum(axis=1)
    se = np.sqrt(n_units / (n_units - 1)) * np.linalg.norm(unit_score) / denominator
    np.testing.assert_allclose([result["theta_hat"], result["se"]], [slope, se], rtol=1e-12)


def test_result_diagnostics_include_buffer_lag_purge_and_excluded_counts():
    res = _run_smoke(buffer_periods=1, lag_purge_periods=1)

    assert res["buffer_periods"] == 1
    assert res["lag_purge_periods"] == 1
    assert res["effective_buffer_periods"] == 2
    assert len(res["fold_diagnostics"]) == 3
    assert all("n_train_dates" in fold for fold in res["fold_diagnostics"])
    assert all("n_test_dates" in fold for fold in res["fold_diagnostics"])
    assert all("n_excluded_dates" in fold for fold in res["fold_diagnostics"])
    assert all(fold["effective_buffer"] == 2 for fold in res["fold_diagnostics"])
    assert any(fold["n_excluded_dates"] > 0 for fold in res["fold_diagnostics"])


def test_run_dml_dynamic_panel_omits_residual_payload_by_default():
    res = _run_smoke()

    assert "residuals" not in res


def test_run_dml_dynamic_panel_can_return_post_estimation_residuals():
    res = _run_smoke(return_residuals=True, lag_purge_periods=1)

    residuals = res["residuals"]
    required = {"unit", "time", "fold", "y_tilde", "d_tilde", "score"}
    assert required.issubset(residuals.columns)
    assert len(residuals) == res["n_obs"]
    assert np.isfinite(residuals["score"]).all()
    assert set(residuals["fold"]).issubset({1, 2, 3})
