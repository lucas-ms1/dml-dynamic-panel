import numpy as np
import pandas as pd

from src.dml.diagnostics import (
    bias_to_se,
    score_autocorrelation,
    score_leverage_summary,
    standardized_demeaning_gap,
    summarize_fold_diagnostics,
)


def test_standardized_demeaning_gap_thresholds():
    fold = {"theta_hat": 1.0, "se": 1.0}

    assert standardized_demeaning_gap(fold, {"theta_hat": 1.5})["flag"] == "pass"
    assert standardized_demeaning_gap(fold, {"theta_hat": 1.75})["flag"] == "warn"
    assert standardized_demeaning_gap(fold, {"theta_hat": 2.1})["flag"] == "fail"


def test_bias_to_se_thresholds():
    assert bias_to_se(theta_hat=1.2, theta0=1.0, se=1.0)["flag"] == "pass"
    assert bias_to_se(theta_hat=1.4, theta0=1.0, se=1.0)["flag"] == "warn"
    assert bias_to_se(theta_hat=1.6, theta0=1.0, se=1.0)["flag"] == "fail"


def test_score_autocorrelation_returns_lag_rows():
    residuals = pd.DataFrame({
        "unit": [1, 1, 1, 1, 2, 2, 2, 2],
        "time": [1, 2, 3, 4, 1, 2, 3, 4],
        "score": [1.0, 2.0, 3.0, 4.0, 2.0, 3.0, 4.0, 5.0],
    })

    acf = score_autocorrelation(residuals, max_lag=2)

    assert list(acf["lag"]) == [1, 2]
    assert list(acf["n_units"]) == [2, 2]
    assert np.allclose(acf["autocorrelation"], [1.0, 1.0])


def test_score_leverage_summary_flags_high_leverage_case():
    residuals = pd.DataFrame({"d_tilde": [100.0, 1.0, 1.0, 1.0]})

    summary = score_leverage_summary(residuals)

    assert summary["flag"] == "fail"
    assert summary["max_weight_share"] > 0.5
    assert summary["effective_sample_share"] < 0.5


def test_summarize_fold_diagnostics_reads_buffer_and_lag_purge_fields():
    result = {
        "buffer_periods": 1,
        "lag_purge_periods": 2,
        "effective_buffer_periods": 3,
        "fold_diagnostics": [
            {
                "fold": 1,
                "train_size": 10,
                "test_size": 5,
                "n_train_dates": 4,
                "n_test_dates": 2,
                "n_excluded_dates": 3,
                "buffer": 1,
                "lag_purge": 2,
                "effective_buffer": 3,
            }
        ],
    }

    summary = summarize_fold_diagnostics(result)

    assert list(summary.columns) == [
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
    assert summary.loc[0, "lag_purge"] == 2
    assert summary.loc[0, "effective_buffer"] == 3
