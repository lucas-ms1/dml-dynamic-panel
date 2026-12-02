import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.run_core_dml_smoke_diagnostics import (
    DgpSpec,
    OracleStaticSpec,
    SUMMARY_COLUMNS,
    SmokeJob,
    aggregate_summary,
    build_smoke_jobs,
    generate_balanced_panel,
    run_oracle_linear_replication,
    run_oracle_xonly_replication,
    run_one_replication,
    write_outputs,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def test_generate_balanced_panel_expected_columns_and_dimensions():
    spec = DgpSpec(n_units=5, n_periods=7, p=6, nonlinear=True)

    df, w_cols, theta0 = generate_balanced_panel(spec, seed=123)

    assert len(df) == 5 * 7
    assert df["unit"].nunique() == 5
    assert df["date"].nunique() == 7
    assert set(df.groupby("unit").size()) == {7}
    assert {"unit", "date", "t", "y", "d", "y_lag1"}.issubset(df.columns)
    assert {f"x{i}" for i in range(6)}.issubset(df.columns)
    assert w_cols == ["y_lag1"] + [f"x{i}" for i in range(6)]
    assert theta0 == spec.theta0


def test_generate_balanced_panel_can_omit_y_lag_control():
    spec = DgpSpec(n_units=5, n_periods=7, p=6, nonlinear=False, include_y_lag_control=False)

    df, w_cols, theta0 = generate_balanced_panel(spec, seed=124)

    assert "y_lag1" in df.columns
    assert "y_lag1" not in w_cols
    assert w_cols == [f"x{i}" for i in range(6)]
    assert theta0 == spec.theta0


def test_one_replication_returns_finite_estimate_and_diagnostics():
    job = SmokeJob(
        scenario="unit_test_linear",
        setting_id="fold_B0_L1",
        dgp=DgpSpec(n_units=10, n_periods=10, p=6, rho_u=0.1, rho_v=0.1),
        demeaning="fold",
        buffer=0,
        lag_purge=1,
        k_folds=2,
        lasso_alpha_y=0.02,
        lasso_alpha_d=0.02,
    )

    row = run_one_replication(job, rep=0, base_seed=456, quiet=True)

    assert row["success"] is True
    assert np.isfinite(row["theta_hat"])
    assert np.isfinite(row["se"])
    assert row["effective_buffer"] == 1
    assert np.isfinite(row["score_autocorr_lag1"]) or pd.isna(row["score_autocorr_lag1"])
    assert np.isfinite(row["effective_sample_share"])
    assert np.isfinite(row["max_score_weight_share"])


def test_oracle_replication_returns_finite_estimate_and_coverage_indicator():
    job = SmokeJob(
        scenario="oracle_linear_success",
        setting_id="oracle_known_nuisance",
        dgp=OracleStaticSpec(n_units=10, n_periods=10, p=6),
        demeaning="oracle",
        buffer=0,
        lag_purge=0,
        k_folds=1,
        learner="oracle",
    )

    row = run_oracle_linear_replication(job, rep=0, base_seed=789)

    assert row["success"] is True
    assert row["scenario"] == "oracle_linear_success"
    assert np.isfinite(row["theta_hat"])
    assert np.isfinite(row["se"])
    assert row["coverage_95"] in {0.0, 1.0}


def test_oracle_linear_success_appears_in_aggregated_summary():
    job = SmokeJob(
        scenario="oracle_linear_success",
        setting_id="oracle_known_nuisance",
        dgp=OracleStaticSpec(n_units=10, n_periods=10, p=6),
        demeaning="oracle",
        buffer=0,
        lag_purge=0,
        k_folds=1,
        learner="oracle",
    )
    row = run_oracle_linear_replication(job, rep=0, base_seed=790)

    summary = aggregate_summary(pd.DataFrame([row]), R_requested=1)

    assert "oracle_linear_success" in set(summary["scenario"])
    assert summary.loc[0, "R_completed"] == 1
    assert summary.loc[0, "failure_count"] == 0


def test_xonly_oracle_replication_returns_finite_estimate_and_coverage_indicator():
    job = SmokeJob(
        scenario="buffer_isolation_xonly_oracle",
        setting_id="fold_oracle_B1_L1",
        dgp=DgpSpec(
            n_units=10,
            n_periods=12,
            p=6,
            phi_y=0.0,
            pi_y=0.0,
            rho_u=0.6,
            rho_v=0.6,
            rho_x=0.5,
            include_y_lag_control=False,
        ),
        demeaning="fold_oracle",
        buffer=1,
        lag_purge=1,
        k_folds=2,
        learner="oracle_xonly",
    )

    row = run_oracle_xonly_replication(job, rep=0, base_seed=791)

    assert row["success"] is True
    assert row["scenario"] == "buffer_isolation_xonly_oracle"
    assert np.isfinite(row["theta_hat"])
    assert np.isfinite(row["se"])
    assert row["coverage_95"] in {0.0, 1.0}


def test_nonquick_jobs_include_full_buffer_isolation_grid():
    jobs = build_smoke_jobs(quick=False)
    buffer_jobs = [job for job in jobs if job.scenario == "buffer_isolation_linear_serial"]

    assert {job.setting_id for job in buffer_jobs} == {
        "fold_B0_L1",
        "fold_B1_L1",
        "fold_B2_L1",
        "fold_B4_L1",
    }
    assert {job.buffer for job in buffer_jobs} == {0, 1, 2, 4}
    assert {job.lag_purge for job in buffer_jobs} == {1}
    assert all(job.dgp.phi_y == 0.0 and job.dgp.pi_y == 0.0 for job in buffer_jobs)


def test_nonquick_jobs_include_full_xonly_buffer_isolation_grid():
    jobs = build_smoke_jobs(quick=False)
    xonly_jobs = [job for job in jobs if job.scenario == "buffer_isolation_xonly_linear_serial"]

    assert {job.setting_id for job in xonly_jobs} == {
        "fold_B0_L1",
        "fold_B1_L1",
        "fold_B2_L1",
        "fold_B4_L1",
    }
    assert {job.buffer for job in xonly_jobs} == {0, 1, 2, 4}
    assert {job.lag_purge for job in xonly_jobs} == {1}
    assert all(job.dgp.include_y_lag_control is False for job in xonly_jobs)
    assert all(job.dgp.phi_y == 0.0 and job.dgp.pi_y == 0.0 for job in xonly_jobs)


def test_aggregate_summary_has_required_columns():
    rows = pd.DataFrame(
        [
            {
                "scenario": "s",
                "setting_id": "fold",
                "demeaning": "fold",
                "buffer": 1,
                "lag_purge": 1,
                "effective_buffer": 2,
                "success": True,
                "theta0": 0.5,
                "theta_hat": 0.52,
                "se": 0.1,
                "coverage_95": 1.0,
                "abs_bias_to_se": 0.2,
                "score_autocorr_lag1": 0.1,
                "effective_sample_share": 0.8,
                "max_score_weight_share": 0.05,
                "demeaning_gap": np.nan,
            },
            {
                "scenario": "s",
                "setting_id": "fold",
                "demeaning": "fold",
                "buffer": 1,
                "lag_purge": 1,
                "effective_buffer": 2,
                "success": False,
                "theta0": 0.5,
                "theta_hat": np.nan,
                "se": np.nan,
                "coverage_95": np.nan,
                "abs_bias_to_se": np.nan,
                "score_autocorr_lag1": np.nan,
                "effective_sample_share": np.nan,
                "max_score_weight_share": np.nan,
                "demeaning_gap": np.nan,
            },
        ]
    )

    summary = aggregate_summary(rows, R_requested=2)

    assert list(summary.columns) == SUMMARY_COLUMNS
    assert summary.loc[0, "R_completed"] == 1
    assert summary.loc[0, "failure_count"] == 1
    assert summary.loc[0, "bias"] == 0.020000000000000018


def test_write_outputs_adds_stop_rule_notes(tmp_path):
    def row(scenario, setting_id, demeaning, buffer, lag_purge, bias, coverage):
        return {
            "scenario": scenario,
            "setting_id": setting_id,
            "demeaning": demeaning,
            "buffer": buffer,
            "lag_purge": lag_purge,
            "effective_buffer": buffer + lag_purge,
            "R_requested": 2,
            "R_completed": 2,
            "theta0": 0.5,
            "mean_theta_hat": 0.5 + bias,
            "bias": bias,
            "empirical_sd": 0.1,
            "mean_se": 0.1,
            "coverage_95": coverage,
            "mean_abs_bias_to_se": abs(bias) / 0.1,
            "mean_score_autocorr_lag1": 0.0,
            "mean_effective_sample_share": 0.8,
            "mean_max_score_weight_share": 0.05,
            "mean_demeaning_gap": np.nan,
            "failure_count": 0,
        }

    summary = pd.DataFrame(
        [
            row("oracle_linear_success", "oracle_known_nuisance", "oracle", 0, 0, 0.01, 1.0),
            row("linear_sparse_success", "fold_B1_L1", "fold", 1, 1, 0.02, 0.95),
            row("buffer_isolation_xonly_oracle", "fold_oracle_B0_L1", "fold_oracle", 0, 1, 0.01, 1.0),
            row("buffer_isolation_xonly_oracle", "fold_oracle_B4_L1", "fold_oracle", 4, 1, 0.01, 1.0),
            row("buffer_isolation_xonly_linear_serial", "fold_B0_L1", "fold", 0, 1, 0.02, 1.0),
            row("buffer_isolation_xonly_linear_serial", "fold_B4_L1", "fold", 4, 1, 0.02, 1.0),
            row("buffer_isolation_linear_serial", "fold_B0_L1", "fold", 0, 1, 0.08, 0.75),
            row("buffer_isolation_linear_serial", "fold_B1_L1", "fold", 1, 1, 0.05, 0.85),
            row("buffer_isolation_linear_serial", "fold_B2_L1", "fold", 2, 1, 0.03, 0.90),
            row("buffer_isolation_linear_serial", "fold_B4_L1", "fold", 4, 1, 0.02, 0.95),
            row("buffer_lag_purge_sensitivity", "fold_B0_L1", "fold", 0, 1, -0.12, 0.35),
            row("buffer_lag_purge_sensitivity", "fold_B2_L1", "fold", 2, 1, -0.10, 0.40),
        ],
        columns=SUMMARY_COLUMNS,
    )
    outdir = tmp_path / "report"

    write_outputs(
        replications=pd.DataFrame(),
        summary=summary,
        outdir=outdir,
        R_requested=2,
        seed=123,
        quick=False,
    )

    report = (outdir / "run_report.md").read_text(encoding="utf-8")
    assert "## Stop-rule notes" in report
    assert "Buffer-isolation x-only oracle result" in report
    assert "Buffer-isolation x-only Lasso result" in report
    assert "X plus lagged-outcome serial-error stress result" in report
    assert "Combined serial-dependence + dynamic-bias stress" in report
    assert "Debug classification" in report


def test_quick_cli_writes_expected_outputs(tmp_path):
    outdir = tmp_path / "core_smoke"
    script = PROJECT_ROOT / "scripts" / "run_core_dml_smoke_diagnostics.py"

    completed = subprocess.run(
        [sys.executable, str(script), "--quick", "--R", "1", "--outdir", str(outdir)],
        cwd=PROJECT_ROOT,
        text=True,
        capture_output=True,
        timeout=120,
        check=False,
    )

    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert (outdir / "summary.csv").exists()
    assert (outdir / "summary.json").exists()
    assert (outdir / "replications.csv").exists()
    report = (outdir / "run_report.md").read_text(encoding="utf-8")
    assert "These are smoke tests, not final Monte Carlo evidence." in report

    payload = json.loads((outdir / "summary.json").read_text(encoding="utf-8"))
    assert payload["quick"] is True
    assert payload["R_requested"] == 1
    assert len(payload["summary"]) >= 4
