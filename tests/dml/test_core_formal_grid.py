import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

from scripts.run_core_dml_formal_grid import (
    REQUIRED_IMPLEMENTED_FAMILIES,
    SUMMARY_COLUMNS,
    aggregate_summary,
    build_scenario_registry,
    run_grid,
    run_spec_replication,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def test_formal_registry_includes_required_families_and_no_pending_dgp4():
    specs = build_scenario_registry(quick=True)
    implemented = {spec.scenario_family for spec in specs if spec.implemented}
    pending = {spec.scenario_family for spec in specs if not spec.implemented}

    assert REQUIRED_IMPLEMENTED_FAMILIES.issubset(implemented)
    assert "dgp4_nickell_dynamic_stress" in implemented
    assert "dgp4_nickell_gmm_pending" not in pending


def test_dgp4_registry_includes_fe_dml_and_gmm_estimators():
    specs = build_scenario_registry(quick=True)
    dgp4 = [spec for spec in specs if spec.scenario_family == "dgp4_nickell_dynamic_stress"]

    assert dgp4
    assert {spec.estimator_settings["estimator"] for spec in dgp4} == {"fe_ols", "within_dml", "diff_gmm"}
    assert {spec.nickell_spec.n_periods for spec in dgp4 if spec.nickell_spec is not None} >= {8, 12}


def test_dgp4_replications_return_controlled_rows():
    specs = build_scenario_registry(quick=True)
    wanted = {
        "T8_fe_ols": None,
        "T8_within_dml": None,
        "T8_diff_gmm": None,
    }
    for spec in specs:
        if spec.scenario_family == "dgp4_nickell_dynamic_stress" and spec.scenario_id in wanted:
            wanted[spec.scenario_id] = spec

    assert all(spec is not None for spec in wanted.values())
    rows = {
        key: run_spec_replication(spec, rep=0, seed=20260702, quiet=True)
        for key, spec in wanted.items()
    }

    assert rows["T8_fe_ols"]["success"] is True
    assert pd.notna(rows["T8_fe_ols"]["theta_hat"])
    assert pd.notna(rows["T8_fe_ols"]["phi_hat"])
    assert rows["T8_within_dml"]["success"] is True
    assert pd.notna(rows["T8_within_dml"]["theta_hat"])
    assert "success" in rows["T8_diff_gmm"]
    if rows["T8_diff_gmm"]["success"]:
        assert pd.notna(rows["T8_diff_gmm"]["theta_hat"])
        assert pd.notna(rows["T8_diff_gmm"]["phi_hat"])
    else:
        assert rows["T8_diff_gmm"]["error"]


def test_dgp5_registry_includes_oracle_and_lasso_variants():
    specs = build_scenario_registry(quick=True)
    dgp5 = {(spec.scenario_family, spec.runner, spec.expected_role) for spec in specs if spec.scenario_family.startswith("dgp5_")}

    assert ("dgp5_nonlinear_oracle_success", "nonlinear_oracle", "success") in dgp5
    assert ("dgp5_nonlinear_lasso_failure", "nonlinear_estimator", "failure") in dgp5


def test_dgp5_oracle_replication_returns_finite_estimate():
    spec = next(
        spec for spec in build_scenario_registry(quick=True)
        if spec.scenario_family == "dgp5_nonlinear_oracle_success"
    )

    row = run_spec_replication(spec, rep=0, seed=20260702, quiet=True)

    assert row["success"] is True
    assert pd.notna(row["theta_hat"])
    assert pd.notna(row["se"])
    assert row["coverage_95"] in {0.0, 1.0}


def test_dgp5_summary_supports_multiple_variants():
    _, summary, _ = run_grid(
        R=1,
        seed=20260702,
        quick=True,
        scenario_filter="dgp5_nonlinear_oracle_success,dgp5_nonlinear_lasso_failure",
        quiet=True,
    )

    families = set(summary["scenario_family"])
    assert "dgp5_nonlinear_oracle_success" in families
    assert "dgp5_nonlinear_lasso_failure" in families
    assert set(summary["failure_count"]) == {0}


def test_formal_summary_aggregation_has_required_columns():
    rows = pd.DataFrame(
        [
            {
                "scenario_family": "dgp1_sparse_linear_success",
                "scenario_id": "fold_B1_L1",
                "estimator_setting": "fold_B1_L1",
                "expected_role": "success",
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
                "demeaning_gap": float("nan"),
            }
        ]
    )

    summary = aggregate_summary(rows, R_requested=1)

    assert list(summary.columns) == SUMMARY_COLUMNS
    assert summary.loc[0, "scenario_family"] == "dgp1_sparse_linear_success"
    assert summary.loc[0, "R_completed"] == 1
    assert summary.loc[0, "failure_count"] == 0


def test_overlap_stress_has_lower_effective_share_than_success_tiny_run():
    _, summary, _ = run_grid(
        R=1,
        seed=20260702,
        quick=True,
        scenario_filter="dgp1_sparse_linear_success,dgp6_overlap_leverage_stress",
        quiet=True,
    )
    success_share = float(
        summary.loc[
            summary["scenario_family"] == "dgp1_sparse_linear_success",
            "mean_effective_sample_share",
        ].iloc[0]
    )
    overlap_share = float(
        summary.loc[
            summary["scenario_family"] == "dgp6_overlap_leverage_stress",
            "mean_effective_sample_share",
        ].iloc[0]
    )

    assert overlap_share < success_share


def test_formal_grid_quick_cli_writes_expected_outputs(tmp_path):
    outdir = tmp_path / "core_grid"
    script = PROJECT_ROOT / "scripts" / "run_core_dml_formal_grid.py"

    completed = subprocess.run(
        [sys.executable, str(script), "--quick", "--R", "1", "--outdir", str(outdir)],
        cwd=PROJECT_ROOT,
        text=True,
        capture_output=True,
        timeout=180,
        check=False,
    )

    assert completed.returncode == 0, completed.stdout + completed.stderr
    for name in ["replications.csv", "summary.csv", "summary.json", "run_report.md", "manifest.json"]:
        assert (outdir / name).exists()

    manifest = json.loads((outdir / "manifest.json").read_text(encoding="utf-8"))
    assert "dgp4_nickell_gmm_pending" not in manifest["pending_families"]
    assert "dgp4_nickell_dynamic_stress" in manifest["implemented_families"]
    assert REQUIRED_IMPLEMENTED_FAMILIES.issubset(set(manifest["implemented_families"]))

    report = (outdir / "run_report.md").read_text(encoding="utf-8")
    assert "## Preanalysis Design Table" in report
