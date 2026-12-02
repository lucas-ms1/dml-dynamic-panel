"""
Build manuscript-ready LaTeX tables from the final core-grid simulation outputs.

This script is intentionally read-only with respect to simulation outputs. It
only reads the two final R=500 summary files and writes additive LaTeX table
fragments under tables/.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CORE_GRID_DIR = PROJECT_ROOT / "outputs" / "simulations" / "core_grid"
NON_DGP4_DIR = CORE_GRID_DIR / "20260702_105448"
DGP4_DIR = CORE_GRID_DIR / "20260702_112925"
TABLE_DIR = PROJECT_ROOT / "tables"


def _read_summary(path: Path) -> pd.DataFrame:
    summary_path = path / "summary.csv"
    if not summary_path.exists():
        raise FileNotFoundError(f"Missing summary: {summary_path}")
    return pd.read_csv(summary_path)


def _fmt(value: object, digits: int = 3) -> str:
    if value is None:
        return ""
    try:
        val = float(value)
    except (TypeError, ValueError):
        return str(value)
    if not np.isfinite(val):
        return ""
    return f"{val:.{digits}f}"


def _tex_escape(value: object) -> str:
    text = str(value)
    return (
        text.replace("\\", r"\textbackslash{}")
        .replace("&", r"\&")
        .replace("%", r"\%")
        .replace("$", r"\$")
        .replace("#", r"\#")
        .replace("_", r"\_")
        .replace("{", r"\{")
        .replace("}", r"\}")
    )


def _tabular(columns: list[str], rows: Iterable[Iterable[object]], align: str) -> str:
    lines = [
        rf"\begin{{tabular}}{{{align}}}",
        r"\hline",
        " & ".join(_tex_escape(col) for col in columns) + r" \\",
        r"\hline",
    ]
    for row in rows:
        lines.append(" & ".join(_tex_escape(cell) for cell in row) + r" \\")
    lines.extend([r"\hline", r"\end{tabular}", ""])
    return "\n".join(lines)


def _lookup(df: pd.DataFrame, family: str, scenario_id: str) -> pd.Series:
    match = df[(df["scenario_family"] == family) & (df["scenario_id"] == scenario_id)]
    if match.empty:
        raise KeyError(f"Missing row: {family}/{scenario_id}")
    return match.iloc[0]


def _metric_row(label: str, setting: str, row: pd.Series, include_gap: bool = False) -> list[str]:
    out = [
        label,
        setting,
        _fmt(row.get("bias")),
        _fmt(row.get("coverage_95")),
        _fmt(row.get("mean_se")),
        _fmt(row.get("empirical_sd")),
        _fmt(row.get("mean_effective_sample_share")),
        _fmt(row.get("mean_max_score_weight_share")),
    ]
    if include_gap:
        out.append(_fmt(row.get("mean_demeaning_gap")))
    return out


def build_success_diagnostics(core: pd.DataFrame) -> str:
    rows: list[list[str]] = []
    rows.append(_metric_row("Oracle linear", "known nuis.", _lookup(core, "dgp1_oracle_linear_success", "oracle_known_nuisance"), True))
    rows.append(_metric_row("Sparse linear", "fold B=1, L=1", _lookup(core, "dgp1_sparse_linear_success", "fold_B1_L1"), True))
    rows.append(_metric_row("Nonlinear oracle", "true nuis.", _lookup(core, "dgp5_nonlinear_oracle_success", "oracle_true_nonlinear"), True))
    rows.append(_metric_row("Demeaning check", "fold", _lookup(core, "dgp2_demeaning_leakage", "fold_B1_L1"), True))
    rows.append(_metric_row("Demeaning check", "global", _lookup(core, "dgp2_demeaning_leakage", "global_B1_L1"), True))
    for b in (0, 1, 2, 4):
        rows.append(_metric_row("X-only serial", f"B={b}, L=1", _lookup(core, "dgp3_xonly_buffer_serial", f"fold_B{b}_L1"), True))
    return _tabular(
        [
            "Design",
            "Setting",
            "Bias",
            "Cov.",
            "Mean SE",
            "Emp. SD",
            "Eff. share",
            "Max wt.",
            "Dem. gap",
        ],
        rows,
        "llrrrrrrr",
    )


def build_failure_stress(core: pd.DataFrame) -> str:
    rows: list[list[str]] = []
    for b in (0, 1, 2, 4):
        row = _lookup(core, "dgp3_lagged_outcome_serial_stress", f"fold_B{b}_L1")
        rows.append(
            [
                "Lagged-outcome serial",
                f"B={b}, L=1",
                _fmt(row.get("bias")),
                _fmt(row.get("coverage_95")),
                _fmt(row.get("mean_se")),
                _fmt(row.get("empirical_sd")),
                _fmt(row.get("mean_abs_bias_to_se")),
                _fmt(row.get("mean_effective_sample_share")),
                _fmt(row.get("mean_max_score_weight_share")),
            ]
        )
    for label, family, scenario in [
        ("Nonlinear Lasso", "dgp5_nonlinear_lasso_failure", "fold_B1_L1"),
        ("Overlap leverage", "dgp6_overlap_leverage_stress", "weak_overlap_fold_B1_L1"),
    ]:
        row = _lookup(core, family, scenario)
        rows.append(
            [
                label,
                scenario.replace("_", " "),
                _fmt(row.get("bias")),
                _fmt(row.get("coverage_95")),
                _fmt(row.get("mean_se")),
                _fmt(row.get("empirical_sd")),
                _fmt(row.get("mean_abs_bias_to_se")),
                _fmt(row.get("mean_effective_sample_share")),
                _fmt(row.get("mean_max_score_weight_share")),
            ]
        )
    return _tabular(
        [
            "Design",
            "Setting",
            "Bias",
            "Cov.",
            "Mean SE",
            "Emp. SD",
            "|Bias|/SE",
            "Eff. share",
            "Max wt.",
        ],
        rows,
        "llrrrrrrr",
    )


def build_dgp4_dynamic(dgp4: pd.DataFrame) -> str:
    order = []
    for t in (8, 20, 40):
        for est in ("fe_ols", "within_dml", "diff_gmm"):
            order.append((t, est, f"T{t}_{est}"))
    rows: list[list[str]] = []
    labels = {"fe_ols": "FE-OLS", "within_dml": "Within-DML", "diff_gmm": "Diff-IV/GMM"}
    for t, est, scenario_id in order:
        row = _lookup(dgp4, "dgp4_nickell_dynamic_stress", scenario_id)
        rows.append(
            [
                str(t),
                labels[est],
                _fmt(row.get("bias")),
                _fmt(row.get("coverage_95")),
                _fmt(row.get("mean_se")),
                _fmt(row.get("empirical_sd")),
                _fmt(row.get("phi_bias")),
                _fmt(row.get("phi_coverage_95")),
                str(int(row.get("failure_count", 0))),
            ]
        )
    return _tabular(
        ["T", "Estimator", "theta bias", "theta cov.", "Mean SE", "Emp. SD", "phi bias", "phi cov.", "Fail"],
        rows,
        "llrrrrrrr",
    )


def build_full_summary(core: pd.DataFrame, dgp4: pd.DataFrame) -> str:
    combined = pd.concat([core, dgp4], ignore_index=True, sort=False)
    rows = []
    for _, row in combined.iterrows():
        rows.append(
            [
                row.get("scenario_family", ""),
                row.get("scenario_id", ""),
                row.get("expected_role", ""),
                _fmt(row.get("bias")),
                _fmt(row.get("coverage_95")),
                _fmt(row.get("mean_se")),
                _fmt(row.get("empirical_sd")),
                _fmt(row.get("mean_effective_sample_share")),
                _fmt(row.get("mean_max_score_weight_share")),
                str(int(row.get("failure_count", 0))),
            ]
        )
    return _tabular(
        ["Family", "Setting", "Role", "Bias", "Cov.", "Mean SE", "Emp. SD", "Eff. share", "Max wt.", "Fail"],
        rows,
        "lllrrrrrrr",
    )


def main() -> int:
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    core = _read_summary(NON_DGP4_DIR)
    dgp4 = _read_summary(DGP4_DIR)

    outputs = {
        "core_grid_success_diagnostics.tex": build_success_diagnostics(core),
        "core_grid_failure_stress.tex": build_failure_stress(core),
        "core_grid_dgp4_dynamic_stress.tex": build_dgp4_dynamic(dgp4),
        "core_grid_full_summary.tex": build_full_summary(core, dgp4),
    }
    for filename, text in outputs.items():
        path = TABLE_DIR / filename
        path.write_text(text, encoding="utf-8")
        print(f"Wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
