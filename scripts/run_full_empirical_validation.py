import argparse
import json
import math
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
from importlib.metadata import PackageNotFoundError, version

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.build_panel_gmd_imf import build_panel, _collect_file_stats
from src.run_empirical_validation_gmd_imf import (
    load_config,
    _load_panel_metadata,
    run_spec,
    write_empirical_tables,
)


def _get_version(pkg_name: str) -> str | None:
    try:
        return version(pkg_name)
    except PackageNotFoundError:
        return None


def _git_commit_hash() -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
        return result.stdout.strip()
    except Exception:
        return None


def _select_alt_outcome(base: str, candidates: list[str]) -> str:
    for cand in candidates:
        if cand != base:
            return cand
    raise ValueError("No alternative outcome available for robustness grid.")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/empirical_validation_gmd.yaml"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/empirical_validation"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    start_time = time.perf_counter()
    config = load_config(args.config)

    build_panel(str(args.config), force=args.force)

    processed_dir = Path(config["data_paths"]["processed_dir"])
    panel_path = processed_dir / "panel_gmd_imf.parquet"
    df = pd.read_parquet(panel_path)
    panel_meta = _load_panel_metadata(processed_dir)

    outcome_transform = config["variables"]["outcome_transform"]
    base_outcome = panel_meta.get("outcome_col", config["variables"]["outcome_candidates"][0])
    candidates = panel_meta.get("matched_outcome_candidates", config["variables"]["outcome_candidates"])
    alt_outcome = _select_alt_outcome(base_outcome, candidates)

    time_col = config["panel"].get("time_col", "date")
    t_periods = int(df[time_col].nunique())
    default_buffer = int(math.ceil(math.log(max(t_periods, 2))))

    k_folds = 4
    specs = [
        {
            "spec_id": "S0_base",
            "outcome_name": base_outcome,
            "outcome_transform": outcome_transform,
            "y_lags": 1,
            "x_lags": 1,
            "buffer_periods": default_buffer,
            "k_folds": k_folds,
            "learner": "lasso",
        },
        {
            "spec_id": "S1_alt_outcome",
            "outcome_name": alt_outcome,
            "outcome_transform": outcome_transform,
            "y_lags": 1,
            "x_lags": 1,
            "buffer_periods": default_buffer,
            "k_folds": k_folds,
            "learner": "lasso",
        },
        {
            "spec_id": "S2_lags_2",
            "outcome_name": base_outcome,
            "outcome_transform": outcome_transform,
            "y_lags": 2,
            "x_lags": 2,
            "buffer_periods": default_buffer,
            "k_folds": k_folds,
            "learner": "lasso",
        },
        {
            "spec_id": "S3_buffer_0",
            "outcome_name": base_outcome,
            "outcome_transform": outcome_transform,
            "y_lags": 1,
            "x_lags": 1,
            "buffer_periods": 0,
            "k_folds": k_folds,
            "learner": "lasso",
        },
        {
            "spec_id": "S4_learner_ridge",
            "outcome_name": base_outcome,
            "outcome_transform": outcome_transform,
            "y_lags": 1,
            "x_lags": 1,
            "buffer_periods": default_buffer,
            "k_folds": k_folds,
            "learner": "ridge",
        },
        {
            "spec_id": "S5_alt_outcome_ridge",
            "outcome_name": alt_outcome,
            "outcome_transform": outcome_transform,
            "y_lags": 1,
            "x_lags": 1,
            "buffer_periods": default_buffer,
            "k_folds": k_folds,
            "learner": "ridge",
        },
        {
            "spec_id": "S6_std_mps_base",
            "outcome_name": base_outcome,
            "outcome_transform": outcome_transform,
            "y_lags": 1,
            "x_lags": 1,
            "buffer_periods": default_buffer,
            "k_folds": k_folds,
            "learner": "lasso",
            "treatment_standardize": True,
        },
        {
            "spec_id": "S7_std_mps_ridge",
            "outcome_name": base_outcome,
            "outcome_transform": outcome_transform,
            "y_lags": 1,
            "x_lags": 1,
            "buffer_periods": default_buffer,
            "k_folds": k_folds,
            "learner": "ridge",
            "treatment_standardize": True,
        },
        {
            "spec_id": "S8_winsor_1pct_base",
            "outcome_name": base_outcome,
            "outcome_transform": outcome_transform,
            "y_lags": 1,
            "x_lags": 1,
            "buffer_periods": default_buffer,
            "k_folds": k_folds,
            "learner": "lasso",
            "treatment_winsor_pct": 0.01,
        },
        {
            "spec_id": "S9_winsor_1pct_std_base",
            "outcome_name": base_outcome,
            "outcome_transform": outcome_transform,
            "y_lags": 1,
            "x_lags": 1,
            "buffer_periods": default_buffer,
            "k_folds": k_folds,
            "learner": "lasso",
            "treatment_winsor_pct": 0.01,
            "treatment_standardize": True,
        },
    ]

    run_stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = args.output_dir / "runs" / run_stamp
    results = []
    for spec in specs:
        results.append(run_spec(config, df, panel_meta, spec, run_dir, args.seed, force=args.force))

    write_empirical_tables(results, run_dir)

    tables_dir = Path("tables")
    tables_dir.mkdir(parents=True, exist_ok=True)
    (tables_dir / "empirical_main_table.tex").write_text(
        (run_dir / "empirical_main_table.tex").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    (tables_dir / "empirical_robustness_table.tex").write_text(
        (run_dir / "empirical_robustness_table.tex").read_text(encoding="utf-8"),
        encoding="utf-8",
    )

    raw_files = (
        _collect_file_stats(config["data_paths"]["imf_shocks_dir"])
        + _collect_file_stats(config["data_paths"]["gmd_dir"])
    )
    manifest = {
        "timestamp": run_stamp,
        "git_commit": _git_commit_hash(),
        "python_version": sys.version,
        "packages": {
            "numpy": _get_version("numpy"),
            "pandas": _get_version("pandas"),
            "scikit-learn": _get_version("scikit-learn"),
        },
        "raw_data_files": raw_files,
        "yaml": config,
        "wall_time_seconds": time.perf_counter() - start_time,
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (run_dir / "specs.json").write_text(json.dumps(specs, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
