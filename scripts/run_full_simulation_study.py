import json
import os
import subprocess
import sys
import time
from datetime import datetime
from importlib.metadata import version, PackageNotFoundError


def _get_version(pkg_name):
    try:
        return version(pkg_name)
    except PackageNotFoundError:
        return None


def _git_commit_hash():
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


def main():
    start_time = time.perf_counter()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join("outputs", "simulations", "runs", timestamp)
    os.makedirs(run_dir, exist_ok=True)

    cmd = [
        sys.executable,
        os.path.join("code", "simulate_dml_dynamic_panel.py"),
        "--R", "200",
        "--grid", "full",
        "--learners", "lasso",
        "--n_jobs", str(max(1, (os.cpu_count() or 2) - 1)),
        "--chunk_size", "10",
        "--checkpoint_every", "10",
        "--out_dir", os.path.join("outputs", "simulations"),
    ]

    run_args = {
        "command": cmd,
        "cwd": os.getcwd(),
    }

    result = subprocess.run(cmd, check=False)
    end_time = time.perf_counter()
    total_seconds = end_time - start_time

    manifest = {
        "timestamp": timestamp,
        "git_commit": _git_commit_hash(),
        "python_version": sys.version,
        "args": cmd,
        "packages": {
            "numpy": _get_version("numpy"),
            "pandas": _get_version("pandas"),
            "scikit-learn": _get_version("scikit-learn"),
            "statsmodels": _get_version("statsmodels"),
        },
        "return_code": result.returncode,
        "wall_time_seconds": total_seconds,
    }

    manifest_path = os.path.join(run_dir, "manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    if result.returncode != 0:
        raise SystemExit(result.returncode)


if __name__ == "__main__":
    main()
