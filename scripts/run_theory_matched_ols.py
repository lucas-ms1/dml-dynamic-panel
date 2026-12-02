"""One Monte Carlo design for the bounded, stationary OLS example in Section 3."""
import argparse
from contextlib import redirect_stdout
import hashlib
import io
import json
from math import ceil, log, sqrt
from pathlib import Path
from statistics import NormalDist
import sys

import numpy as np
import pandas as pd
import scipy
import sklearn
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.dml.dml_dynamic_panel import run_dml_dynamic_panel

N, T, K = 32, 1024, 4
M = T - 1
BUFFER = ceil(log(T) ** 2)
THETA, PI, RHO = 0.5, 0.25, 0.125
LAMBDA = RHO + THETA * PI
SEED, REPLICATIONS = 20261116, 500
WALD = NormalDist().inv_cdf(0.975)
ORACLE_SE = 1 / sqrt(3 * N * M)


def stationary_states(rng):
    """Sample the stationary centered state via the uniform innovation's common interval."""
    # Given v and x in [-2,2], the continuous increment is uniform on
    # [lambda*x-1, lambda*x+1]. All these intervals contain [-1/2,1/2].
    # Half the kernel resets independently of x. Start at the latest reset.
    ages = rng.geometric(0.5, size=N) - 1
    x = THETA * rng.choice([-1, 1], size=N) + rng.uniform(-0.5, 0.5, size=N)
    for step in range(int(ages.max())):
        active = ages > step
        shift = LAMBDA * x[active]
        length_left = 0.5 - shift
        u = rng.random(active.sum())
        residual_draw = np.where(u < length_left, shift - 1 + u, 0.5 + u - length_left)
        x[active] = THETA * rng.choice([-1, 1], size=active.sum()) + residual_draw
    return x


def draw_panel(rng):
    alpha, d = rng.uniform(-0.5, 0.5, size=(2, N))
    level = (alpha + THETA * d) / (1 - LAMBDA)
    y_previous = level + stationary_states(rng)
    v = rng.choice([-1, 1], size=(N, M))
    epsilon = rng.uniform(-1, 1, size=(N, M))
    lag, treatment, outcome = (np.empty((N, M)) for _ in range(3))
    for t in range(M):
        lag[:, t] = y_previous
        treatment[:, t] = d + PI * y_previous + v[:, t]
        outcome[:, t] = alpha + RHO * y_previous + THETA * treatment[:, t] + epsilon[:, t]
        y_previous = outcome[:, t]

    frame = pd.DataFrame({
        "unit": np.repeat(np.arange(N), M),
        "date": np.tile(pd.date_range("2000-01-02", periods=M), N),
        "y": outcome.ravel(), "d": treatment.ravel(), "lag": lag.ravel(),
    })
    # Here Q=1 and the oracle observation score is v*epsilon.
    return frame, float(np.mean(v * epsilon))


def one_replication(rep):
    rng = np.random.default_rng(np.random.SeedSequence([SEED, rep]))
    panel, oracle_error = draw_panel(rng)
    with redirect_stdout(io.StringIO()):
        fit = run_dml_dynamic_panel(
            df=panel, unit_col="unit", time_col="date", y_col="y", d_col="d",
            w_cols=["lag"], k_folds=K, buffer_periods=BUFFER, lag_purge_periods=1,
            learner="ols", demeaning="fold", standardize=False, impute=False,
            trim_resid_treatment=False, trim_cap=False, suggest_buffer=False, resume=False,
        )
    folds = fit["fold_diagnostics"]
    if (fit["n_obs"] != N * M or fit["n_units"] != N or len(folds) != K
            or sum(f["test_size"] for f in folds) != N * M
            or any(f["train_size"] <= 0 or f["effective_buffer"] != BUFFER + 1 for f in folds)):
        raise RuntimeError(f"Unexpected folds or scored records in replication {rep}")
    estimate, se = fit["theta_hat"], fit["se"]
    if not np.isfinite(estimate) or not np.isfinite(se) or se <= 0:
        raise RuntimeError(f"Invalid estimate or standard error in replication {rep}")
    error = estimate - THETA
    pivot = error / se
    return {
        "replication": rep, "estimate": estimate, "cluster_se": se, "pivot": pivot,
        "covered": int(abs(pivot) <= WALD), "oracle_linear_error": oracle_error,
        "linearization_gap_in_oracle_se": (error - oracle_error) / ORACLE_SE,
    }


def summarize(rows):
    r = len(rows)
    coverage = float(rows.covered.mean())
    estimate = float(rows.estimate.mean())
    sd = float(rows.estimate.std(ddof=1))
    mean_se = float(rows.cluster_se.mean())
    # Wilson interval for the Monte Carlo coverage probability.
    den = 1 + WALD**2 / r
    mid = (coverage + WALD**2 / (2 * r)) / den
    radius = WALD * sqrt(coverage * (1 - coverage) / r + WALD**2 / (4 * r**2)) / den
    return {
        "design": {"units": N, "total_dates": T, "scored_dates": M, "scored_rows": N*M,
                   "folds": K, "buffer": BUFFER, "lag_purge": 1, "replications": r,
                   "seed": SEED, "theta": THETA, "rho": RHO, "pi": PI, "lambda": LAMBDA,
                   "initialization": "exact stationary regeneration"},
        "versions": {"python": sys.version.split()[0], "numpy": np.__version__,
                     "pandas": pd.__version__, "scikit_learn": sklearn.__version__, "scipy": scipy.__version__},
        "core_sha256": hashlib.sha256((ROOT / "src/dml/dml_dynamic_panel.py").read_bytes()).hexdigest(),
        "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "mean_estimate": estimate, "bias": estimate - THETA, "bias_mcse": sd / sqrt(r),
        "empirical_sd": sd, "mean_se": mean_se, "oracle_se": ORACLE_SE,
        "mean_se_over_empirical_sd": mean_se / sd,
        "mean_variance_over_oracle_variance": float(np.mean((rows.cluster_se / ORACLE_SE)**2)),
        "covered": int(rows.covered.sum()), "coverage": coverage,
        "coverage_mcse": sqrt(coverage * (1 - coverage) / r), "coverage_wilson_95": [mid-radius, mid+radius],
        "mean_pivot": float(rows["pivot"].mean()), "sd_pivot": float(rows["pivot"].std(ddof=1)),
        "oracle_linear_coverage": float(np.mean(np.abs(rows.oracle_linear_error / ORACLE_SE) <= WALD)),
        "rms_linearization_gap_in_oracle_se": float(np.sqrt(np.mean(rows.linearization_gap_in_oracle_se**2))),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/simulations/theory_matched_ols")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    rows = []
    with threadpool_limits(limits=1):
        for rep in range(1, REPLICATIONS + 1):
            rows.append(one_replication(rep))
            if rep == 1 or rep % 50 == 0:
                print(f"{rep}/{REPLICATIONS} completed", flush=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(args.output / "replications.csv", index=False)
    result = json.dumps(summarize(frame), indent=2, allow_nan=False)
    (args.output / "summary.json").write_text(result + "\n", encoding="utf-8")
    print(result)


if __name__ == "__main__":
    main()

