import json
import os
import subprocess
import sys
import time
from datetime import datetime
from importlib.metadata import version, PackageNotFoundError

os.environ.setdefault("MPLBACKEND", "Agg")
import matplotlib

matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath("code"))
import simulate_dml_dynamic_panel as sim


def _ladder_slice(df, *, T=40, rule="B0"):
    subset = df[(df["T"] == T) & (df["rule"] == rule)]
    return subset[["rho", "confound_strength", "coverage", "bias", "se_ratio"]].copy()


def _plot_ladder_panel(ax, data, value_col, title):
    piv = data.pivot(index="confound_strength", columns="rho", values=value_col)
    vals = piv.to_numpy()
    im = ax.imshow(vals, origin="lower", aspect="auto")
    ax.set_title(title)
    ax.set_xticks(range(len(piv.columns)))
    ax.set_yticks(range(len(piv.index)))
    ax.set_xticklabels([f"{v:.1f}" for v in piv.columns])
    ax.set_yticklabels([f"{v:.1f}" for v in piv.index])
    ax.set_xlabel("rho")
    ax.set_ylabel("gamma")
    for i in range(vals.shape[0]):
        for j in range(vals.shape[1]):
            val = vals[i, j]
            label = "--" if np.isnan(val) else f"{val:.2f}"
            ax.text(j, i, label, ha="center", va="center", fontsize=8, color="white" if val > np.nanmean(vals) else "black")
    return im


def _save_ladder_figure(lasso_df, gbm_df, ols_df, output_path):
    ladder = {
        "lasso": _ladder_slice(lasso_df),
        "gbm": _ladder_slice(gbm_df),
        "ols": _ladder_slice(ols_df),
    }

    fig, axes = plt.subplots(3, 3, figsize=(10, 9))
    titles = ["Coverage", "Bias", "SE/SD"]
    learners = ["ols", "lasso", "gbm"]

    for i, learner in enumerate(learners):
        data = ladder[learner]
        _plot_ladder_panel(axes[i, 0], data, "coverage", f"{learner}: coverage")
        _plot_ladder_panel(axes[i, 1], data, "bias", f"{learner}: bias")
        _plot_ladder_panel(axes[i, 2], data, "se_ratio", f"{learner}: SE/SD")

    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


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
    run_dir = os.path.join("outputs", "simulations", "runs", f"t_buffer_{timestamp}")
    os.makedirs(run_dir, exist_ok=True)

    n_jobs = max(1, (os.cpu_count() or 2) - 1)
    debug_path = os.path.join("outputs", "simulations", "sim_t_buffer_debug_T20_ruleB0.npz")
    os.makedirs(os.path.dirname(debug_path), exist_ok=True)

    # Main (nonlinear + Lasso)
    main_df = sim.run_t_buffer_scaling_experiment(
        R=200,
        N=200,
        T_values=(8, 12, 20, 40, 80),
        p=50,
        theta=1.0,
        rho=0.8,
        seed=123,
        learner="lasso",
        confound_strength=2.0,
        nonlinear=True,
        K=4,
        buffer_rules=("B0", "Blog", "Bsqrt"),
        n_jobs=n_jobs,
        dgp_type="nonlinear",
        learner_mode="ml",
        debug_config={"T": 20, "rule": "B0", "N": 200, "rho": 0.8, "confound_strength": 2.0},
        debug_path=debug_path,
    )
    sim.create_t_buffer_scaling_outputs(main_df, basename="sim_t_buffer_scaling", make_figure=True)

    # Burn-in check (nonlinear + Lasso, stabilized feedback)
    burnin_df = sim.run_t_buffer_scaling_experiment(
        R=100,
        N=200,
        T_values=(20, 40, 80),
        p=50,
        theta=1.0,
        rho=0.8,
        seed=124,
        learner="lasso",
        confound_strength=2.0,
        nonlinear=True,
        K=4,
        buffer_rules=("B0", "Blog", "Bsqrt"),
        n_jobs=n_jobs,
        dgp_type="nonlinear",
        learner_mode="ml",
        burn_in=200,
        d_ylag_coef=0.1,
    )
    sim.create_t_buffer_scaling_outputs(
        burnin_df,
        basename="sim_t_buffer_scaling_nonlinear_burnin",
        make_figure=True,
    )

    # Burn-in stress test (nonlinear + Lasso, original feedback)
    burnin_stress_df = sim.run_t_buffer_scaling_experiment(
        R=100,
        N=200,
        T_values=(20, 40, 80),
        p=50,
        theta=1.0,
        rho=0.8,
        seed=125,
        learner="lasso",
        confound_strength=2.0,
        nonlinear=True,
        K=4,
        buffer_rules=("B0", "Blog", "Bsqrt"),
        n_jobs=n_jobs,
        dgp_type="nonlinear",
        learner_mode="ml",
        burn_in=200,
        d_ylag_coef=0.3,
    )
    sim.create_t_buffer_scaling_outputs(
        burnin_stress_df,
        basename="sim_t_buffer_scaling_nonlinear_burnin_stress",
        make_figure=True,
    )

    # Oracle baseline (linear DGP)
    oracle_df = sim.run_t_buffer_scaling_experiment(
        R=200,
        N=200,
        T_values=(8, 12, 20, 40, 80),
        p=10,
        theta=1.0,
        rho=0.8,
        seed=321,
        confound_strength=2.0,
        nonlinear=False,
        K=4,
        buffer_rules=("B0", "Blog", "Bsqrt"),
        n_jobs=n_jobs,
        dgp_type="linear",
        learner_mode="oracle",
    )
    sim.create_t_buffer_scaling_outputs(oracle_df, basename="sim_t_buffer_scaling_oracle", make_figure=False)

    # OLS baseline (linear DGP, small p)
    ols_df = sim.run_t_buffer_scaling_experiment(
        R=200,
        N=200,
        T_values=(8, 12, 20, 40, 80),
        p=10,
        theta=1.0,
        rho=0.8,
        seed=456,
        learner="ols",
        confound_strength=2.0,
        nonlinear=False,
        K=4,
        buffer_rules=("B0", "Blog", "Bsqrt"),
        n_jobs=n_jobs,
        dgp_type="linear",
        learner_mode="ml",
    )
    sim.create_t_buffer_scaling_outputs(ols_df, basename="sim_t_buffer_scaling_ols", make_figure=False)

    # Difficulty ladder (T=40, B0): Lasso and GBM on nonlinear DGP, OLS on linear DGP
    ladder_df = sim.run_t_buffer_scaling_experiment(
        R=100,
        N=200,
        T_values=(40,),
        p=50,
        theta=1.0,
        rho_values=(0.2, 0.5, 0.8),
        seed=789,
        learner="lasso",
        confound_strength_values=(1.0, 2.0),
        nonlinear=True,
        K=4,
        buffer_rules=("B0",),
        n_jobs=n_jobs,
        dgp_type="nonlinear",
        learner_mode="ml",
    )
    sim.create_t_buffer_scaling_outputs(ladder_df, basename="sim_t_buffer_scaling_ladder", make_figure=False)

    ladder_gbm_df = sim.run_t_buffer_scaling_experiment(
        R=100,
        N=200,
        T_values=(40,),
        p=50,
        theta=1.0,
        rho_values=(0.2, 0.5, 0.8),
        seed=790,
        learner="gbm",
        confound_strength_values=(1.0, 2.0),
        nonlinear=True,
        K=4,
        buffer_rules=("B0",),
        n_jobs=n_jobs,
        dgp_type="nonlinear",
        learner_mode="ml",
    )

    ladder_ols_df = sim.run_t_buffer_scaling_experiment(
        R=100,
        N=200,
        T_values=(40,),
        p=10,
        theta=1.0,
        rho_values=(0.2, 0.5, 0.8),
        seed=791,
        learner="ols",
        confound_strength_values=(1.0, 2.0),
        nonlinear=False,
        K=4,
        buffer_rules=("B0",),
        n_jobs=n_jobs,
        dgp_type="linear",
        learner_mode="ml",
    )

    ladder_fig = os.path.join("figures", "sim_ladder_bias_coverage.pdf")
    os.makedirs("figures", exist_ok=True)
    _save_ladder_figure(ladder_df, ladder_gbm_df, ladder_ols_df, ladder_fig)

    # N-scaling panel (linear + OLS)
    nscale_df = sim.run_t_buffer_scaling_experiment(
        R=100,
        N_values=(200, 500, 1000),
        T_values=(20, 40, 80),
        p=10,
        theta=1.0,
        rho=0.5,
        seed=901,
        learner="ols",
        confound_strength=1.0,
        nonlinear=False,
        K=4,
        buffer_rules=("B0", "Blog", "Bsqrt"),
        n_jobs=n_jobs,
        dgp_type="linear",
        learner_mode="ml",
    )
    sim.create_t_buffer_scaling_outputs(nscale_df, basename="sim_t_buffer_scaling_nscale", make_figure=False)

    # N-scaling check (nonlinear + Lasso/GBM)
    nscale_nl_lasso = sim.run_t_buffer_scaling_experiment(
        R=100,
        N_values=(200, 500, 1000),
        T_values=(40,),
        p=50,
        theta=1.0,
        rho=0.8,
        seed=910,
        learner="lasso",
        confound_strength=2.0,
        nonlinear=True,
        K=4,
        buffer_rules=("B0",),
        n_jobs=n_jobs,
        dgp_type="nonlinear",
        learner_mode="ml",
    )
    nscale_nl_gbm = sim.run_t_buffer_scaling_experiment(
        R=100,
        N_values=(200, 500, 1000),
        T_values=(40,),
        p=50,
        theta=1.0,
        rho=0.8,
        seed=911,
        learner="gbm",
        confound_strength=2.0,
        nonlinear=True,
        K=4,
        buffer_rules=("B0",),
        n_jobs=n_jobs,
        dgp_type="nonlinear",
        learner_mode="ml",
    )
    nscale_nl_lasso = nscale_nl_lasso.assign(learner="lasso")
    nscale_nl_gbm = nscale_nl_gbm.assign(learner="gbm")
    nscale_nl = pd.concat([nscale_nl_lasso, nscale_nl_gbm], ignore_index=True)
    nscale_nl = nscale_nl[(nscale_nl["T"] == 40) & (nscale_nl["rule"] == "B0")].copy()
    sim.create_n_scaling_outputs(nscale_nl, basename="sim_n_scaling_nonlinear")

    # ElasticNet baseline (nonlinear + ElasticNetCV)
    enet_df = sim.run_t_buffer_scaling_experiment(
        R=100,
        N=200,
        T_values=(8, 12, 20, 40, 80),
        p=50,
        theta=1.0,
        rho=0.8,
        seed=654,
        learner="elasticnet",
        confound_strength=2.0,
        nonlinear=True,
        K=4,
        buffer_rules=("B0", "Blog", "Bsqrt"),
        n_jobs=n_jobs,
        dgp_type="nonlinear",
        learner_mode="ml",
    )
    sim.create_t_buffer_scaling_outputs(enet_df, basename="sim_t_buffer_scaling_elasticnet", make_figure=False)

    # GBM baseline (nonlinear + HistGradientBoosting)
    gbm_df = sim.run_t_buffer_scaling_experiment(
        R=100,
        N=200,
        T_values=(8, 12, 20, 40, 80),
        p=50,
        theta=1.0,
        rho=0.8,
        seed=654,
        learner="gbm",
        confound_strength=2.0,
        nonlinear=True,
        K=4,
        buffer_rules=("B0", "Blog", "Bsqrt"),
        n_jobs=n_jobs,
        dgp_type="nonlinear",
        learner_mode="ml",
    )
    sim.create_t_buffer_scaling_outputs(gbm_df, basename="sim_t_buffer_scaling_gbm", make_figure=True)
    end_time = time.perf_counter()
    total_seconds = end_time - start_time

    manifest = {
        "timestamp": timestamp,
        "git_commit": _git_commit_hash(),
        "python_version": sys.version,
        "args": {
            "main": {"R": 200, "T_values": [8, 12, 20, 40, 80], "rho": 0.8, "gamma": 2.0},
            "burnin": {
                "R": 100,
                "T_values": [20, 40, 80],
                "rho": 0.8,
                "gamma": 2.0,
                "burn_in": 200,
                "d_ylag_coef": 0.1,
            },
            "burnin_stress": {
                "R": 100,
                "T_values": [20, 40, 80],
                "rho": 0.8,
                "gamma": 2.0,
                "burn_in": 200,
                "d_ylag_coef": 0.3,
            },
            "oracle": {"R": 200, "T_values": [8, 12, 20, 40, 80], "rho": 0.8, "gamma": 2.0},
            "ols": {"R": 200, "T_values": [8, 12, 20, 40, 80], "rho": 0.8, "gamma": 2.0},
            "nscale": {"R": 100, "N_values": [200, 500, 1000], "T_values": [20, 40, 80], "rho": 0.5, "gamma": 1.0},
            "nscale_nonlinear": {"R": 100, "N_values": [200, 500, 1000], "T_values": [40], "rho": 0.8, "gamma": 2.0},
            "elasticnet": {"R": 100, "T_values": [8, 12, 20, 40, 80], "rho": 0.8, "gamma": 2.0},
            "gbm": {"R": 100, "T_values": [8, 12, 20, 40, 80], "rho": 0.8, "gamma": 2.0},
            "ladder": {"R": 100, "T_values": [40], "rho": [0.2, 0.5, 0.8], "gamma": [1.0, 2.0]},
        },
        "packages": {
            "numpy": _get_version("numpy"),
            "pandas": _get_version("pandas"),
            "scikit-learn": _get_version("scikit-learn"),
            "statsmodels": _get_version("statsmodels"),
        },
        "return_code": 0,
        "wall_time_seconds": total_seconds,
    }

    manifest_path = os.path.join(run_dir, "manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    # No subprocess return code to propagate; any exceptions above will raise.


if __name__ == "__main__":
    main()
