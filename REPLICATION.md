# Replication guide

## What this repo contains
- Paper source (`main.tex`, `sections/`, `appendix/`) and paper-ready outputs (`tables/`, `figures/`).
- Simulation code in `code/` (Monte Carlo experiments).
- DML implementation and utilities in `src/` (blocked-time cross-fitting, optional time buffer, clustered SEs).
- End-to-end runners in `scripts/` that produce the paper-facing artifacts.

## Setup
Create a Python environment and install dependencies:

- `python -m venv .venv`
- Windows: `./.venv/Scripts/python -m pip install -U pip` and `./.venv/Scripts/pip install -r requirements.txt`
- macOS/Linux: `./.venv/bin/python -m pip install -U pip` and `./.venv/bin/pip install -r requirements.txt`

## November synthetic results

Run `python scripts/run_theory_matched_ols.py` for the bounded OLS example. The separate formal simulation grid uses `python scripts/run_core_dml_formal_grid.py --help`; its table builder is `scripts/build_core_grid_tables.py`. The external empirical datasets are excluded.

## Earlier simulation workflows
Runs the main simulation study (can take time depending on `R`, learners, and grid size):

- `python scripts/run_full_simulation_study.py`

Raw run artifacts go to `outputs/simulations/…`. Paper-facing artifacts go to:
- `tables/`
- `figures/`

## Empirical validation (requires external data)
This repository intentionally does **not** commit raw/processed datasets.

1. Put source files under:
   - `data/raw/gmd/` (a `.parquet` or `.csv` file; the loader auto-detects the largest file)
   - `data/raw/imf_shocks/` (a `.xlsx` or `.csv` with an `mps` column; sheet auto-detection supported)
2. Configure paths/options in `configs/empirical_validation_gmd.yaml`.
3. Run:
   - `python scripts/run_full_empirical_validation.py --config configs/empirical_validation_gmd.yaml`

Outputs are written to `tables/` (and run logs/metadata under `outputs/empirical_validation/`).

## Build the PDF
Requires LaTeX + `latexmk`:

- `latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex`
