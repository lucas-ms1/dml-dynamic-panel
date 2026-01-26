# Double Machine Learning for Dynamic Panel Data

Replication package for the working paper **“Double Machine Learning for Dynamic Panel Data: Inference in High-Dimensional Time Series.”**

## Quickstart
### Paper (PDF)
Requires a LaTeX distribution with `latexmk`.

- Build: `latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex`
- Clean: `latexmk -C`

### Python environment
Create an environment and install dependencies:

- `python -m venv .venv`
- Windows: `./.venv/Scripts/python -m pip install -U pip` and `./.venv/Scripts/pip install -r requirements.txt`
- macOS/Linux: `./.venv/bin/python -m pip install -U pip` and `./.venv/bin/pip install -r requirements.txt`

### Simulations (Monte Carlo)
Runs the main simulation study and writes paper-ready outputs to `tables/` and `figures/` (plus raw run artifacts under `outputs/`):

- Windows: `./.venv/Scripts/python scripts/run_full_simulation_study.py`
- macOS/Linux: `./.venv/bin/python scripts/run_full_simulation_study.py`

For options (grid choices, learners, checkpoints):

- `python code/simulate_dml_dynamic_panel.py --help`

### Empirical validation (GMD + IMF shocks)
This repo does not ship raw data. Place source files under:

- `data/raw/gmd/` (GMD in `.parquet` or `.csv`)
- `data/raw/imf_shocks/` (IMF shock file in `.xlsx` or `.csv` with an `mps` column)

Then run:

- `python scripts/run_full_empirical_validation.py --config configs/empirical_validation_gmd.yaml`

## Project layout
- `main.tex`: master file
- `macros.tex`: theorem environments + common macros
- `sections/`: main paper sections
- `appendix/`: appendix + proofs
- `tables/`, `figures/`: paper-ready outputs
- `code/`: simulation code
- `src/`: DML implementation + data ingestion/build utilities
- `scripts/`: “one-command” runners for simulations and empirical exercises
