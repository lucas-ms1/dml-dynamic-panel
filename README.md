# When Does Dynamic Panel DML Work? Demeaning, Buffering, and Diagnostics for Dependent Panels

[November 16, 2026 working paper (PDF)](main.pdf) by Lucas Sneller. The paper studies blocked-time cross-fitting with fold-specific demeaning and lag purging. Its studentized limit requires independent units, sufficient conditional mixing, and rates for both nuisance regressions, including squared treatment-prediction error.

## Reproduce the synthetic OLS example

From the repository root with Python 3.13.2 on Windows:

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements-theory.txt
.\.venv\Scripts\python -m pytest -q tests/dml
.\.venv\Scripts\python scripts/run_theory_matched_ols.py
```

The runner writes replication-level estimates and a JSON summary to `outputs/simulations/theory_matched_ols/`. On 500 synthetic panels with 32 units, 1,024 dates, four folds, and seed 20261116, the mean estimate was 0.499953 for a true slope of 0.5. The nominal 95% unit-clustered interval covered in 465/500 replications (93.0%). The oracle interval covered in 468/500 (93.6%). These are finite-sample results for one stationary design. The December date-HAC extension is a separate research project.

Build the paper with `latexmk -pdf main.tex`. The empirical illustrations use the manuscript’s aggregate tables and figure. Re-estimation requires external data. See the [replication guide](REPLICATION.md) for the older simulation and empirical workflows.
