# Data

This repo does not commit raw or processed datasets by default (see `.gitignore`).

## Expected locations
- `data/raw/gmd/`: Global Macro Database (GMD) panel file (`.parquet` or `.csv`).
- `data/raw/imf_shocks/`: IMF monetary policy shock file (`.xlsx` or `.csv`) containing an `mps` column.
- `data/processed/`: derived datasets created by the build scripts (e.g., merged panels).

## Empirical pipeline
Edit `configs/empirical_validation_gmd.yaml` to point to your local data files and run:

- `python scripts/run_full_empirical_validation.py --config configs/empirical_validation_gmd.yaml`

