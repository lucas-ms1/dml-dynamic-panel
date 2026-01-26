"""
Build merged panel from GMD and IMF shocks data.

This script loads, processes, and merges GMD panel data with IMF monetary
policy shocks, applies transformations, creates lagged variables, and
constructs control features.
"""

import json
import os
import hashlib
import pandas as pd
import numpy as np
import yaml
from pathlib import Path
from typing import List, Optional, Dict, Any
import sys

# Add project root to path for imports
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

# Import data loading functions
from src.data.ingest_imf_shocks import load_imf_shocks
from src.data.ingest_gmd import load_gmd_panel, describe_gmd


def load_config(config_path: str) -> dict:
    """Load YAML configuration file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def resample_to_freq(df: pd.DataFrame, freq: str) -> pd.DataFrame:
    """
    Resample panel data to specified frequency using period end dates.
    
    Parameters
    ----------
    df : pd.DataFrame
        Panel data with iso3 and date columns
    freq : str
        Frequency: "M" (monthly) or "Q" (quarterly)
    
    Returns
    -------
    pd.DataFrame
        Resampled data with period end dates
    """
    df = df.set_index('date')
    freq_map = {"Q": "QE", "M": "ME"}  # Use end-of-period frequency codes
    
    # Store iso3 separately and drop from columns to avoid conflict
    iso3_col = df['iso3'].copy()
    df_no_iso3 = df.drop(columns=['iso3'])
    
    # Resample by iso3, taking last value in each period
    df_resampled = df_no_iso3.groupby(iso3_col).resample(freq_map[freq]).last()
    # Forward fill within each iso3 to handle lower-frequency data (e.g., annual to quarterly)
    df_resampled = df_resampled.groupby(level=0).ffill()
    
    # Reset index - iso3 is in level 0, date is in level 1
    df_resampled = df_resampled.reset_index()
    
    return df_resampled


def choose_outcome_column(outcome_candidates: List[str], df: pd.DataFrame, numeric_cols: List[str]) -> str:
    """
    Choose outcome column from candidates using substring matching.
    
    Parameters
    ----------
    outcome_candidates : List[str]
        List of candidate outcome column names
    df : pd.DataFrame
        Panel data for assessing missingness
    numeric_cols : List[str]
        List of available numeric column names
    
    Returns
    -------
    str
        Chosen outcome column name
    
    Raises
    ------
    ValueError
        If no match is found
    """
    numeric_cols_lower = [col.lower() for col in numeric_cols]
    matched_cols = []
    seen = set()
    
    for candidate in outcome_candidates:
        candidate_lower = candidate.lower()
        # Try exact match first
        if candidate_lower in numeric_cols_lower:
            idx = numeric_cols_lower.index(candidate_lower)
            col = numeric_cols[idx]
            if col not in seen:
                matched_cols.append(col)
                seen.add(col)
            continue
        
        # Try substring match
        for col in numeric_cols:
            if candidate_lower in col.lower() or col.lower() in candidate_lower:
                if col not in seen:
                    matched_cols.append(col)
                    seen.add(col)
    
    # No match found
    if not matched_cols:
        available_cols_str = ", ".join(numeric_cols[:50])  # Show first 50
        if len(numeric_cols) > 50:
            available_cols_str += f", ... (and {len(numeric_cols) - 50} more)"
        raise ValueError(
            f"No outcome column match found. Candidates: {outcome_candidates}\n"
            f"Available numeric columns: {available_cols_str}"
        )
    
    # Prefer the matched column with the most non-missing values
    non_missing_counts = {col: int(df[col].notna().sum()) for col in matched_cols}
    best_col = max(non_missing_counts, key=non_missing_counts.get)
    return best_col


def transform_outcome(df: pd.DataFrame, outcome_col: str, transform: str, iso3_col: str = 'iso3') -> pd.Series:
    """
    Apply transformation to outcome variable by iso3.
    
    Parameters
    ----------
    df : pd.DataFrame
        Panel data
    outcome_col : str
        Name of outcome column
    transform : str
        Transformation type: "level", "log", "diff", "diff_log"
    iso3_col : str
        Name of unit column
    
    Returns
    -------
    pd.Series
        Transformed outcome series
    """
    y = df[outcome_col].copy()
    
    if transform == "level":
        return y
    elif transform == "log":
        return np.log(y + 1e-10)  # Add small constant to avoid log(0)
    elif transform == "diff":
        return df.groupby(iso3_col)[outcome_col].diff()
    elif transform == "diff_log":
        # First take log, then difference by iso3
        df_temp = df.copy()
        df_temp['_log_temp'] = np.log(df_temp[outcome_col] + 1e-10)
        return df_temp.groupby(iso3_col)['_log_temp'].diff()
    else:
        raise ValueError(f"Unknown transformation: {transform}")


def create_lags(df: pd.DataFrame, col: str, n_lags: int, iso3_col: str = 'iso3', date_col: str = 'date') -> pd.DataFrame:
    """
    Create lagged versions of a column by iso3.
    
    Parameters
    ----------
    df : pd.DataFrame
        Panel data sorted by iso3 and date
    col : str
        Column name to lag
    n_lags : int
        Number of lags to create
    iso3_col : str
        Name of unit column
    date_col : str
        Name of date column
    
    Returns
    -------
    pd.DataFrame
        DataFrame with lag columns added (col_lag1, col_lag2, ...)
    """
    df = df.sort_values([iso3_col, date_col]).copy()
    
    for lag in range(1, n_lags + 1):
        lag_col = f"{col}_lag{lag}"
        df[lag_col] = df.groupby(iso3_col)[col].shift(lag)
    
    return df


def _collect_file_stats(root: str) -> List[Dict[str, Any]]:
    root_path = Path(root)
    stats: List[Dict[str, Any]] = []
    if root_path.is_file():
        info = root_path.stat()
        stats.append(
            {
                "path": str(root_path.as_posix()),
                "size": int(info.st_size),
                "mtime": float(info.st_mtime),
            }
        )
        return stats
    for dirpath, _, filenames in os.walk(root):
        for name in sorted(filenames):
            path = Path(dirpath) / name
            info = path.stat()
            stats.append(
                {
                    "path": str(path.as_posix()),
                    "size": int(info.st_size),
                    "mtime": float(info.st_mtime),
                }
            )
    return stats


def _panel_cache_key(config: Dict[str, Any], raw_file_stats: List[Dict[str, Any]]) -> str:
    payload = {
        "panel": config.get("panel", {}),
        "variables": config.get("variables", {}),
        "dynamics": config.get("dynamics", {}),
        "raw_files": raw_file_stats,
    }
    encoded = json.dumps(payload, sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:12]


def build_panel(
    config_path: str = "configs/empirical_validation_gmd.yaml",
    force: bool = False,
    max_y_lags: Optional[int] = None,
    max_x_lags: Optional[int] = None,
):
    """
    Build merged panel from GMD and IMF shocks data.
    
    Parameters
    ----------
    config_path : str
        Path to YAML configuration file
    """
    # Load configuration
    config = load_config(config_path)
    
    data_paths = config['data_paths']
    panel_config = config['panel']
    variables = config['variables']
    dynamics = config['dynamics']
    
    freq = panel_config['freq']
    start_date = pd.to_datetime(panel_config['start'])
    end_date = pd.to_datetime(panel_config['end'])
    treatment_col = variables['treatment_col']
    outcome_candidates = variables['outcome_candidates']
    outcome_transform = variables['outcome_transform']
    controls_max_features = variables['controls_max_features']
    y_lags = dynamics['y_lags']
    x_lags = dynamics['x_lags']
    effective_y_lags = max(y_lags, max_y_lags or y_lags)
    effective_x_lags = max(x_lags, max_x_lags or x_lags)

    raw_file_stats = (
        _collect_file_stats(data_paths['imf_shocks_dir'])
        + _collect_file_stats(data_paths['gmd_dir'])
    )
    cache_key = _panel_cache_key(config, raw_file_stats)
    panels_dir = Path("outputs/empirical_validation/panels") / cache_key
    panels_dir.mkdir(parents=True, exist_ok=True)
    cached_panel_path = panels_dir / "panel_gmd_imf.parquet"
    cached_meta_path = panels_dir / "panel_metadata.json"
    cached_diag_path = panels_dir / "diagnostics_data.md"
    processed_panel_path = Path(data_paths['processed_dir']) / "panel_gmd_imf.parquet"
    processed_meta_path = Path(data_paths['processed_dir']) / "panel_gmd_imf_metadata.json"

    if cached_panel_path.exists() and not force:
        df_panel = pd.read_parquet(cached_panel_path)
        processed_panel_path.parent.mkdir(parents=True, exist_ok=True)
        df_panel.to_parquet(processed_panel_path, index=False)
        if cached_meta_path.exists():
            processed_meta_path.write_text(cached_meta_path.read_text(encoding="utf-8"), encoding="utf-8")
        if cached_diag_path.exists():
            diag_path = Path("outputs/empirical_validation/diagnostics_data.md")
            diag_path.parent.mkdir(parents=True, exist_ok=True)
            diag_path.write_text(cached_diag_path.read_text(encoding="utf-8"), encoding="utf-8")
        print(f"Using cached panel: {cached_panel_path}")
        return df_panel
    
    print("=" * 60)
    print("Building GMD-IMF Panel")
    print("=" * 60)
    
    # Load data
    print("\n1. Loading IMF shocks data...")
    df_shocks = load_imf_shocks(
        data_paths['imf_shocks_dir'],
        country_map_path=None,  # Can be added to config if needed
        freq=freq
    )
    print(f"   Loaded {len(df_shocks):,} shock observations")
    print(f"   Countries: {df_shocks['iso3'].nunique()}")
    print(f"   Date range: {df_shocks['date'].min()} to {df_shocks['date'].max()}")
    
    print("\n2. Loading GMD panel data...")
    df_gmd = load_gmd_panel(data_paths['gmd_dir'])
    print(f"   Loaded {len(df_gmd):,} GMD observations")
    print(f"   Countries: {df_gmd['iso3'].nunique()}")
    print(f"   Date range: {df_gmd['date'].min()} to {df_gmd['date'].max()}")
    print(f"   Numeric columns: {len(df_gmd.columns) - 2}")  # Exclude iso3 and date
    
    # Resample/align both to requested frequency
    print(f"\n3. Resampling to {freq} frequency...")
    df_shocks_resampled = resample_to_freq(df_shocks, freq)
    df_gmd_resampled = resample_to_freq(df_gmd, freq)
    
    # Filter by date range
    df_shocks_resampled = df_shocks_resampled[
        (df_shocks_resampled['date'] >= start_date) &
        (df_shocks_resampled['date'] <= end_date)
    ].copy()
    
    df_gmd_resampled = df_gmd_resampled[
        (df_gmd_resampled['date'] >= start_date) &
        (df_gmd_resampled['date'] <= end_date)
    ].copy()
    
    # Merge on (iso3, date)
    print("\n4. Merging datasets...")
    df_merged = df_gmd_resampled.merge(
        df_shocks_resampled[['iso3', 'date', treatment_col]],
        on=['iso3', 'date'],
        how='inner'
    )
    print(f"   Merged panel: {len(df_merged):,} observations")
    print(f"   Countries: {df_merged['iso3'].nunique()}")
    
    # Choose outcome column
    print("\n5. Choosing outcome column...")
    numeric_cols = [col for col in df_merged.columns 
                   if col not in ['iso3', 'date', treatment_col] 
                   and pd.api.types.is_numeric_dtype(df_merged[col])]
    
    outcome_col = choose_outcome_column(outcome_candidates, df_merged, numeric_cols)
    print(f"   Selected outcome: {outcome_col}")
    
    # Construct Y with transformation
    print(f"\n6. Constructing outcome variable (transform: {outcome_transform})...")
    df_merged['Y'] = transform_outcome(df_merged, outcome_col, outcome_transform)
    
    # Create lagged outcome columns
    print(f"\n7. Creating {effective_y_lags} lagged outcome variable(s)...")
    df_merged = create_lags(df_merged, 'Y', effective_y_lags)
    
    # Construct controls X
    print(f"\n8. Constructing controls...")
    # Start with all numeric columns except outcome and treatment
    control_candidates = [col for col in numeric_cols 
                         if col != outcome_col and col != treatment_col]
    
    # Calculate missingness and select top controls_max_features
    missingness = {}
    for col in control_candidates:
        missingness[col] = df_merged[col].isna().sum() / len(df_merged)
    
    # Sort by missingness (lowest first) and take top controls_max_features
    sorted_controls = sorted(missingness.items(), key=lambda x: x[1])[:controls_max_features]
    selected_controls = [col for col, _ in sorted_controls]
    selected_controls_base = list(selected_controls)
    
    print(f"   Selected {len(selected_controls)} control variables (from {len(control_candidates)} candidates)")
    
    # Add lags for each selected control
    if effective_x_lags > 0:
        print(f"   Adding {effective_x_lags} lag(s) for each control...")
        base_controls = list(selected_controls)
        for control_col in base_controls:
            df_merged = create_lags(df_merged, control_col, effective_x_lags)
            # Add lag columns to selected_controls list
            for lag in range(1, effective_x_lags + 1):
                selected_controls.append(f"{control_col}_lag{lag}")
    
    # Drop rows with missing D (leave Y missingness for spec-level filtering)
    print("\n9. Dropping rows with missing treatment...")
    required_cols = [treatment_col]
    initial_rows = len(df_merged)
    missing_info = {col: int(df_merged[col].isna().sum()) for col in required_cols}
    for col, missing_count in missing_info.items():
        pct = (missing_count / initial_rows * 100) if initial_rows else 0
        print(f"   Missing {col}: {missing_count:,} ({pct:.1f}%)")
    
    df_merged = df_merged.dropna(subset=required_cols)
    dropped_rows = initial_rows - len(df_merged)
    print(f"   Dropped {dropped_rows:,} rows ({dropped_rows/initial_rows*100:.1f}%)")
    print(f"   Final panel: {len(df_merged):,} observations")
    print(f"   Countries: {df_merged['iso3'].nunique()}")
    print(f"   Date range: {df_merged['date'].min()} to {df_merged['date'].max()}")
    if len(df_merged) == 0:
        raise ValueError(
            "No observations remain after dropping rows with missing Y, D, or Y_lag1. "
            "Check outcome column coverage, treatment coverage, and date range."
        )
    
    # Reduce to the analysis-ready columns (keep candidate outcomes for robustness runs).
    matched_candidates = []
    for candidate in outcome_candidates:
        for col in numeric_cols:
            if candidate.lower() == col.lower() or candidate.lower() in col.lower() or col.lower() in candidate.lower():
                if col not in matched_candidates:
                    matched_candidates.append(col)

    panel_cols = [
        'iso3',
        'date',
        'Y',
        'Y_lag1',
        treatment_col,
    ] + matched_candidates + selected_controls
    panel_cols = [c for c in panel_cols if c in df_merged.columns]
    seen = set()
    panel_cols = [c for c in panel_cols if not (c in seen or seen.add(c))]
    df_panel = df_merged[panel_cols].copy()

    # Add explicit aliases for downstream clarity
    df_panel['unit_id'] = df_panel['iso3']
    df_panel['time_id'] = df_panel['date']
    df_panel['y'] = df_panel['Y']
    df_panel['d'] = df_panel[treatment_col]
    if 'Y_lag1' in df_panel.columns:
        df_panel['y_lag1'] = df_panel['Y_lag1']

    # Save processed panel
    print(f"\n10. Saving processed panel...")
    processed_panel_path.parent.mkdir(parents=True, exist_ok=True)
    df_panel.to_parquet(processed_panel_path, index=False)
    df_panel.to_parquet(cached_panel_path, index=False)
    print(f"   Saved to: {processed_panel_path}")
    print(f"   Cached to: {cached_panel_path}")
    
    # Write diagnostics
    print(f"\n11. Writing diagnostics...")
    diagnostics_path = Path("outputs/empirical_validation/diagnostics_data.md")
    diagnostics_path.parent.mkdir(parents=True, exist_ok=True)

    # Treatment summary stats
    treatment_stats = df_panel[treatment_col].describe()

    # Balance diagnostics
    periods = sorted(df_panel['date'].dropna().unique())
    n_periods = len(periods)
    counts_by_unit = df_panel.groupby('iso3')['date'].nunique()
    balanced = bool((counts_by_unit == n_periods).all()) if n_periods > 0 else False
    share_missing = 1.0
    if n_periods > 0:
        share_missing = 1.0 - (len(df_panel) / (int(df_panel['iso3'].nunique()) * n_periods))

    diagnostics_content = f"""# Data Diagnostics: GMD-IMF Panel

## Sample Information

- **Sample size**: {len(df_panel):,} observations
- **Number of countries**: {df_panel['iso3'].nunique()}
- **Number of periods**: {n_periods}
- **Time periods**: {df_panel['date'].min().strftime('%Y-%m-%d')} to {df_panel['date'].max().strftime('%Y-%m-%d')}
- **Frequency**: {freq}
- **Balanced panel**: {balanced}
- **Share missing (vs. balanced)**: {share_missing:.3f}
- **Countries included (iso3)**: {", ".join(sorted(df_panel['iso3'].unique()))}

## Outcome Variable

- **Chosen outcome column**: `{outcome_col}`
- **Transformation**: `{outcome_transform}`
- **Alternative outcome candidates retained**: {", ".join(matched_candidates) if matched_candidates else "None"}

## Treatment Variable

- **Treatment column**: `{treatment_col}`
- **Preprocessing**: none in panel build (winsorization/standardization applied at estimation if requested)
- **Summary statistics**:
  - Mean: {treatment_stats['mean']:.4f}
  - Std: {treatment_stats['std']:.4f}
  - Min: {treatment_stats['min']:.4f}
  - 25%: {treatment_stats['25%']:.4f}
  - 50%: {treatment_stats['50%']:.4f}
  - 75%: {treatment_stats['75%']:.4f}
  - Max: {treatment_stats['max']:.4f}
- **Non-zero observations**: {(df_merged[treatment_col] != 0).sum():,} ({(df_merged[treatment_col] != 0).sum()/len(df_merged)*100:.1f}%)

## Controls

- **Total control features**: {len(selected_controls)}
- **Control variables with missingness rates**:
"""

    for col in selected_controls:
        if col in df_panel.columns:
            miss_rate = df_panel[col].isna().mean()
            n_nonmiss = int(df_panel[col].notna().sum())
            diagnostics_content += f"- `{col}`: missing {miss_rate*100:.1f}% (non-missing {n_nonmiss:,})\n"

    diagnostics_path.write_text(diagnostics_content, encoding="utf-8")
    cached_diag_path.write_text(diagnostics_content, encoding="utf-8")
    
    print(f"   Diagnostics saved to: {diagnostics_path}")
    
    metadata = {
        "cache_key": cache_key,
        "config_path": config_path,
        "freq": freq,
        "start": str(start_date.date()),
        "end": str(end_date.date()),
        "treatment_col": treatment_col,
        "outcome_col": outcome_col,
        "outcome_transform": outcome_transform,
        "matched_outcome_candidates": matched_candidates,
        "selected_controls": selected_controls,
        "selected_controls_base": selected_controls_base,
        "y_lags": y_lags,
        "x_lags": x_lags,
        "effective_y_lags": effective_y_lags,
        "effective_x_lags": effective_x_lags,
        "raw_files": raw_file_stats,
    }
    processed_meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    cached_meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print("\n" + "=" * 60)
    print("Panel construction complete!")
    print("=" * 60)

    return df_panel


if __name__ == "__main__":
    config_path = sys.argv[1] if len(sys.argv) > 1 else "configs/empirical_validation_gmd.yaml"
    
    try:
        df_panel = build_panel(config_path)
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        sys.exit(1)
