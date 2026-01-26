"""
Ingest Global Macro Database (GMD) panel data.

This module provides functionality to load and process GMD data
from Parquet or CSV files with automatic column detection.
"""

import os
import pandas as pd
from pathlib import Path
from typing import Dict, List, Tuple


def load_gmd_panel(gmd_dir: str) -> pd.DataFrame:
    """
    Load GMD panel data from Parquet or CSV file.
    
    Parameters
    ----------
    gmd_dir : str
        Directory containing the GMD data file (.parquet or .csv)
    
    Returns
    -------
    pd.DataFrame
        DataFrame with standardized columns: iso3, date, and all numeric columns.
        Unit and time columns are automatically detected and standardized.
    
    Raises
    ------
    FileNotFoundError
        If no data file is found in gmd_dir
    ValueError
        If unit or time columns cannot be identified
    """
    gmd_path = Path(gmd_dir)
    if not gmd_path.exists():
        raise FileNotFoundError(f"Directory not found: {gmd_dir}")
    
    # Find all parquet and CSV files
    parquet_files = list(gmd_path.glob("*.parquet"))
    csv_files = list(gmd_path.glob("*.csv"))
    
    if not parquet_files and not csv_files:
        raise FileNotFoundError(f"No .parquet or .csv files found in {gmd_dir}")
    
    # Prefer parquet, else CSV
    # If multiple files, pick the largest by size
    all_files = []
    for f in parquet_files:
        all_files.append((f, f.stat().st_size, "parquet"))
    for f in csv_files:
        all_files.append((f, f.stat().st_size, "csv"))
    
    # Sort by file type (parquet first) then by size (largest first)
    all_files.sort(key=lambda x: (x[2] != "parquet", -x[1]))
    file_path, _, file_type = all_files[0]
    
    # Read data
    if file_type == "parquet":
        df = pd.read_parquet(file_path)
    else:
        df = pd.read_csv(file_path)
    
    # Standardize column names to lowercase
    df.columns = df.columns.str.lower()
    
    # Identify unit column
    unit_col = None
    for col in ['iso3', 'countrycode', 'country']:
        if col in df.columns:
            unit_col = col
            break
    
    if unit_col is None:
        raise ValueError("Could not identify unit column. Expected one of: iso3, countrycode, country")
    
    # Rename unit column to iso3
    if unit_col != 'iso3':
        df['iso3'] = df[unit_col]
        if unit_col != 'iso3':
            df = df.drop(columns=[unit_col])
    
    # Identify time column
    time_col = None
    for col in ['date', 'time', 'year']:
        if col in df.columns:
            time_col = col
            break
    
    if time_col is None:
        raise ValueError("Could not identify time column. Expected one of: date, time, year")
    
    # Parse and standardize time column
    if time_col == 'year':
        # Convert year to end-of-year date
        # Handle both numeric and string years
        years = pd.to_numeric(df[time_col], errors='coerce')
        # Create date strings and parse
        date_strings = years.dropna().astype(int).astype(str) + '-12-31'
        df['date'] = pd.NaT
        df.loc[years.notna(), 'date'] = pd.to_datetime(date_strings, errors='coerce')
        df = df.drop(columns=[time_col])
    else:
        df['date'] = pd.to_datetime(df[time_col], errors='coerce')
        if time_col != 'date':
            df = df.drop(columns=[time_col])
    
    # Drop rows with invalid dates instead of raising error
    n_before = len(df)
    df = df.dropna(subset=['date'])
    n_after = len(df)
    if n_before > n_after:
        print(f"   Warning: Dropped {n_before - n_after} rows with invalid dates")
    
    if len(df) == 0:
        raise ValueError(f"All dates failed to parse in column '{time_col}'")
    
    # Select iso3, date, and all numeric columns
    numeric_cols = df.select_dtypes(include=['number']).columns.tolist()
    # Remove iso3 and date from numeric_cols if they were mistakenly included
    numeric_cols = [col for col in numeric_cols if col not in ['iso3', 'date']]
    
    # Create output dataframe with iso3, date, and numeric columns
    output_cols = ['iso3', 'date'] + numeric_cols
    df_output = df[output_cols].copy()
    
    # Sort by iso3 and date
    df_output = df_output.sort_values(['iso3', 'date']).reset_index(drop=True)
    
    return df_output


def describe_gmd(df: pd.DataFrame) -> Dict:
    """
    Describe GMD panel data.
    
    Parameters
    ----------
    df : pd.DataFrame
        GMD panel DataFrame (must have iso3 and date columns)
    
    Returns
    -------
    dict
        Dictionary containing:
        - numeric_columns: list of numeric column names
        - missingness: dict mapping column names to missingness rates
        - date_range: tuple of (min_date, max_date)
        - n_countries: number of unique countries
    """
    if 'iso3' not in df.columns or 'date' not in df.columns:
        raise ValueError("DataFrame must have 'iso3' and 'date' columns")
    
    # Get numeric columns (exclude iso3 and date)
    numeric_cols = df.select_dtypes(include=['number']).columns.tolist()
    numeric_cols = [col for col in numeric_cols if col not in ['iso3', 'date']]
    
    # Calculate missingness rates
    missingness = {}
    for col in numeric_cols:
        missingness[col] = df[col].isna().sum() / len(df)
    
    # Date range
    date_range = (df['date'].min(), df['date'].max())
    
    # Number of countries
    n_countries = df['iso3'].nunique()
    
    return {
        'numeric_columns': numeric_cols,
        'missingness': missingness,
        'date_range': date_range,
        'n_countries': n_countries
    }


if __name__ == "__main__":
    import sys
    
    # Example usage - adjust path as needed
    if len(sys.argv) > 1:
        gmd_dir = sys.argv[1]
    else:
        gmd_dir = "data/raw/gmd"
    
    try:
        df = load_gmd_panel(gmd_dir)
        
        print("=" * 60)
        print("GMD Panel Data Summary")
        print("=" * 60)
        print(f"Total rows: {len(df):,}")
        print(f"Total columns: {len(df.columns)}")
        
        # Get description
        desc = describe_gmd(df)
        
        print(f"\nUnique countries (iso3): {desc['n_countries']}")
        print(f"Date range: {desc['date_range'][0].strftime('%Y-%m-%d')} to {desc['date_range'][1].strftime('%Y-%m-%d')}")
        print(f"\nNumeric columns: {len(desc['numeric_columns'])}")
        
        # Show top 30 numeric columns by completeness (lowest missingness)
        missingness_sorted = sorted(
            desc['missingness'].items(),
            key=lambda x: x[1]
        )[:30]
        
        print("\nTop 30 numeric columns (by completeness):")
        print("-" * 60)
        print(f"{'Column':<40} {'Missing %':<15} {'Non-missing':<15}")
        print("-" * 60)
        for col, miss_rate in missingness_sorted:
            n_nonmiss = len(df) - df[col].isna().sum()
            print(f"{col:<40} {miss_rate*100:>6.2f}%      {n_nonmiss:>12,}")
        
        # Basic stats for top 5 most complete columns
        print("\n" + "=" * 60)
        print("Basic statistics for top 5 most complete columns:")
        print("=" * 60)
        top_5_cols = [col for col, _ in missingness_sorted[:5]]
        if top_5_cols:
            print(df[top_5_cols].describe())
        
        print("\n" + "=" * 60)
        print("First few rows:")
        print(df.head(10))
        print("=" * 60)
        
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        sys.exit(1)
