"""
Ingest IMF monetary policy shocks data.

This module provides functionality to load and process IMF shock data
from Excel or CSV files, with automatic sheet detection and country mapping.
"""

import os
import pandas as pd
from pathlib import Path
from typing import Optional

# Try to import pycountry for country name to ISO3 conversion
try:
    import pycountry
    HAS_PYCOUNTRY = True
except ImportError:
    HAS_PYCOUNTRY = False


def load_imf_shocks(shocks_dir: str, country_map_path: Optional[str] = None, freq: str = "Q") -> pd.DataFrame:
    """
    Load and process IMF monetary policy shocks data.
    
    Parameters
    ----------
    shocks_dir : str
        Directory containing the shocks data file (.xlsx or .csv)
    country_map_path : str | None, optional
        Path to country mapping CSV file (shock_country -> iso3).
        Required if iso3 column is not present in the data.
    freq : str, default "Q"
        Aggregation frequency: "M" (monthly) or "Q" (quarterly)
    
    Returns
    -------
    pd.DataFrame
        DataFrame with columns: iso3, date, mps
        Aggregated to the specified frequency.
    
    Raises
    ------
    FileNotFoundError
        If no .xlsx or .csv file is found in shocks_dir
    ValueError
        If required columns are missing or country mapping fails
    """
    if freq not in ["M", "Q"]:
        raise ValueError(f"freq must be 'M' or 'Q', got '{freq}'")
    
    # Auto-detect first .xlsx or .csv in shocks_dir
    shocks_path = Path(shocks_dir)
    if not shocks_path.exists():
        raise FileNotFoundError(f"Directory not found: {shocks_dir}")
    
    xlsx_files = list(shocks_path.glob("*.xlsx"))
    csv_files = list(shocks_path.glob("*.csv"))
    
    if not xlsx_files and not csv_files:
        raise FileNotFoundError(f"No .xlsx or .csv files found in {shocks_dir}")
    
    # Prefer .xlsx if both exist
    if xlsx_files:
        file_path = xlsx_files[0]
        file_ext = "xlsx"
    else:
        file_path = csv_files[0]
        file_ext = "csv"
    
    # Load data
    if file_ext == "xlsx":
        # Read all sheets and find one with 'mps' column
        excel_file = pd.ExcelFile(file_path)
        sheets_with_mps = []
        
        for sheet_name in excel_file.sheet_names:
            df_test = pd.read_excel(excel_file, sheet_name=sheet_name, nrows=0)
            if 'mps' in df_test.columns.str.lower():
                df_full = pd.read_excel(excel_file, sheet_name=sheet_name)
                sheets_with_mps.append((sheet_name, df_full))
        
        if not sheets_with_mps:
            raise ValueError(f"No sheet with 'mps' column found in {file_path}")
        
        # Pick the largest sheet if multiple
        sheets_with_mps.sort(key=lambda x: len(x[1]), reverse=True)
        df = sheets_with_mps[0][1]
    else:
        df = pd.read_csv(file_path)
    
    # Standardize column names to lowercase
    df.columns = df.columns.str.lower()
    
    # Check for required columns
    has_country = 'country' in df.columns
    has_iso3 = 'iso3' in df.columns
    has_date = 'date' in df.columns
    has_meeting_date = 'meeting_date' in df.columns
    has_market_date = 'market_date' in df.columns
    has_orig_date = 'orig_date' in df.columns
    has_mps = 'mps' in df.columns
    
    if not has_mps:
        raise ValueError("Required column 'mps' not found in data")
    
    if not (has_country or has_iso3):
        raise ValueError("Required column 'country' or 'iso3' not found in data")
    
    if not (has_date or has_meeting_date or has_market_date or has_orig_date):
        raise ValueError("Required column 'date', 'meeting_date', 'market_date', or 'orig_date' not found in data")
    
    # Prepare country/iso3 column
    if has_iso3:
        df['iso3'] = df['iso3']
    else:
        # Try to map country names to ISO3 codes
        if country_map_path is not None:
            # Use provided country map file
            country_map = pd.read_csv(country_map_path)
            country_map.columns = country_map.columns.str.lower()
            
            if 'shock_country' not in country_map.columns or 'iso3' not in country_map.columns:
                raise ValueError("country_map must contain 'shock_country' and 'iso3' columns")
            
            # Merge to get iso3
            df = df.merge(
                country_map[['shock_country', 'iso3']],
                left_on='country',
                right_on='shock_country',
                how='left'
            )
        elif HAS_PYCOUNTRY:
            # Special mappings for non-standard country names
            special_mappings = {
                'eurozone': 'EUR',
                'euro area': 'EUR',
                'euro area (19 countries)': 'EUR',
                'european union': 'EUU',
                'uk': 'GBR',
                'united kingdom': 'GBR',
                'usa': 'USA',
                'united states': 'USA',
                'united states of america': 'USA',
            }
            
            # Try to use pycountry to convert country names to ISO3
            def country_to_iso3(country_name):
                if pd.isna(country_name):
                    return None
                
                country_name_lower = str(country_name).lower().strip()
                
                # Check special mappings first
                if country_name_lower in special_mappings:
                    return special_mappings[country_name_lower]
                
                try:
                    # Try exact match first
                    country = pycountry.countries.lookup(country_name)
                    return country.alpha_3
                except LookupError:
                    # Try fuzzy match
                    try:
                        # Search by name
                        matches = list(pycountry.countries.search_fuzzy(country_name))
                        if matches:
                            return matches[0].alpha_3
                    except:
                        pass
                return None
            
            df['iso3'] = df['country'].apply(country_to_iso3)
        else:
            raise ValueError(
                "iso3 column not found and country_map_path not provided. "
                "Install pycountry (pip install pycountry) or provide a country_map_path."
            )
        
        if df['iso3'].isna().any():
            missing_countries = df[df['iso3'].isna()]['country'].unique()
            raise ValueError(f"Could not map countries to iso3: {missing_countries.tolist()}")
    
    # Prepare date column (prefer market_date over orig_date if both exist)
    if has_date:
        date_col = 'date'
    elif has_meeting_date:
        date_col = 'meeting_date'
    elif has_market_date:
        date_col = 'market_date'
    elif has_orig_date:
        date_col = 'orig_date'
    else:
        raise ValueError("No valid date column found")
    
    df['date'] = pd.to_datetime(df[date_col], errors='coerce')
    
    if df['date'].isna().any():
        raise ValueError(f"Failed to parse some dates in column '{date_col}'")
    
    # Select and rename columns
    df = df[['iso3', 'date', 'mps']].copy()
    
    # Aggregate to specified frequency
    # Group by iso3 and resample to period end dates
    df = df.set_index('date')
    
    # Resample to specified frequency and sum mps within each period
    # The resampled index will be the period end date
    freq_map = {"Q": "QE", "M": "ME"}  # Use end-of-period frequency codes
    df_agg = df.groupby('iso3').resample(freq_map[freq])['mps'].sum()
    df_agg = df_agg.reset_index(level=0, drop=False)  # Keep iso3 from index
    df_agg = df_agg.reset_index()  # Make date a column
    
    # Sort by iso3 and date
    df_agg = df_agg.sort_values(['iso3', 'date']).reset_index(drop=True)
    
    return df_agg


if __name__ == "__main__":
    import sys
    
    # Example usage - adjust paths as needed
    if len(sys.argv) > 1:
        shocks_dir = sys.argv[1]
    else:
        shocks_dir = "data/raw/imf_shocks"
    
    country_map_path = sys.argv[2] if len(sys.argv) > 2 else None
    freq = sys.argv[3] if len(sys.argv) > 3 else "Q"
    
    try:
        df = load_imf_shocks(shocks_dir, country_map_path, freq)
        
        print("=" * 60)
        print("IMF Shocks Data Summary")
        print("=" * 60)
        print(f"Total rows: {len(df):,}")
        print(f"Unique countries (iso3): {df['iso3'].nunique()}")
        print(f"Date range: {df['date'].min().strftime('%Y-%m-%d')} to {df['date'].max().strftime('%Y-%m-%d')}")
        print(f"Aggregation frequency: {freq}")
        print(f"\nFirst few rows:")
        print(df.head(10))
        print(f"\nLast few rows:")
        print(df.tail(10))
        print("=" * 60)
        
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)
