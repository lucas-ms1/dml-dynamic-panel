"""
Time-based cross-validation folds with buffer and lag purge.

This module provides functionality to create time-based cross-validation folds
for panel data, with optional buffer and lag-purge periods to prevent leakage.
"""

import pandas as pd
import numpy as np
from typing import List, Dict, Optional


def make_time_folds(
    unique_dates: List[pd.Timestamp],
    k: int,
    buffer: int = 0,
    lag_purge: int = 0
) -> List[Dict]:
    """
    Create k-fold time-based cross-validation splits with buffer and lag purge.
    
    Parameters
    ----------
    unique_dates : List[pd.Timestamp]
        List of unique dates (will be sorted)
    k : int
        Number of folds
    buffer : int, default 0
        Number of periods to exclude from training set immediately
        adjacent to each test block
    lag_purge : int, default 0
        Number of additional adjacent periods to exclude because lagged
        features can mechanically connect training and evaluation blocks
    
    Returns
    -------
    List[Dict]
        List of fold dictionaries, each containing:
        - 'test_dates': List of dates in test set
        - 'train_dates': List of dates in training set (excluding buffer/purge)
        - 'excluded_dates': Non-test dates excluded by buffer/purge
    
    Examples
    --------
    >>> dates = pd.date_range('2020-01-01', periods=12, freq='M')
    >>> folds = make_time_folds(dates.tolist(), k=3, buffer=1)
    >>> len(folds)
    3
    >>> 'test_dates' in folds[0]
    True
    >>> 'train_dates' in folds[0]
    True
    """
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    buffer = int(buffer)
    lag_purge = int(lag_purge)
    if buffer < 0:
        raise ValueError(f"buffer must be >= 0, got {buffer}")
    if lag_purge < 0:
        raise ValueError(f"lag_purge must be >= 0, got {lag_purge}")
    if len(unique_dates) < k:
        raise ValueError(f"Not enough dates ({len(unique_dates)}) for {k} folds")

    effective_buffer = buffer + lag_purge
    
    # Sort dates
    sorted_dates = sorted(set(unique_dates))
    n_dates = len(sorted_dates)
    
    # Split into k contiguous blocks (as equal size as possible)
    # Calculate block sizes
    base_size = n_dates // k
    remainder = n_dates % k
    
    block_sizes = [base_size + 1 if i < remainder else base_size for i in range(k)]
    
    # Create blocks
    folds = []
    start_idx = 0
    
    for i in range(k):
        block_size = block_sizes[i]
        end_idx = start_idx + block_size
        
        # Test dates for this fold
        test_dates = sorted_dates[start_idx:end_idx]
        
        # Training dates: all dates outside the test block and effective
        # buffer/purge window around it.
        excluded_start = max(0, start_idx - effective_buffer)
        excluded_end = min(n_dates, end_idx + effective_buffer)
        excluded_window = set(sorted_dates[excluded_start:excluded_end])
        test_set = set(test_dates)
        excluded_dates = sorted(d for d in excluded_window if d not in test_set)
        train_dates = [d for d in sorted_dates if d not in excluded_window]
        
        folds.append({
            'test_dates': test_dates,
            'train_dates': sorted(train_dates),  # Ensure sorted
            'buffer': int(buffer),
            'lag_purge': int(lag_purge),
            'effective_buffer': int(effective_buffer),
            'excluded_dates': excluded_dates,
            'n_train_dates': int(len(train_dates)),
            'n_test_dates': int(len(test_dates)),
            'n_excluded_dates': int(len(excluded_dates))
        })
        
        start_idx = end_idx
    
    return folds


def default_buffer_rules(T: int) -> Dict[str, int]:
    """
    Return default buffer rules based on T.

    - Blog: ceil(log T)
    - Bsqrt: floor(sqrt T)
    """
    T_int = int(T)
    safe_T = max(3, T_int)
    b_log = int(max(1, np.ceil(np.log(safe_T))))
    b_sqrt = int(max(1, np.floor(np.sqrt(T_int))))
    return {"Blog": b_log, "Bsqrt": b_sqrt}


def _acf_1d(x: np.ndarray, max_lag: int) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    if x.size == 0:
        return np.array([], dtype=float)
    x = x - np.nanmean(x)
    denom = np.dot(x, x)
    if denom <= 0 or not np.isfinite(denom):
        return np.zeros(max_lag, dtype=float)
    acf_vals = []
    for lag in range(1, max_lag + 1):
        acf_vals.append(float(np.dot(x[:-lag], x[lag:]) / denom))
    return np.asarray(acf_vals, dtype=float)


def suggest_buffer_length_acf(
    x: np.ndarray,
    *,
    threshold: float = 0.05,
    max_lag: Optional[int] = None
) -> int:
    """
    Heuristic buffer suggestion: smallest B such that |ACF(lag)| < threshold
    for all lags >= B, computed up to max_lag. Returns max_lag if no B meets
    the criterion. This is a rule-of-thumb only, not theory.
    """
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if x.size < 2:
        return 0
    max_lag_eff = min(int(max_lag) if max_lag is not None else 20, x.size - 1)
    if max_lag_eff <= 0:
        return 0
    acf_vals = _acf_1d(x, max_lag_eff)
    for b in range(1, max_lag_eff + 1):
        if np.all(np.abs(acf_vals[b - 1:]) < threshold):
            return b
    return max_lag_eff


if __name__ == "__main__":
    # Unit test with fake date range
    print("=" * 60)
    print("Unit Test: make_time_folds")
    print("=" * 60)
    
    # Create a fake date range: monthly data for 3 years
    dates = pd.date_range('2020-01-01', periods=36, freq='M')
    print(f"\nTest dates: {len(dates)} monthly dates")
    print(f"Date range: {dates[0].strftime('%Y-%m-%d')} to {dates[-1].strftime('%Y-%m-%d')}")
    
    # Test 1: 3 folds, no buffer
    print("\n" + "-" * 60)
    print("Test 1: k=3, buffer=0")
    print("-" * 60)
    folds1 = make_time_folds(dates.tolist(), k=3, buffer=0)
    for i, fold in enumerate(folds1):
        print(f"\nFold {i+1}:")
        print(f"  Test dates: {len(fold['test_dates'])} ({fold['test_dates'][0].strftime('%Y-%m-%d')} to {fold['test_dates'][-1].strftime('%Y-%m-%d')})")
        print(f"  Train dates: {len(fold['train_dates'])} ({fold['train_dates'][0].strftime('%Y-%m-%d')} to {fold['train_dates'][-1].strftime('%Y-%m-%d')})")
        print(f"  Total: {len(fold['test_dates']) + len(fold['train_dates'])} (should be {len(dates)})")
    
    # Test 2: 4 folds, buffer=1
    print("\n" + "-" * 60)
    print("Test 2: k=4, buffer=1")
    print("-" * 60)
    folds2 = make_time_folds(dates.tolist(), k=4, buffer=1)
    for i, fold in enumerate(folds2):
        print(f"\nFold {i+1}:")
        print(f"  Test dates: {len(fold['test_dates'])} ({fold['test_dates'][0].strftime('%Y-%m-%d')} to {fold['test_dates'][-1].strftime('%Y-%m-%d')})")
        print(f"  Train dates: {len(fold['train_dates'])} ({fold['train_dates'][0].strftime('%Y-%m-%d')} to {fold['train_dates'][-1].strftime('%Y-%m-%d')})")
        # Check that buffer dates are excluded
        sorted_dates_list = sorted(dates.tolist())
        test_start_date = fold['test_dates'][0]
        test_end_date = fold['test_dates'][-1]
        test_start_idx = sorted_dates_list.index(test_start_date)
        test_end_idx = sorted_dates_list.index(test_end_date)
        if test_start_idx > 0:
            buffer_date_before = sorted_dates_list[test_start_idx - 1]
            if buffer_date_before in fold['train_dates']:
                print(f"  WARNING: Buffer date {buffer_date_before.strftime('%Y-%m-%d')} found in train set!")
            else:
                print(f"  ✓ Buffer date {buffer_date_before.strftime('%Y-%m-%d')} correctly excluded")
        if test_end_idx < len(sorted_dates_list) - 1:
            buffer_date_after = sorted_dates_list[test_end_idx + 1]
            if buffer_date_after in fold['train_dates']:
                print(f"  WARNING: Buffer date {buffer_date_after.strftime('%Y-%m-%d')} found in train set!")
            else:
                print(f"  ✓ Buffer date {buffer_date_after.strftime('%Y-%m-%d')} correctly excluded")
    
    # Test 3: 5 folds, buffer=2
    print("\n" + "-" * 60)
    print("Test 3: k=5, buffer=2")
    print("-" * 60)
    folds3 = make_time_folds(dates.tolist(), k=5, buffer=2)
    for i, fold in enumerate(folds3):
        print(f"\nFold {i+1}:")
        print(f"  Test dates: {len(fold['test_dates'])} ({fold['test_dates'][0].strftime('%Y-%m-%d')} to {fold['test_dates'][-1].strftime('%Y-%m-%d')})")
        print(f"  Train dates: {len(fold['train_dates'])} ({fold['train_dates'][0].strftime('%Y-%m-%d')} to {fold['train_dates'][-1].strftime('%Y-%m-%d')})")
    
    # Summary statistics
    print("\n" + "=" * 60)
    print("Summary Statistics")
    print("=" * 60)
    print(f"\nTest 1 (k=3, buffer=0):")
    test_sizes1 = [len(f['test_dates']) for f in folds1]
    train_sizes1 = [len(f['train_dates']) for f in folds1]
    print(f"  Test sizes: {test_sizes1} (mean: {np.mean(test_sizes1):.1f})")
    print(f"  Train sizes: {train_sizes1} (mean: {np.mean(train_sizes1):.1f})")
    
    print(f"\nTest 2 (k=4, buffer=1):")
    test_sizes2 = [len(f['test_dates']) for f in folds2]
    train_sizes2 = [len(f['train_dates']) for f in folds2]
    print(f"  Test sizes: {test_sizes2} (mean: {np.mean(test_sizes2):.1f})")
    print(f"  Train sizes: {train_sizes2} (mean: {np.mean(train_sizes2):.1f})")
    
    print(f"\nTest 3 (k=5, buffer=2):")
    test_sizes3 = [len(f['test_dates']) for f in folds3]
    train_sizes3 = [len(f['train_dates']) for f in folds3]
    print(f"  Test sizes: {test_sizes3} (mean: {np.mean(test_sizes3):.1f})")
    print(f"  Train sizes: {train_sizes3} (mean: {np.mean(train_sizes3):.1f})")
    
    print("\n" + "=" * 60)
    print("All tests completed!")
    print("=" * 60)
