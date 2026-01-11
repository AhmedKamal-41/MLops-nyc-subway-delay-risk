import logging
import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)

# Minimum requirements for splits (fallback for old function)
MIN_POS = 1
MIN_NEG = 1
MIN_ROWS_PER_SPLIT = 20


def split_time_series_balanced(df, time_col='bucket_start', label_col='label', 
                                train_frac=0.70, val_frac=0.15, test_frac=0.15,
                                min_pos=5, min_neg=20, purge_gap_minutes=None):
    """Split DataFrame into train/val/test by time with balanced class distribution.
    
    Uses a three-tier fallback strategy:
    - Tier 1 (holdout_ok): All three splits have both classes with min_pos/min_neg
    - Tier 2 (val_only_ok): Train and Val have both classes, Test=None
    - Tier 3 (cv_only): Cannot satisfy Tier 2, return train=df, val=None, test=None
    
    When purge_gap_minutes is set, enforces time gaps between splits to reduce temporal leakage:
    - val_start_time >= train_end_time + purge_gap_minutes
    - test_start_time >= val_end_time + purge_gap_minutes
    
    Args:
        df: DataFrame with time_col as index or column and label_col column
        time_col: Name of time column (or index name)
        label_col: Name of label column
        train_frac: Fraction for training set (default 0.70)
        val_frac: Fraction for validation set (default 0.15)
        test_frac: Fraction for test set (default 0.15)
        min_pos: Minimum positive samples required in val/test (default 5)
        min_neg: Minimum negative samples required in val/test (default 20)
        purge_gap_minutes: Time gap in minutes between splits (default None). 
                          Only applied when set. Requires DatetimeIndex.
        
    Returns:
        tuple: (train_df, val_df, test_df, eval_mode) where eval_mode is:
            "holdout_ok", "val_only_ok", or "cv_only"
    """
    # Ensure time_col is in index
    if df.index.name != time_col and time_col in df.columns:
        df = df.set_index(time_col)
    elif df.index.name != time_col and time_col not in df.columns:
        raise ValueError(f"Time column '{time_col}' not found in index or columns")
    
    df_sorted = df.sort_index()
    n = len(df_sorted)
    
    # Validate purge gap requirements
    purge_gap = None
    if purge_gap_minutes is not None and purge_gap_minutes > 0:
        if not isinstance(df_sorted.index, pd.DatetimeIndex):
            logger.warning(
                f"purge_gap_minutes={purge_gap_minutes} specified but index is not DatetimeIndex. "
                f"Ignoring purge gap."
            )
            purge_gap_minutes = None
        else:
            purge_gap = pd.Timedelta(minutes=purge_gap_minutes)
            logger.info(f"Applying purge gap of {purge_gap_minutes} minutes between splits")
    
    # Check if dataset has both classes
    unique_labels = sorted(df_sorted[label_col].unique().tolist())
    if len(unique_labels) < 2:
        logger.error(
            f"Cannot create balanced split: dataset contains only one class: {unique_labels}. "
            f"Returning cv_only mode."
        )
        return df_sorted, None, None, "cv_only"
    
    # Generate candidate cut points based on target fractions
    target_train_end = int(n * train_frac)
    target_val_end = int(n * (train_frac + val_frac))
    
    # Search window: start with ideal ratios, expand if needed
    search_radii = [0, 10, 25, 50, 100, 200]
    
    min_val_size = max(30, int(n * 0.05))  # At least 5% or 30 rows for val
    min_test_size = max(30, int(n * 0.05))  # At least 5% or 30 rows for test
    
    # Tier 1: Try to find holdout_ok (all three splits balanced)
    logger.info(f"Searching for balanced split (Tier 1: holdout_ok)...")
    for radius in search_radii:
        train_end_candidates = range(
            max(min_val_size, target_train_end - radius),
            min(n - min_val_size - min_test_size, target_train_end + radius + 1),
            5  # Step by 5 rows
        )
        
        for train_end_idx in train_end_candidates:
            val_end_candidates = range(
                train_end_idx + min_val_size,
                min(n - min_test_size, target_val_end + radius + 1),
                5
            )
            
            for val_end_idx in val_end_candidates:
                # Check purge gap constraints (if applicable)
                if purge_gap is not None:
                    train_end_time = df_sorted.index[train_end_idx - 1] if train_end_idx > 0 else None
                    val_start_time = df_sorted.index[train_end_idx] if train_end_idx < n else None
                    val_end_time = df_sorted.index[val_end_idx - 1] if val_end_idx > train_end_idx else None
                    test_start_time = df_sorted.index[val_end_idx] if val_end_idx < n else None
                    
                    if train_end_time is None or val_start_time is None or val_end_time is None or test_start_time is None:
                        continue  # Skip if we can't determine timestamps
                    
                    # Check purge gaps
                    gap_train_val = val_start_time - train_end_time
                    gap_val_test = test_start_time - val_end_time
                    
                    if gap_train_val < purge_gap or gap_val_test < purge_gap:
                        continue  # Skip this candidate - doesn't satisfy purge gap
                
                # Compute splits
                train_df = df_sorted.iloc[:train_end_idx].copy()
                val_df = df_sorted.iloc[train_end_idx:val_end_idx].copy()
                test_df = df_sorted.iloc[val_end_idx:].copy()
                
                # Check constraints for Tier 1
                train_pos = train_df[label_col].sum()
                train_neg = len(train_df) - train_pos
                val_pos = val_df[label_col].sum()
                val_neg = len(val_df) - val_pos
                test_pos = test_df[label_col].sum()
                test_neg = len(test_df) - test_pos
                
                train_has_both = len(np.unique(train_df[label_col])) >= 2
                val_valid = (val_pos >= min_pos and val_neg >= min_neg and 
                            len(np.unique(val_df[label_col])) >= 2)
                test_valid = (test_pos >= min_pos and test_neg >= min_neg and 
                             len(np.unique(test_df[label_col])) >= 2)
                
                if train_has_both and val_valid and test_valid:
                    # Found Tier 1 split
                    train_end_time_actual = train_df.index[-1] if len(train_df) > 0 else None
                    val_start_time_actual = val_df.index[0] if len(val_df) > 0 else None
                    val_end_time_actual = val_df.index[-1] if len(val_df) > 0 else None
                    test_start_time_actual = test_df.index[0] if len(test_df) > 0 else None
                    
                    logger.info(f"✓ Found balanced split (Tier 1: holdout_ok)")
                    logger.info(f"  Train: {len(train_df)} rows (pos={train_pos}, neg={train_neg})")
                    logger.info(f"  Val: {len(val_df)} rows (pos={val_pos}, neg={val_neg})")
                    logger.info(f"  Test: {len(test_df)} rows (pos={test_pos}, neg={test_neg})")
                    if purge_gap is not None:
                        gap_train_val_actual = (val_start_time_actual - train_end_time_actual).total_seconds() / 60 if val_start_time_actual and train_end_time_actual else None
                        gap_val_test_actual = (test_start_time_actual - val_end_time_actual).total_seconds() / 60 if test_start_time_actual and val_end_time_actual else None
                        logger.info(f"  Cut timestamps: train_end={train_end_time_actual}, val_start={val_start_time_actual} (gap={gap_train_val_actual:.1f} min), val_end={val_end_time_actual}, test_start={test_start_time_actual} (gap={gap_val_test_actual:.1f} min)")
                    else:
                        logger.info(f"  Cut timestamps: train_end={train_end_time_actual}, val_end={val_end_time_actual}")
                    
                    return train_df, val_df, test_df, "holdout_ok"
    
    # Tier 2: Try to find val_only_ok (train + val balanced, test=None)
    logger.info(f"Could not find balanced holdout split. Trying Tier 2 (val_only_ok)...")
    for radius in search_radii:
        train_end_candidates = range(
            max(min_val_size, target_train_end - radius),
            min(n - min_val_size, target_train_end + radius + 1),
            5
        )
        
        for train_end_idx in train_end_candidates:
            # Check purge gap constraint (if applicable)
            if purge_gap is not None:
                train_end_time = df_sorted.index[train_end_idx - 1] if train_end_idx > 0 else None
                val_start_time = df_sorted.index[train_end_idx] if train_end_idx < n else None
                
                if train_end_time is None or val_start_time is None:
                    continue  # Skip if we can't determine timestamps
                
                # Check purge gap
                gap_train_val = val_start_time - train_end_time
                if gap_train_val < purge_gap:
                    continue  # Skip this candidate - doesn't satisfy purge gap
            
            # Use remaining data for val (no test split)
            val_end_idx = n
            
            train_df = df_sorted.iloc[:train_end_idx].copy()
            val_df = df_sorted.iloc[train_end_idx:val_end_idx].copy()
            
            train_pos = train_df[label_col].sum()
            train_neg = len(train_df) - train_pos
            val_pos = val_df[label_col].sum()
            val_neg = len(val_df) - val_pos
            
            train_has_both = len(np.unique(train_df[label_col])) >= 2
            val_valid = (val_pos >= min_pos and val_neg >= min_neg and 
                        len(np.unique(val_df[label_col])) >= 2)
            
            if train_has_both and val_valid:
                # Found Tier 2 split
                train_end_time_actual = train_df.index[-1] if len(train_df) > 0 else None
                val_start_time_actual = val_df.index[0] if len(val_df) > 0 else None
                
                logger.warning(f"⚠ Found split with val only (Tier 2: val_only_ok). Test set not available.")
                logger.info(f"  Train: {len(train_df)} rows (pos={train_pos}, neg={train_neg})")
                logger.info(f"  Val: {len(val_df)} rows (pos={val_pos}, neg={val_neg})")
                logger.info(f"  Test: None (will use CV for evaluation)")
                if purge_gap is not None:
                    gap_train_val_actual = (val_start_time_actual - train_end_time_actual).total_seconds() / 60 if val_start_time_actual and train_end_time_actual else None
                    logger.info(f"  Cut timestamp: train_end={train_end_time_actual}, val_start={val_start_time_actual} (gap={gap_train_val_actual:.1f} min)")
                else:
                    logger.info(f"  Cut timestamp: train_end={train_end_time_actual}")
                
                return train_df, val_df, None, "val_only_ok"
    
    # Tier 3: Try without purge gap if it was set (fallback)
    if purge_gap_minutes is not None and purge_gap_minutes > 0:
        logger.warning(
            f"⚠ Purge gap of {purge_gap_minutes} minutes makes balanced split impossible. "
            f"Falling back to no purge gap and retrying..."
        )
        # Retry without purge gap
        return split_time_series_balanced(
            df, time_col=time_col, label_col=label_col,
            train_frac=train_frac, val_frac=val_frac, test_frac=test_frac,
            min_pos=min_pos, min_neg=min_neg, purge_gap_minutes=None
        )
    
    # Tier 3: cv_only (cannot satisfy even Tier 2)
    logger.warning(
        f"⚠ Could not create balanced val split. Returning cv_only mode. "
        f"All evaluation will use time-series cross-validation."
    )
    logger.info(f"  Train: {len(df_sorted)} rows (full dataset)")
    logger.info(f"  Val: None")
    logger.info(f"  Test: None")
    
    return df_sorted, None, None, "cv_only"


def split_by_time(df):
    """Split DataFrame into train/val/test by time with automatic boundary adjustment.
    
    DEPRECATED: This function is kept for backward compatibility.
    Use split_time_series_balanced() instead for better control.
    
    Sorts globally by bucket_start, then splits:
    - Train: first 70%
    - Val: next 15%
    - Test: last 15%
    
    Returns:
        tuple: (train_df, val_df, test_df) - eval_mode is ignored for backward compatibility
    """
    # Use the new balanced split function with default parameters
    train_df, val_df, test_df, eval_mode = split_time_series_balanced(
        df, time_col='bucket_start', label_col='label',
        train_frac=0.70, val_frac=0.15, test_frac=0.15,
        min_pos=MIN_POS, min_neg=MIN_NEG
    )
    
    # Return only the splits for backward compatibility (ignore eval_mode)
    return train_df, val_df, test_df

