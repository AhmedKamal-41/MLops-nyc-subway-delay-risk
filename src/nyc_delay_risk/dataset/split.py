import logging

logger = logging.getLogger(__name__)


def split_by_time(df):
    """Split DataFrame into train/val/test by time.
    
    Sorts globally by bucket_start, then splits:
    - Train: first 70%
    - Val: next 15%
    - Test: last 15%
    
    Returns:
        tuple: (train_df, val_df, test_df)
    """
    df_sorted = df.sort_index()
    n = len(df_sorted)
    
    train_end = int(n * 0.70)
    val_end = int(n * 0.85)
    
    train_df = df_sorted.iloc[:train_end].copy()
    val_df = df_sorted.iloc[train_end:val_end].copy()
    test_df = df_sorted.iloc[val_end:].copy()
    
    logger.info(f"Split: train={len(train_df)}, val={len(val_df)}, test={len(test_df)}")
    return train_df, val_df, test_df

