#!/usr/bin/env python3
import sys
import logging
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from nyc_delay_risk.dataset.build import load_facts, build_features, build_label
from nyc_delay_risk.dataset.split import split_time_series_balanced

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)


def main():
    # Create data directory if it doesn't exist
    data_dir = Path(__file__).parent.parent / 'data'
    data_dir.mkdir(exist_ok=True)
    
    logger.info("Loading facts from database...")
    df = load_facts()
    
    logger.info("Building features...")
    df = build_features(df)
    
    logger.info("Building labels...")
    df = build_label(df)
    
    # Sanity check: label distribution and unique keys
    import os
    positive_count = df['label'].sum()
    total_count = len(df)
    positive_rate = positive_count / total_count if total_count > 0 else 0.0
    unique_label_values = sorted(df['label'].unique().tolist())
    alerts_present = (df['alerts_count'] > 0).sum()
    
    # Determine grouping key based on LABEL_LEVEL (may have been changed by fallback)
    label_level = os.getenv('LABEL_LEVEL', 'line')
    if label_level == "line":
        unique_keys = df['line_key'].nunique()
        key_name = "line_keys"
    else:
        unique_keys = df.groupby(['line_key', 'stop_key']).ngroups
        key_name = "line_stop_keys"
    
    # Print sanity check summary
    print(f"\n=== Label Sanity Check ===")
    print(f"Labels: {positive_count} positive ({positive_rate:.1%}), {total_count} total, {unique_keys} unique {key_name}")
    print(f"Unique label values: {unique_label_values}")
    print(f"Rows with alerts_count > 0: {alerts_present} out of {total_count} ({alerts_present/total_count:.2%})")
    
    # Show final config (logged in build_label, but show here too)
    label_target = os.getenv('LABEL_TARGET', 'onset')
    horizon_minutes = os.getenv('LABEL_HORIZON_MINUTES', '15')
    include_current = os.getenv('LABEL_INCLUDE_CURRENT', '1')
    print(f"Final label config: level={label_level}, target={label_target}, horizon={horizon_minutes}, include_current={include_current}")
    
    if positive_count == 0 or len(unique_label_values) == 1:
        logger.warning("WARNING: Single class detected! Training will fail.")
        if positive_count == 0:
            logger.warning("No positive labels created!")
    
    logger.info("Splitting by time with balanced class distribution...")
    
    # Check if purge gap should be applied (only for presence_now)
    label_target = os.getenv('LABEL_TARGET', 'presence_now')
    purge_gap_minutes = None
    if label_target == 'presence_now':
        purge_gap_minutes_str = os.getenv('SPLIT_PURGE_MINUTES', '10')
        try:
            purge_gap_minutes = int(purge_gap_minutes_str)
            if purge_gap_minutes > 0:
                logger.info(f"LABEL_TARGET=presence_now: Applying purge gap of {purge_gap_minutes} minutes between splits to reduce temporal leakage")
            else:
                purge_gap_minutes = None
        except (ValueError, TypeError):
            logger.warning(f"Invalid SPLIT_PURGE_MINUTES value: {purge_gap_minutes_str}. Ignoring purge gap.")
            purge_gap_minutes = None
    
    train_df, val_df, test_df, eval_mode = split_time_series_balanced(
        df, time_col='bucket_start', label_col='label',
        train_frac=0.70, val_frac=0.15, test_frac=0.15,
        min_pos=5, min_neg=20, purge_gap_minutes=purge_gap_minutes
    )
    
    # Save to parquet files (only non-None splits)
    train_path = data_dir / 'train.parquet'
    val_path = data_dir / 'val.parquet'
    test_path = data_dir / 'test.parquet'
    
    logger.info(f"Saving train set to {train_path}...")
    train_df.to_parquet(train_path)
    
    if val_df is not None:
        logger.info(f"Saving val set to {val_path}...")
        val_df.to_parquet(val_path)
    else:
        logger.warning(f"Val set is None (eval_mode={eval_mode}). Skipping val.parquet write.")
        # Create empty parquet file with same schema for compatibility
        if val_path.exists():
            val_path.unlink()  # Remove old file if exists
    
    if test_df is not None:
        logger.info(f"Saving test set to {test_path}...")
        test_df.to_parquet(test_path)
    else:
        logger.warning(f"Test set is None (eval_mode={eval_mode}). Skipping test.parquet write.")
        # Create empty parquet file with same schema for compatibility
        if test_path.exists():
            test_path.unlink()  # Remove old file if exists
    
    # Print summary
    print("\n=== Dataset Summary ===")
    train_unique = sorted(train_df['label'].unique().tolist())
    train_pos = train_df['label'].sum()
    train_neg = len(train_df) - train_pos
    print(f"Train: {len(train_df)} rows, pos={train_pos}, neg={train_neg}, positive rate: {train_df['label'].mean():.2%}, unique labels: {train_unique}")
    
    if val_df is not None:
        val_unique = sorted(val_df['label'].unique().tolist())
        val_pos = val_df['label'].sum()
        val_neg = len(val_df) - val_pos
        print(f"Val: {len(val_df)} rows, pos={val_pos}, neg={val_neg}, positive rate: {val_df['label'].mean():.2%}, unique labels: {val_unique}")
    else:
        print(f"Val: None (eval_mode={eval_mode})")
    
    if test_df is not None:
        test_unique = sorted(test_df['label'].unique().tolist())
        test_pos = test_df['label'].sum()
        test_neg = len(test_df) - test_pos
        print(f"Test: {len(test_df)} rows, pos={test_pos}, neg={test_neg}, positive rate: {test_df['label'].mean():.2%}, unique labels: {test_unique}")
    else:
        print(f"Test: None (eval_mode={eval_mode})")
    
    print(f"\nEval mode: {eval_mode}")
    
    logger.info("Dataset building complete")
    sys.exit(0)


if __name__ == '__main__':
    main()

