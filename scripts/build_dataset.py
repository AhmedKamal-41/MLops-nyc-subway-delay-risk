#!/usr/bin/env python3
import sys
import logging
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from nyc_delay_risk.dataset.build import load_facts, build_features, build_label
from nyc_delay_risk.dataset.split import split_by_time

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
    
    # Debug: Check label distribution and alerts presence
    positive_count = df['label'].sum()
    total_count = len(df)
    alerts_present = (df['alerts_count'] > 0).sum()
    
    logger.info(f"Label distribution: {positive_count} positive ({positive_count/total_count:.2%}), {total_count - positive_count} negative")
    logger.info(f"Rows with alerts_count > 0: {alerts_present} out of {total_count} ({alerts_present/total_count:.2%})")
    
    if positive_count == 0:
        logger.warning("WARNING: No positive labels created! Training will fail.")
        logger.warning("This means no alerts were found in the 15-minute forward windows.")
        logger.warning("Possible reasons:")
        logger.warning("  1. No alerts in the data window")
        logger.warning("  2. Alerts are too sparse (not within 15 minutes of each other)")
        logger.warning("  3. Label building logic issue")
    
    logger.info("Splitting by time...")
    train_df, val_df, test_df = split_by_time(df)
    
    # Save to parquet files
    train_path = data_dir / 'train.parquet'
    val_path = data_dir / 'val.parquet'
    test_path = data_dir / 'test.parquet'
    
    logger.info(f"Saving train set to {train_path}...")
    train_df.to_parquet(train_path)
    
    logger.info(f"Saving val set to {val_path}...")
    val_df.to_parquet(val_path)
    
    logger.info(f"Saving test set to {test_path}...")
    test_df.to_parquet(test_path)
    
    # Print summary
    print("\n=== Dataset Summary ===")
    print(f"Train: {len(train_df)} rows, positive rate: {train_df['label'].mean():.2%}")
    print(f"Val: {len(val_df)} rows, positive rate: {val_df['label'].mean():.2%}")
    print(f"Test: {len(test_df)} rows, positive rate: {test_df['label'].mean():.2%}")
    
    logger.info("Dataset building complete")
    sys.exit(0)


if __name__ == '__main__':
    main()

