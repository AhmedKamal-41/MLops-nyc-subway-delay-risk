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

