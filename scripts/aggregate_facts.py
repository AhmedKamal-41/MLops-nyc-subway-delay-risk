#!/usr/bin/env python3
import os
import sys
import logging
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from nyc_delay_risk.aggregation.aggregate import upsert_facts

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)


def main():
    window_minutes = int(os.getenv('WINDOW_MINUTES', 120))
    logger.info(f"Starting aggregation with window={window_minutes} minutes")
    
    try:
        logger.info("Aggregating 60-second buckets...")
        upsert_facts(60, window_minutes)
        print("✓ Aggregated 60-second buckets")
        
        logger.info("Aggregating 300-second buckets...")
        upsert_facts(300, window_minutes)
        print("✓ Aggregated 300-second buckets")
        
        logger.info("Aggregation complete")
        sys.exit(0)
    except Exception as e:
        logger.error(f"Aggregation failed: {e}")
        sys.exit(1)


if __name__ == '__main__':
    main()

