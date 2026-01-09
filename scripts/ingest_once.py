#!/usr/bin/env python3
import sys
import logging
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from nyc_delay_risk.ingestion.ingest import ingest_once

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)


def main():
    try:
        logger.info("Starting one-time ingestion...")
        summary = ingest_once()
        
        print("\n=== Ingestion Summary ===")
        print(f"Run ID: {summary['run_id']}")
        print(f"Status: {summary['status']}")
        print(f"Total Events: {summary['total_events']}")
        print("\nFeed Counts:")
        for url, count in summary['feed_counts'].items():
            print(f"  {url}: {count}")
        
        sys.exit(0)
    except Exception as e:
        logger.error(f"Ingestion failed: {e}")
        sys.exit(1)


if __name__ == '__main__':
    main()

