#!/usr/bin/env python3
import sys
import logging
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from nyc_delay_risk.db import get_conn, query_one

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)


def main():
    try:
        logger.info("Connecting to database...")
        conn = get_conn()
        logger.info("Connection successful")
        
        logger.info("Running connectivity check...")
        result = query_one("SELECT 1 AS ok")
        if result and result['ok'] == 1:
            logger.info("Connectivity check passed")
        else:
            logger.error("Connectivity check failed")
            sys.exit(1)
        
        logger.info("Checking table counts...")
        count_result = query_one("SELECT COUNT(*) AS n FROM mta.raw_events")
        if count_result:
            logger.info(f"mta.raw_events count: {count_result['n']}")
        else:
            logger.warning("Could not get count from mta.raw_events")
        
        logger.info("All checks passed")
        
    except Exception as e:
        logger.error(f"Database check failed: {e}")
        sys.exit(1)


if __name__ == '__main__':
    main()

