import logging
import uuid
import json
from .feeds import get_subway_feed_urls, get_alerts_feed_url
from .client import fetch_bytes
from .parser import parse_feed
from ..db import get_conn

logger = logging.getLogger(__name__)


def start_run(source, notes=None):
    """Create an ingest run record and return run_id."""
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "INSERT INTO mta.ingest_runs (source, status, notes) VALUES (%s, 'running', %s) RETURNING run_id",
                (source, notes)
            )
            run_id = cur.fetchone()['run_id']
            conn.commit()
            logger.info(f"Started ingest run {run_id} for source {source}")
            return run_id


def finish_run(run_id, status, notes=None):
    """Update ingest run with end time and status."""
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "UPDATE mta.ingest_runs SET ended_at = now(), status = %s, notes = %s WHERE run_id = %s",
                (status, notes, run_id)
            )
            conn.commit()
            logger.info(f"Finished ingest run {run_id} with status {status}")


def insert_raw_events(run_id, feed_url, parsed_entities):
    """Bulk insert parsed entities into mta.raw_events using executemany."""
    if not parsed_entities:
        return 0
    
    with get_conn() as conn:
        with conn.cursor() as cur:
            insert_sql = """
                INSERT INTO mta.raw_events 
                (run_id, feed_type, entity_id, event_ts, line_id, stop_id, trip_id, feed_url, payload)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
            """
            
            rows = []
            for entity in parsed_entities:
                rows.append((
                    run_id,
                    entity['feed_type'],
                    entity['entity_id'],
                    entity['event_ts'],
                    entity['line_id'],
                    entity['stop_id'],
                    entity['trip_id'],
                    feed_url,
                    json.dumps(entity['payload'])
                ))
            
            cur.executemany(insert_sql, rows)
            conn.commit()
            count = len(rows)
            logger.info(f"Inserted {count} events from {feed_url}")
            return count


def ingest_once():
    """Run one complete ingestion cycle: fetch all feeds, parse, and insert."""
    run_id = start_run(source="mta_gtfs_rt_public", notes="ingest_once")
    
    try:
        total_events = 0
        feed_counts = {}
        
        # Process subway feeds
        subway_urls = get_subway_feed_urls()
        logger.info(f"Processing {len(subway_urls)} subway feeds")
        for url in subway_urls:
            try:
                feed_bytes = fetch_bytes(url)
                feed_ts, parsed_entities = parse_feed(feed_bytes)
                count = insert_raw_events(run_id, url, parsed_entities)
                total_events += count
                feed_counts[url] = count
                logger.info(f"Processed {url}: {count} entities")
            except Exception as e:
                logger.error(f"Error processing subway feed {url}: {e}")
                feed_counts[url] = f"error: {str(e)}"
        
        # Process alerts feed
        alerts_url = get_alerts_feed_url()
        logger.info(f"Processing alerts feed: {alerts_url}")
        try:
            feed_bytes = fetch_bytes(alerts_url)
            feed_ts, parsed_entities = parse_feed(feed_bytes)
            count = insert_raw_events(run_id, alerts_url, parsed_entities)
            total_events += count
            feed_counts[alerts_url] = count
            logger.info(f"Processed {alerts_url}: {count} entities")
        except Exception as e:
            logger.error(f"Error processing alerts feed {alerts_url}: {e}")
            feed_counts[alerts_url] = f"error: {str(e)}"
        
        notes = f"Total events: {total_events}"
        finish_run(run_id, "success", notes)
        
        summary = {
            "run_id": str(run_id),
            "status": "success",
            "total_events": total_events,
            "feed_counts": feed_counts
        }
        return summary
        
    except Exception as e:
        error_msg = str(e)
        logger.error(f"Ingestion failed: {error_msg}")
        finish_run(run_id, "failed", error_msg)
        raise

