import logging
import uuid
import json
from .feeds import get_target_routes, get_required_feed_urls_for_routes, get_alerts_feed_url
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
    """Run one complete ingestion cycle: fetch all feeds, parse, and insert.
    
    Handles parse errors with retry logic: retry once on protobuf_parse_error,
    then skip the feed if it still fails. Continues processing other feeds.
    
    Supports route filtering via TARGET_ROUTES environment variable.
    """
    run_id = start_run(source="mta_gtfs_rt_public", notes="ingest_once")
    
    # Get target routes if specified
    target_routes = get_target_routes()
    route_filter = target_routes if target_routes else None
    
    if target_routes:
        logger.info(f"TARGET_ROUTES enabled: {sorted(target_routes)}")
    
    # Get feed URLs (filtered by routes if TARGET_ROUTES is set)
    subway_urls = get_required_feed_urls_for_routes(target_routes)
    logger.info(f"Fetching {len(subway_urls)} feed urls for selected routes")
    
    total_events = 0
    feed_counts = {}
    successful_feeds = 0
    
    # Process subway feeds
    for url in subway_urls:
        try:
            # First attempt
            feed_bytes = fetch_bytes(url)
            feed_ts, parsed_entities = parse_feed(feed_bytes, url=url, route_filter=route_filter)
            count = insert_raw_events(run_id, url, parsed_entities)
            total_events += count
            feed_counts[url] = count
            successful_feeds += 1
            logger.info(f"Parsed {len(parsed_entities)} entities after route filtering from {url}: {count} inserted")
        except ValueError as e:
            # Check if it's a protobuf parse error
            if "protobuf_parse_error" in str(e):
                # Retry once
                logger.warning(f"Parse error for {url}, retrying once...")
                try:
                    feed_bytes = fetch_bytes(url)
                    feed_ts, parsed_entities = parse_feed(feed_bytes, url=url, route_filter=route_filter)
                    count = insert_raw_events(run_id, url, parsed_entities)
                    total_events += count
                    feed_counts[url] = count
                    successful_feeds += 1
                    logger.info(f"Parsed {len(parsed_entities)} entities after route filtering from {url} after retry: {count} inserted")
                except ValueError as retry_error:
                    if "protobuf_parse_error" in str(retry_error):
                        logger.warning(f"Parse error for {url} after retry, skipping feed")
                        feed_counts[url] = "error: protobuf_parse_error"
                    else:
                        logger.error(f"Error processing subway feed {url} after retry: {retry_error}")
                        feed_counts[url] = f"error: {str(retry_error)}"
                except Exception as retry_error:
                    logger.error(f"Error processing subway feed {url} after retry: {retry_error}")
                    feed_counts[url] = f"error: {str(retry_error)}"
            else:
                logger.error(f"Error processing subway feed {url}: {e}")
                feed_counts[url] = f"error: {str(e)}"
        except Exception as e:
            logger.error(f"Error processing subway feed {url}: {e}")
            feed_counts[url] = f"error: {str(e)}"
    
    # Process alerts feed (also apply route filtering if enabled)
    alerts_url = get_alerts_feed_url()
    logger.info(f"Processing alerts feed: {alerts_url}")
    try:
        # First attempt
        feed_bytes = fetch_bytes(alerts_url)
        feed_ts, parsed_entities = parse_feed(feed_bytes, url=alerts_url, route_filter=route_filter)
        count = insert_raw_events(run_id, alerts_url, parsed_entities)
        total_events += count
        feed_counts[alerts_url] = count
        successful_feeds += 1
        logger.info(f"Parsed {len(parsed_entities)} entities after route filtering from {alerts_url}: {count} inserted")
    except ValueError as e:
        # Check if it's a protobuf parse error
        if "protobuf_parse_error" in str(e):
            # Retry once
            logger.warning(f"Parse error for {alerts_url}, retrying once...")
            try:
                feed_bytes = fetch_bytes(alerts_url)
                feed_ts, parsed_entities = parse_feed(feed_bytes, url=alerts_url, route_filter=route_filter)
                count = insert_raw_events(run_id, alerts_url, parsed_entities)
                total_events += count
                feed_counts[alerts_url] = count
                successful_feeds += 1
                logger.info(f"Parsed {len(parsed_entities)} entities after route filtering from {alerts_url} after retry: {count} inserted")
            except ValueError as retry_error:
                if "protobuf_parse_error" in str(retry_error):
                    logger.warning(f"Parse error for {alerts_url} after retry, skipping feed")
                    feed_counts[alerts_url] = "error: protobuf_parse_error"
                else:
                    logger.error(f"Error processing alerts feed {alerts_url} after retry: {retry_error}")
                    feed_counts[alerts_url] = f"error: {str(retry_error)}"
            except Exception as retry_error:
                logger.error(f"Error processing alerts feed {alerts_url} after retry: {retry_error}")
                feed_counts[alerts_url] = f"error: {str(retry_error)}"
        else:
            logger.error(f"Error processing alerts feed {alerts_url}: {e}")
            feed_counts[alerts_url] = f"error: {str(e)}"
    except Exception as e:
        logger.error(f"Error processing alerts feed {alerts_url}: {e}")
        feed_counts[alerts_url] = f"error: {str(e)}"
    
    # Determine final status: failed only if ALL feeds failed
    if successful_feeds == 0:
        status = "failed"
        notes = f"No feeds processed successfully. Total events: {total_events}"
        logger.error("All feeds failed - marking run as failed")
    else:
        status = "success"
        notes = f"Total events: {total_events}, Successful feeds: {successful_feeds}"
    
    finish_run(run_id, status, notes)
    
    summary = {
        "run_id": str(run_id),
        "status": status,
        "total_events": total_events,
        "feed_counts": feed_counts
    }
    return summary

