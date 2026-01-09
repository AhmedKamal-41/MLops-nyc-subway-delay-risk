import logging
from ..db import get_conn

logger = logging.getLogger(__name__)


def upsert_facts(bucket_size_seconds, window_minutes):
    """Upsert time-bucketed counts into mta.station_minute_facts.
    
    Args:
        bucket_size_seconds: Bucket size in seconds (60 or 300)
        window_minutes: Time window in minutes to aggregate
    """
    if bucket_size_seconds == 60:
        bucket_expr = "date_trunc('minute', event_ts)"
    elif bucket_size_seconds == 300:
        bucket_expr = "date_bin('5 minutes', event_ts, TIMESTAMPTZ '1970-01-01 00:00:00+00')"
    else:
        raise ValueError(f"Unsupported bucket_size_seconds: {bucket_size_seconds}")
    
    sql = f"""
        INSERT INTO mta.station_minute_facts
        (bucket_start, bucket_size_seconds, line_id, stop_id, 
         alerts_count, major_alerts_count, trip_updates_count, vehicle_positions_count, created_at)
        SELECT
            {bucket_expr} AS bucket_start,
            %s AS bucket_size_seconds,
            line_id,
            stop_id,
            COUNT(*) FILTER (WHERE feed_type = 'service_alerts') AS alerts_count,
            0 AS major_alerts_count,
            COUNT(*) FILTER (WHERE feed_type = 'trip_updates') AS trip_updates_count,
            COUNT(*) FILTER (WHERE feed_type = 'vehicle_positions') AS vehicle_positions_count,
            now() AS created_at
        FROM mta.raw_events
        WHERE event_ts >= now() - make_interval(mins => %s)
        GROUP BY {bucket_expr}, line_id, stop_id
        ON CONFLICT (bucket_start, bucket_size_seconds, line_id, stop_id)
        DO UPDATE SET
            alerts_count = EXCLUDED.alerts_count,
            major_alerts_count = EXCLUDED.major_alerts_count,
            trip_updates_count = EXCLUDED.trip_updates_count,
            vehicle_positions_count = EXCLUDED.vehicle_positions_count,
            created_at = now()
    """
    
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(sql, (bucket_size_seconds, window_minutes))
            conn.commit()
            rows_affected = cur.rowcount
            logger.info(f"Upserted facts for bucket_size={bucket_size_seconds}s, window={window_minutes}m: {rows_affected} rows")

