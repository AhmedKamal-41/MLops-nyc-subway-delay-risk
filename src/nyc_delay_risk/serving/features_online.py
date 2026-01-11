import logging
import pandas as pd
from datetime import datetime, timezone
from fastapi import HTTPException
from ..db import get_conn

logger = logging.getLogger(__name__)


def get_latest_facts(line_id, stop_id):
    """Get latest bucket_start and facts for (line_id, stop_id).
    
    Args:
        line_id: Line ID
        stop_id: Stop ID
        
    Returns:
        tuple: (latest_bucket_start, latest_row_dict) or None if not found
    """
    sql = """
        SELECT 
            bucket_start,
            alerts_count,
            trip_updates_count,
            vehicle_positions_count
        FROM mta.station_minute_facts
        WHERE bucket_size_seconds = 60
        AND line_id = %s
        AND stop_id = %s
        ORDER BY bucket_start DESC
        LIMIT 1
    """
    
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(sql, (line_id, stop_id))
            row = cur.fetchone()
            
            if row is None:
                return None
            
            return row['bucket_start'], {
                'alerts_count': row['alerts_count'],
                'trip_updates_count': row['trip_updates_count'],
                'vehicle_positions_count': row['vehicle_positions_count']
            }


def compute_rolling_sums(line_id, stop_id, latest_bucket_start, window_minutes):
    """Compute rolling sum for a time window.
    
    Args:
        line_id: Line ID
        stop_id: Stop ID
        latest_bucket_start: Latest bucket timestamp
        window_minutes: Window size in minutes
        
    Returns:
        dict: Sums for alerts_count, trip_updates_count, vehicle_positions_count
    """
    window_start = latest_bucket_start - pd.Timedelta(minutes=window_minutes)
    
    sql = """
        SELECT 
            SUM(alerts_count) AS alerts_sum,
            SUM(trip_updates_count) AS trip_updates_sum,
            SUM(vehicle_positions_count) AS vehicle_positions_sum
        FROM mta.station_minute_facts
        WHERE bucket_size_seconds = 60
        AND line_id = %s
        AND stop_id = %s
        AND bucket_start > %s
        AND bucket_start <= %s
    """
    
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(sql, (line_id, stop_id, window_start, latest_bucket_start))
            row = cur.fetchone()
            
            return {
                'alerts_sum': row['alerts_sum'] or 0,
                'trip_updates_sum': row['trip_updates_sum'] or 0,
                'vehicle_positions_sum': row['vehicle_positions_sum'] or 0
            }


def compute_features(line_id, stop_id):
    """Compute features for prediction matching training feature order.
    
    Excludes alerts features when LABEL_TARGET=presence_now to prevent label leakage.
    
    Args:
        line_id: Line ID
        stop_id: Stop ID
        
    Returns:
        dict: Features dict and latest_bucket_start timestamp
        
    Raises:
        HTTPException: 404 if no data found
    """
    import os
    
    # Get latest facts
    result = get_latest_facts(line_id, stop_id)
    if result is None:
        raise HTTPException(status_code=404, detail=f"No data found for line_id={line_id}, stop_id={stop_id}")
    
    latest_bucket_start, latest_row = result
    
    # Ensure latest_bucket_start is timezone-aware
    if latest_bucket_start.tzinfo is None:
        latest_bucket_start = latest_bucket_start.replace(tzinfo=timezone.utc)
    
    # Current counts
    alerts_count = latest_row['alerts_count']
    trip_updates_count = latest_row['trip_updates_count']
    vehicle_positions_count = latest_row['vehicle_positions_count']
    
    # Rolling sums: (latest-15min, latest] and (latest-60min, latest]
    # Note: We still compute alerts sums for potential use, but exclude from features if needed
    sums_15m = compute_rolling_sums(line_id, stop_id, latest_bucket_start, 15)
    sums_60m = compute_rolling_sums(line_id, stop_id, latest_bucket_start, 60)
    
    # Time features from latest bucket_start UTC
    hour_of_day = latest_bucket_start.hour
    day_of_week = latest_bucket_start.weekday()  # Monday=0
    
    # Check if we need to exclude alerts features to prevent leakage
    label_target = os.getenv('LABEL_TARGET', 'presence_now')
    exclude_alerts = (label_target == 'presence_now')
    
    # Build features dict matching training feature order
    # Order: current counts, time features, rolling sums
    # Exclude alerts features if LABEL_TARGET=presence_now
    features = {
        'trip_updates_count': trip_updates_count,
        'vehicle_positions_count': vehicle_positions_count,
        'hour_of_day': hour_of_day,
        'day_of_week': day_of_week,
        'trip_updates_sum_15m': sums_15m['trip_updates_sum'],
        'vehicle_positions_sum_15m': sums_15m['vehicle_positions_sum'],
        'trip_updates_sum_60m': sums_60m['trip_updates_sum'],
        'vehicle_positions_sum_60m': sums_60m['vehicle_positions_sum']
    }
    
    # Only include alerts features if not excluding them
    if not exclude_alerts:
        features['alerts_count'] = alerts_count
        features['alerts_sum_15m'] = sums_15m['alerts_sum']
        features['alerts_sum_60m'] = sums_60m['alerts_sum']
    else:
        logger.debug(
            f"LABEL_TARGET=presence_now: Excluding alerts features (alerts_count, alerts_sum_15m, alerts_sum_60m) "
            f"to prevent label leakage"
        )
    
    # Validation check: ensure no alerts features slipped through
    if exclude_alerts:
        alerts_features = [key for key in features.keys() if 'alerts' in key.lower()]
        if alerts_features:
            raise ValueError(
                f"Label leakage detected in serving! LABEL_TARGET=presence_now but the following "
                f"alert-related features were included: {alerts_features}. "
                f"This would cause data leakage since the label is derived from alerts_count."
            )
    
    return features, latest_bucket_start

