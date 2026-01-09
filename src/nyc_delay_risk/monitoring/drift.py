import logging
import numpy as np
import pandas as pd
import psycopg
from datetime import datetime, timedelta, timezone
from ..config import get_db_dsn
from ..dataset.build import build_features

logger = logging.getLogger(__name__)


def calculate_psi(actual, expected, bins=10):
    """Calculate Population Stability Index (PSI) for a feature.
    
    PSI = sum((actual% - expected%) * ln(actual% / expected%))
    
    Args:
        actual: Actual distribution (recent data)
        expected: Expected distribution (baseline)
        bins: Number of bins for discretization
        
    Returns:
        float: PSI value
    """
    # Remove NaN values
    actual = actual.dropna()
    expected = expected.dropna()
    
    if len(actual) == 0 or len(expected) == 0:
        return 0.0
    
    # Create bins based on expected distribution
    min_val = min(expected.min(), actual.min())
    max_val = max(expected.max(), actual.max())
    
    if min_val == max_val:
        return 0.0
    
    bin_edges = np.linspace(min_val, max_val, bins + 1)
    
    # Calculate percentages for each bin
    expected_counts, _ = np.histogram(expected, bins=bin_edges)
    actual_counts, _ = np.histogram(actual, bins=bin_edges)
    
    # Convert to percentages
    expected_pct = expected_counts / len(expected) if len(expected) > 0 else 0
    actual_pct = actual_counts / len(actual) if len(actual) > 0 else 0
    
    # Calculate PSI
    psi = 0.0
    for i in range(len(bin_edges) - 1):
        if expected_pct[i] > 0:
            # Add small epsilon to avoid log(0)
            actual_pct_safe = max(actual_pct[i], 1e-6)
            expected_pct_safe = max(expected_pct[i], 1e-6)
            psi += (actual_pct_safe - expected_pct_safe) * np.log(actual_pct_safe / expected_pct_safe)
    
    return float(psi)


def get_baseline_features():
    """Load facts from prior 7 days and compute features.
    
    Returns:
        DataFrame with computed features
    """
    now = datetime.now(timezone.utc)
    baseline_end = now - timedelta(hours=24)  # End 24h ago
    baseline_start = baseline_end - timedelta(days=7)  # Start 7 days before that
    
    sql = """
        SELECT 
            bucket_start,
            line_id,
            stop_id,
            alerts_count,
            trip_updates_count,
            vehicle_positions_count
        FROM mta.station_minute_facts
        WHERE bucket_size_seconds = 60
        AND NOT (line_id IS NULL AND stop_id IS NULL)
        AND bucket_start >= %s
        AND bucket_start < %s
        ORDER BY bucket_start
    """
    
    # Use connection without dict_row for pandas DataFrame creation
    dsn = get_db_dsn()
    with psycopg.connect(dsn) as conn:
        with conn.cursor() as cur:
            cur.execute(sql, (baseline_start, baseline_end))
            rows = cur.fetchall()
            
            if not rows:
                logger.warning("No baseline data found")
                return pd.DataFrame()
            
            # Get column names
            columns = [desc[0] for desc in cur.description]
            df = pd.DataFrame(rows, columns=columns)
    
    df['bucket_start'] = pd.to_datetime(df['bucket_start'], utc=True)
    df = df.set_index('bucket_start')
    
    df = build_features(df)
    
    logger.info(f"Loaded {len(df)} baseline features from {baseline_start} to {baseline_end}")
    return df


def get_recent_features():
    """Load facts from last 24 hours and compute features.
    
    Returns:
        DataFrame with computed features
    """
    now = datetime.now(timezone.utc)
    recent_start = now - timedelta(hours=24)
    
    sql = """
        SELECT 
            bucket_start,
            line_id,
            stop_id,
            alerts_count,
            trip_updates_count,
            vehicle_positions_count
        FROM mta.station_minute_facts
        WHERE bucket_size_seconds = 60
        AND NOT (line_id IS NULL AND stop_id IS NULL)
        AND bucket_start >= %s
        ORDER BY bucket_start
    """
    
    # Use connection without dict_row for pandas DataFrame creation
    dsn = get_db_dsn()
    with psycopg.connect(dsn) as conn:
        with conn.cursor() as cur:
            cur.execute(sql, (recent_start,))
            rows = cur.fetchall()
            
            if not rows:
                logger.warning("No recent data found")
                return pd.DataFrame()
            
            # Get column names
            columns = [desc[0] for desc in cur.description]
            df = pd.DataFrame(rows, columns=columns)
    
    df['bucket_start'] = pd.to_datetime(df['bucket_start'], utc=True)
    df = df.set_index('bucket_start')
    
    df = build_features(df)
    
    logger.info(f"Loaded {len(df)} recent features from {recent_start} to {now}")
    return df


def compute_drift_report():
    """Compute drift report comparing last 24h vs prior 7d baseline.
    
    Checks rolling features: alerts_sum_15m, alerts_sum_60m, trip_updates_sum_15m,
    trip_updates_sum_60m, vehicle_positions_sum_15m, vehicle_positions_sum_60m.
    
    Returns:
        dict: PSI values and drift interpretations per feature
    """
    baseline_df = get_baseline_features()
    recent_df = get_recent_features()
    
    if len(baseline_df) == 0 or len(recent_df) == 0:
        logger.error("Insufficient data for drift detection")
        return {}
    
    # Rolling features to check
    rolling_features = [
        'alerts_sum_15m',
        'alerts_sum_60m',
        'trip_updates_sum_15m',
        'trip_updates_sum_60m',
        'vehicle_positions_sum_15m',
        'vehicle_positions_sum_60m'
    ]
    
    report = {
        'baseline_period': {
            'start': str(baseline_df.index.min()),
            'end': str(baseline_df.index.max()),
            'rows': len(baseline_df)
        },
        'recent_period': {
            'start': str(recent_df.index.min()),
            'end': str(recent_df.index.max()),
            'rows': len(recent_df)
        },
        'features': {}
    }
    
    for feature in rolling_features:
        if feature not in baseline_df.columns or feature not in recent_df.columns:
            logger.warning(f"Feature {feature} not found in data")
            continue
        
        baseline_values = baseline_df[feature]
        recent_values = recent_df[feature]
        
        psi = calculate_psi(recent_values, baseline_values)
        
        # Interpret drift
        if psi < 0.1:
            interpretation = "no_change"
        elif psi < 0.25:
            interpretation = "minor_change"
        else:
            interpretation = "significant_change"
        
        report['features'][feature] = {
            'psi': float(psi),
            'interpretation': interpretation,
            'baseline_mean': float(baseline_values.mean()),
            'baseline_std': float(baseline_values.std()),
            'recent_mean': float(recent_values.mean()),
            'recent_std': float(recent_values.std())
        }
        
        logger.info(f"{feature}: PSI={psi:.4f} ({interpretation})")
    
    return report

