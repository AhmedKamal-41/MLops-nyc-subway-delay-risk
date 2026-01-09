import logging
import pandas as pd
import psycopg
from ..config import get_db_dsn

logger = logging.getLogger(__name__)


def load_facts():
    """Load facts from database into pandas DataFrame.
    
    Returns:
        DataFrame with bucket_start as datetime index, filtered to bucket_size_seconds=60
        and rows where both line_id and stop_id are not NULL.
    """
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
        ORDER BY bucket_start
    """
    
    # Use connection without dict_row for pandas DataFrame creation
    dsn = get_db_dsn()
    with psycopg.connect(dsn) as conn:
        with conn.cursor() as cur:
            cur.execute(sql)
            rows = cur.fetchall()
            
            if not rows:
                logger.warning("No facts found in database")
                return pd.DataFrame()
            
            # Get column names
            columns = [desc[0] for desc in cur.description]
            
            # Convert to DataFrame
            df = pd.DataFrame(rows, columns=columns)
    
    df['bucket_start'] = pd.to_datetime(df['bucket_start'], utc=True)
    df = df.set_index('bucket_start')
    
    logger.info(f"Loaded {len(df)} facts from database")
    return df


def build_features(df):
    """Build feature columns from facts DataFrame.
    
    Adds:
    - Current counts (already present)
    - Time features: hour_of_day, day_of_week
    - Rolling sums per (line_id, stop_id): 15m and 60m windows
    """
    df = df.copy()
    
    # Time features from bucket_start (UTC)
    df['hour_of_day'] = df.index.hour
    df['day_of_week'] = df.index.dayofweek  # Monday=0
    
    # Rolling sums per (line_id, stop_id) group
    # Use time-based rolling with bucket_start as datetime index
    grouped = df.groupby(['line_id', 'stop_id'])
    
    # 15-minute rolling windows
    df['alerts_sum_15m'] = grouped['alerts_count'].transform(
        lambda x: x.rolling('15min', closed='left').sum().fillna(0)
    )
    df['trip_updates_sum_15m'] = grouped['trip_updates_count'].transform(
        lambda x: x.rolling('15min', closed='left').sum().fillna(0)
    )
    df['vehicle_positions_sum_15m'] = grouped['vehicle_positions_count'].transform(
        lambda x: x.rolling('15min', closed='left').sum().fillna(0)
    )
    
    # 60-minute rolling windows
    df['alerts_sum_60m'] = grouped['alerts_count'].transform(
        lambda x: x.rolling('60min', closed='left').sum().fillna(0)
    )
    df['trip_updates_sum_60m'] = grouped['trip_updates_count'].transform(
        lambda x: x.rolling('60min', closed='left').sum().fillna(0)
    )
    df['vehicle_positions_sum_60m'] = grouped['vehicle_positions_count'].transform(
        lambda x: x.rolling('60min', closed='left').sum().fillna(0)
    )
    
    # Explicitly fill any remaining NaN values in numeric columns with 0
    # This handles edge cases where rolling windows might still produce NaN
    numeric_cols = df.select_dtypes(include=['int64', 'float64']).columns
    df[numeric_cols] = df[numeric_cols].fillna(0)
    
    logger.info("Built features: time features and rolling sums")
    return df


def build_label(df):
    """Build binary label: alert in next 15 minutes.
    
    For each (line_id, stop_id) group sorted by time:
    Label = 1 if there exists ANY row in (t, t+15min] with alerts_count > 0, else 0.
    
    Implementation: For each row at time t, look forward in the same group
    to see if any row in (t, t+15min] has alerts_count > 0.
    """
    df = df.copy()
    df['label'] = 0
    
    # Group by (line_id, stop_id) and process each group
    for (line_id, stop_id), group in df.groupby(['line_id', 'stop_id']):
        # Sort by time to ensure correct order
        group_sorted = group.sort_index()
        
        # For each row, check forward-looking window
        for idx, row in group_sorted.iterrows():
            # Find rows in (t, t+15min] window
            window_end = idx + pd.Timedelta(minutes=15)
            future_rows = group_sorted.loc[(group_sorted.index > idx) & (group_sorted.index <= window_end)]
            
            # Label = 1 if any future row has alerts_count > 0
            if len(future_rows) > 0 and (future_rows['alerts_count'] > 0).any():
                df.loc[idx, 'label'] = 1
    
    positive_rate = df['label'].mean()
    logger.info(f"Built labels: {df['label'].sum()} positive out of {len(df)} ({positive_rate:.2%})")
    return df

