import logging
import os
import pandas as pd
import psycopg
from ..config import get_db_dsn

logger = logging.getLogger(__name__)


def load_facts():
    """Load facts from database into pandas DataFrame.
    
    Returns:
        DataFrame with bucket_start as datetime index, filtered to bucket_size_seconds=60.
        Includes all rows (NaN values handled with stable grouping keys).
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
    - Rolling sums per (line_key, stop_key): 15m and 60m windows
    - Stable grouping keys: line_key and stop_key (NaN filled with 'ALL_LINES'/'ALL_STOPS')
    """
    df = df.copy()
    
    # Create stable grouping keys that never become NaN
    df['line_key'] = df['line_id'].fillna('ALL_LINES')
    df['stop_key'] = df['stop_id'].fillna('ALL_STOPS')
    # Keep original columns unchanged
    
    # Time features from bucket_start (UTC)
    df['hour_of_day'] = df.index.hour
    df['day_of_week'] = df.index.dayofweek  # Monday=0
    
    # Rolling sums per (line_key, stop_key) group
    # Use time-based rolling with bucket_start as datetime index
    grouped = df.groupby(['line_key', 'stop_key'])
    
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


def _compute_label_for_group(
    current_alert: pd.Series,
    alerts_count: pd.Series,
    horizon_minutes: int,
    label_target: str,
    include_current: int
) -> pd.Series:
    """Compute label series based on strategy.
    
    Args:
        current_alert: Boolean series (alerts_count > 0)
        alerts_count: Integer series of alert counts
        horizon_minutes: Look-ahead horizon in minutes
        label_target: Strategy ('presence', 'onset', 'increase')
        include_current: Whether to include current time (1) or not (0)
    
    Returns:
        Label series (0/1) indexed by the same index as inputs
    """
    # Compute future_any using reversed rolling trick
    alert_reversed = current_alert[::-1]
    future_any_reversed = alert_reversed.rolling(f"{horizon_minutes}min", closed="both").max()
    future_any = future_any_reversed[::-1]
    
    if label_target == "presence":
        if include_current == 1:
            label = future_any.astype(int)
        else:
            label = (future_any - current_alert).clip(lower=0).astype(int)
    
    elif label_target == "onset":
        # Predict alert start: NO alert now AND alert appears within horizon
        label = ((current_alert == 0) & (future_any == 1)).astype(int)
    
    elif label_target == "increase":
        # Predict count increase: alerts_count increases within horizon
        count_reversed = alerts_count[::-1]
        future_max_reversed = count_reversed.rolling(f"{horizon_minutes}min", closed="both").max()
        future_max = future_max_reversed[::-1]
        label = (future_max > alerts_count).astype(int)
    
    else:
        raise ValueError(f"Unknown LABEL_TARGET: {label_target}. Must be 'presence', 'onset', or 'increase'")
    
    return label.fillna(0).astype(int)


def _apply_label_build(
    df: pd.DataFrame,
    label_level: str,
    label_target: str,
    horizon_minutes: int,
    include_current: int
) -> pd.DataFrame:
    """Apply label building logic with given configuration.
    
    Returns:
        DataFrame with 'label' column added (replaces existing 'label' if present)
    """
    df = df.copy()
    
    # Drop existing 'label' column if present (for fallback retries)
    if 'label' in df.columns:
        df = df.drop(columns=['label'])
    
    # Ensure stable keys exist
    if 'line_key' not in df.columns:
        df['line_key'] = df['line_id'].fillna('ALL_LINES')
    if 'stop_key' not in df.columns:
        df['stop_key'] = df['stop_id'].fillna('ALL_STOPS')
    
    # Reset index temporarily to work with bucket_start as a column
    # (bucket_start should be the index name from load_facts/build_features)
    df = df.reset_index()
    
    # Handle presence_now specially - no forward window, no aggregation, label each row independently
    if label_target == "presence_now":
        # Label each row directly: label = 1 iff alerts_count > 0 on that specific row
        # No aggregation, no grouping, no forward window
        # LABEL_LEVEL, LABEL_HORIZON_MINUTES, and LABEL_INCLUDE_CURRENT are ignored for presence_now
        df['label'] = (df['alerts_count'] > 0).astype(int)
    else:
        # Use forward-window strategies (presence, onset, increase)
        if label_level == "line":
            # Collapse to (line_key, bucket_start) level
            df_line = df.groupby(['line_key', 'bucket_start'], as_index=False)['alerts_count'].max()
            df_line = df_line.set_index('bucket_start')
            df_line['label_line'] = 0
            
            # Process each line_key group
            for line_key, group in df_line.groupby('line_key'):
                group_sorted = group.sort_index()
                current_alert = (group_sorted['alerts_count'] > 0).astype(int)
                alerts_count_series = group_sorted['alerts_count']
                
                label_line = _compute_label_for_group(
                    current_alert, alerts_count_series, horizon_minutes, label_target, include_current
                )
                df_line.loc[label_line.index, 'label_line'] = label_line
            
            # Reset index and merge back
            df_line = df_line.reset_index()
            df = df.merge(
                df_line[['line_key', 'bucket_start', 'label_line']],
                on=['line_key', 'bucket_start'],
                how='left'
            )
            df['label'] = df['label_line'].fillna(0).astype(int)
            df = df.drop(columns=['label_line'])
            
        else:
            # LABEL_LEVEL == "line_stop"
            df_stop = df.groupby(['line_key', 'stop_key', 'bucket_start'], as_index=False)['alerts_count'].max()
            df_stop = df_stop.set_index('bucket_start')
            df_stop['label_stop'] = 0
            
            # Process each (line_key, stop_key) group
            for (line_key, stop_key), group in df_stop.groupby(['line_key', 'stop_key']):
                group_sorted = group.sort_index()
                current_alert = (group_sorted['alerts_count'] > 0).astype(int)
                alerts_count_series = group_sorted['alerts_count']
                
                label_stop = _compute_label_for_group(
                    current_alert, alerts_count_series, horizon_minutes, label_target, include_current
                )
                df_stop.loc[label_stop.index, 'label_stop'] = label_stop
            
            # Reset index and merge back
            df_stop = df_stop.reset_index()
            df = df.merge(
                df_stop[['line_key', 'stop_key', 'bucket_start', 'label_stop']],
                on=['line_key', 'stop_key', 'bucket_start'],
                how='left'
            )
            df['label'] = df['label_stop'].fillna(0).astype(int)
            df = df.drop(columns=['label_stop'])
    
    # Set bucket_start back as index
    df = df.set_index('bucket_start')
    df['label'] = df['label'].astype(int)
    
    return df


def build_label(df):
    """Build binary label based on configurable strategy.
    
    Supports four label targets:
    - presence_now: Label = 1 if alerts_count > 0 at current time bucket (MVP mode, no forward window)
    - presence: Alert present now or in horizon
    - onset: Predict alert start (NO alert now AND alert appears within H minutes)
    - increase: Predict count increase (alerts_count increases within H minutes)
    
    Includes automatic fallback if only one class is produced.
    """
    df = df.copy()
    
    # Read environment variables with defaults
    horizon_minutes = int(os.getenv('LABEL_HORIZON_MINUTES', '15'))
    label_level = os.getenv('LABEL_LEVEL', 'line')
    label_target = os.getenv('LABEL_TARGET', 'presence_now')
    include_current = int(os.getenv('LABEL_INCLUDE_CURRENT', '1'))
    
    # Validate label_target
    if label_target not in ['presence_now', 'presence', 'onset', 'increase']:
        logger.warning(f"Invalid LABEL_TARGET '{label_target}', defaulting to 'presence_now'")
        label_target = 'presence_now'
    
    # Build labels with initial configuration
    df = _apply_label_build(df, label_level, label_target, horizon_minutes, include_current)
    
    # Check for single-class problem and apply fallback if needed
    unique_labels = sorted(df['label'].unique().tolist())
    
    if unique_labels == [0] or unique_labels == [1]:
        logger.warning(
            f"Single class detected: {unique_labels}. Current config: "
            f"level={label_level}, target={label_target}, horizon={horizon_minutes}, "
            f"include_current={include_current}. Applying fallback strategies..."
        )
        
        original_config = {
            'level': label_level,
            'target': label_target,
            'horizon': horizon_minutes,
            'include_current': include_current
        }
        
        # Fallback 1: Try presence_now if not already using it (most reliable)
        if label_target != 'presence_now':
            logger.info("Fallback 1: Trying LABEL_TARGET='presence_now'...")
            df = _apply_label_build(df, label_level, 'presence_now', horizon_minutes, include_current)
            unique_labels = sorted(df['label'].unique().tolist())
            if unique_labels != [0] and unique_labels != [1]:
                label_target = 'presence_now'
                logger.info("Fallback 1 succeeded: using LABEL_TARGET='presence_now'")
            else:
                logger.info("Fallback 1 failed: still single class")
        
        # Fallback 2: Try onset strategy if still single-class
        if (unique_labels == [0] or unique_labels == [1]) and label_target != 'onset':
            logger.info("Fallback 2: Trying LABEL_TARGET='onset'...")
            df = _apply_label_build(df, label_level, 'onset', horizon_minutes, include_current)
            unique_labels = sorted(df['label'].unique().tolist())
            if unique_labels != [0] and unique_labels != [1]:
                label_target = 'onset'
                logger.info("Fallback 2 succeeded: using LABEL_TARGET='onset'")
            else:
                logger.info("Fallback 2 failed: still single class")
        
        # Fallback 3: Try line_stop with presence_now if still single-class
        if (unique_labels == [0] or unique_labels == [1]) and label_level == 'line':
            logger.info("Fallback 3: Trying LABEL_LEVEL='line_stop' with LABEL_TARGET='presence_now'...")
            df = _apply_label_build(df, 'line_stop', 'presence_now', horizon_minutes, include_current)
            unique_labels = sorted(df['label'].unique().tolist())
            if unique_labels != [0] and unique_labels != [1]:
                label_level = 'line_stop'
                label_target = 'presence_now'
                logger.info("Fallback 3 succeeded: using LABEL_LEVEL='line_stop', LABEL_TARGET='presence_now'")
            else:
                logger.info("Fallback 3 failed: still single class")
        
        # Final check
        unique_labels = sorted(df['label'].unique().tolist())
        if unique_labels == [0] or unique_labels == [1]:
            logger.error(
                f"All fallback strategies failed. Still single class: {unique_labels}. "
                f"Original config was: {original_config}. "
                f"Training will likely fail."
            )
        else:
            logger.info(
                f"Fallback succeeded. Final config: level={label_level}, target={label_target}, "
                f"horizon={horizon_minutes}, include_current={include_current}"
            )
    
    # Comprehensive label sanity check
    positive_count = df['label'].sum()
    negative_count = len(df) - positive_count
    total_count = len(df)
    positive_rate = positive_count / total_count if total_count > 0 else 0.0
    rows_alerts_now = (df['alerts_count'] > 0).sum()
    unique_label_values = sorted(df['label'].unique().tolist())
    
    # Compute mismatch counts
    labels_positive_but_no_alerts = ((df['label'] == 1) & (df['alerts_count'] == 0)).sum()
    labels_negative_but_has_alerts = ((df['label'] == 0) & (df['alerts_count'] > 0)).sum()
    
    # Print label sanity check
    print("\n=== Label Sanity Check ===")
    print(f"Total rows: {total_count}")
    print(f"Positives: {positive_count}, Negatives: {negative_count}, Positive rate: {positive_rate:.2%}")
    print(f"Rows with alerts_count > 0: {rows_alerts_now}")
    print(f"Unique label values: {unique_label_values}")
    
    if labels_positive_but_no_alerts > 0:
        print(f"⚠ Mismatch: {labels_positive_but_no_alerts} rows have label=1 but alerts_count=0")
    if labels_negative_but_has_alerts > 0:
        print(f"⚠ Mismatch: {labels_negative_but_has_alerts} rows have label=0 but alerts_count>0")
    
    # For presence_now, assert exact match
    if label_target == 'presence_now':
        if positive_count != rows_alerts_now:
            error_msg = (
                f"Label mismatch for presence_now! labels.sum()={positive_count} "
                f"but (alerts_count>0).sum()={rows_alerts_now}. "
                f"Difference: {abs(positive_count - rows_alerts_now)} rows.\n"
                f"Mismatch details:\n"
                f"  - label=1 but alerts_count=0: {labels_positive_but_no_alerts} rows\n"
                f"  - label=0 but alerts_count>0: {labels_negative_but_has_alerts} rows\n"
                f"This indicates presence_now labeling is incorrect. "
                f"Each row should be labeled based on its own alerts_count > 0."
            )
            logger.error(error_msg)
            raise ValueError(error_msg)
        else:
            logger.info(f"✓ presence_now validation passed: labels.sum()={positive_count} == (alerts_count>0).sum()={rows_alerts_now}")
    
    logger.info(f"Built labels: {positive_count} positive out of {total_count} ({positive_rate:.2%})")
    logger.info(f"Final label config: level={label_level}, target={label_target}, "
                f"horizon={horizon_minutes}, include_current={include_current}")
    
    return df

