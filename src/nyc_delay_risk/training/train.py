import logging
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import TimeSeriesSplit, StratifiedKFold
from sklearn.metrics import f1_score
import lightgbm as lgb

logger = logging.getLogger(__name__)


def load_data(data_dir):
    """Load train/val/test parquet files.
    
    Handles missing val/test files (returns None) for cv_only or val_only_ok modes.
    
    Args:
        data_dir: Path to data directory
        
    Returns:
        tuple: (train_df, val_df, test_df) where val_df/test_df may be None
    """
    data_path = Path(data_dir)
    train_df = pd.read_parquet(data_path / 'train.parquet')
    
    val_path = data_path / 'val.parquet'
    if val_path.exists():
        try:
            val_df = pd.read_parquet(val_path)
            if len(val_df) == 0:
                logger.warning("Val parquet file exists but is empty. Treating as None.")
                val_df = None
        except Exception as e:
            logger.warning(f"Could not load val.parquet: {e}. Treating as None.")
            val_df = None
    else:
        logger.warning("Val parquet file not found. Treating as None (cv_only or val_only_ok mode).")
        val_df = None
    
    test_path = data_path / 'test.parquet'
    if test_path.exists():
        try:
            test_df = pd.read_parquet(test_path)
            if len(test_df) == 0:
                logger.warning("Test parquet file exists but is empty. Treating as None.")
                test_df = None
        except Exception as e:
            logger.warning(f"Could not load test.parquet: {e}. Treating as None.")
            test_df = None
    else:
        logger.warning("Test parquet file not found. Treating as None (cv_only or val_only_ok mode).")
        test_df = None
    
    val_str = f"val={len(val_df)}" if val_df is not None else "val=None"
    test_str = f"test={len(test_df)}" if test_df is not None else "test=None"
    logger.info(f"Loaded data: train={len(train_df)}, {val_str}, {test_str}")
    return train_df, val_df, test_df


def prepare_features(df):
    """Extract numeric feature columns, excluding metadata columns and preventing label leakage.
    
    When LABEL_TARGET=presence_now, excludes all columns containing "alerts" (case-insensitive)
    to prevent label leakage since the label is derived from alerts_count.
    
    Args:
        df: DataFrame with features and label
        
    Returns:
        tuple: (X, y) where X is feature matrix, y is target
    """
    import os
    
    exclude_cols = ['line_id', 'stop_id', 'label']
    if 'bucket_start' in df.columns:
        exclude_cols.append('bucket_start')
    
    # Get initial feature columns (numeric only)
    feature_cols = [col for col in df.columns if col not in exclude_cols and df[col].dtype in ['int64', 'float64']]
    
    # Check if we need to exclude alerts features to prevent leakage
    label_target = os.getenv('LABEL_TARGET', 'presence_now')
    if label_target == 'presence_now':
        # Exclude any column containing "alerts" (case-insensitive) to prevent leakage
        original_count = len(feature_cols)
        feature_cols = [col for col in feature_cols if 'alerts' not in col.lower()]
        excluded_count = original_count - len(feature_cols)
        if excluded_count > 0:
            logger.info(
                f"LABEL_TARGET=presence_now: Excluded {excluded_count} alert-related features "
                f"to prevent label leakage (label is derived from alerts_count)"
            )
    
    # Validation check: ensure no alerts features slipped through
    if label_target == 'presence_now':
        alerts_features = [col for col in feature_cols if 'alerts' in col.lower()]
        if alerts_features:
            raise ValueError(
                f"Label leakage detected! LABEL_TARGET=presence_now but the following "
                f"alert-related features were not excluded: {alerts_features}. "
                f"This would cause data leakage since the label is derived from alerts_count."
            )
    
    X = df[feature_cols].copy()
    y = df['label'].copy()
    
    # Check for and handle NaN values
    nan_count = X.isna().sum().sum()
    if nan_count > 0:
        logger.warning(f"Found {nan_count} NaN values in features. Filling with 0.")
        X = X.fillna(0)
    
    # Ensure all numeric columns are properly converted and have no NaN
    for col in feature_cols:
        X[col] = pd.to_numeric(X[col], errors='coerce').fillna(0)
    
    logger.info(f"Prepared features: {len(feature_cols)} numeric columns")
    logger.info(f"Feature columns: {sorted(feature_cols)}")
    return X, y


def check_class_balance(y_train, y_val, y_test):
    """Check if we have at least 2 classes in each set for binary classification.
    
    Handles None or empty series for y_val/y_test (cv_only or val_only_ok modes).
    
    Args:
        y_train: Training labels
        y_val: Validation labels (may be None or empty Series)
        y_test: Test labels (may be None or empty Series)
        
    Raises:
        ValueError: If training set has only one class
    """
    train_classes = y_train.unique() if len(y_train) > 0 else []
    
    if y_val is not None and len(y_val) > 0:
        val_classes = y_val.unique()
        val_counts = y_val.value_counts().to_dict()
    else:
        val_classes = []
        val_counts = {}
    
    if y_test is not None and len(y_test) > 0:
        test_classes = y_test.unique()
        test_counts = y_test.value_counts().to_dict()
    else:
        test_classes = []
        test_counts = {}
    
    train_counts = y_train.value_counts().to_dict() if len(y_train) > 0 else {}
    
    logger.info(f"Class distribution - Train: {train_counts}, Val: {val_counts}, Test: {test_counts}")
    
    if len(train_classes) < 2:
        import os
        label_target = os.getenv('LABEL_TARGET', 'presence_now')
        window_minutes = os.getenv('WINDOW_MINUTES', '120')
        raise ValueError(
            f"Training set contains only one class: {train_classes}. "
            f"Cannot train binary classifier.\n"
            f"\n"
            f"Current configuration: LABEL_TARGET={label_target}, WINDOW_MINUTES={window_minutes}\n"
            f"\n"
            f"RECOMMENDED SOLUTIONS:\n"
            f"  1. Use MVP mode (always works with short windows):\n"
            f"     Set LABEL_TARGET=presence_now in your .env file\n"
            f"     This labels based on current alerts_count > 0 (no forward window)\n"
            f"\n"
            f"  2. Use forecast mode (requires >= 1 day of data):\n"
            f"     Set WINDOW_MINUTES=1440 (or 4320 for 3 days)\n"
            f"     Set LABEL_TARGET=onset\n"
            f"     This predicts alert starts but needs longer windows to see transitions\n"
            f"\n"
            f"Additional checks:\n"
            f"  - Verify alerts_count > 0 exists in station_minute_facts table\n"
            f"  - Check data ingestion is capturing alerts correctly\n"
            f"  - See docs/labeling.md for detailed explanation"
        )
    
    if y_val is None or len(y_val) == 0:
        logger.warning("Validation set is None or empty (cv_only or val_only_ok mode)")
    elif len(val_classes) < 2:
        logger.warning(f"Validation set contains only one class: {val_classes}")
    
    if y_test is None or len(y_test) == 0:
        logger.warning("Test set is None or empty (cv_only or val_only_ok mode)")
    elif len(test_classes) < 2:
        logger.warning(f"Test set contains only one class: {test_classes}")


def train_logistic_regression(X_train, y_train):
    """Train Logistic Regression model.
    
    Args:
        X_train: Training features
        y_train: Training labels
        
    Returns:
        Trained LogisticRegression model
    """
    model = LogisticRegression(solver='liblinear', class_weight='balanced', max_iter=200, random_state=42)
    model.fit(X_train, y_train)
    logger.info("Trained Logistic Regression")
    return model


def train_lightgbm(X_train, y_train, X_val, y_val):
    """Train LightGBM model with early stopping.
    
    Args:
        X_train: Training features
        y_train: Training labels
        X_val: Validation features
        y_val: Validation labels
        
    Returns:
        Trained LightGBM model
    """
    train_data = lgb.Dataset(X_train, label=y_train)
    val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)
    
    params = {
        'objective': 'binary',
        'metric': 'binary_logloss',
        'boosting_type': 'gbdt',
        'num_leaves': 31,
        'learning_rate': 0.05,
        'feature_fraction': 0.9,
        'bagging_fraction': 0.8,
        'bagging_freq': 5,
        'verbose': -1
    }
    
    model = lgb.train(
        params,
        train_data,
        valid_sets=[val_data],
        num_boost_round=1000,
        callbacks=[lgb.early_stopping(stopping_rounds=50), lgb.log_evaluation(period=0)]
    )
    
    logger.info("Trained LightGBM")
    return model


def _run_time_series_cv_single_attempt(X_sorted, y_sorted, model_fn, model_type, n_splits, min_train_pos, min_val_pos):
    """Helper function to run a single time-series CV attempt with given parameters.
    
    Args:
        X_sorted: Sorted feature matrix (by time)
        y_sorted: Sorted target labels (by time)
        model_fn: Model factory function
        model_type: 'sklearn' or 'lightgbm'
        n_splits: Number of CV splits
        min_train_pos: Minimum positive samples in training fold
        min_val_pos: Minimum positive samples in validation fold
        
    Returns:
        tuple: (f1_scores, folds_used) where f1_scores is list of F1 scores
    """
    tscv = TimeSeriesSplit(n_splits=n_splits)
    f1_scores = []
    folds_used = 0
    
    for fold_idx, (train_idx, val_idx) in enumerate(tscv.split(X_sorted)):
        X_train_fold = X_sorted[train_idx]
        y_train_fold = y_sorted[train_idx]
        X_val_fold = X_sorted[val_idx]
        y_val_fold = y_sorted[val_idx]
        
        # Check training fold requirements: both classes AND minimum positives
        train_unique = np.unique(y_train_fold)
        train_pos = int(y_train_fold.sum())
        
        if len(train_unique) < 2:
            logger.warning(
                f"CV fold {fold_idx + 1}/{n_splits} skipped: training set has only one class {train_unique.tolist()}"
            )
            continue
        
        if train_pos < min_train_pos:
            logger.warning(
                f"CV fold {fold_idx + 1}/{n_splits} skipped: training set has only {train_pos} positives "
                f"(required >= {min_train_pos})"
            )
            continue
        
        # Check validation fold requirements: both classes AND minimum positives
        val_unique = np.unique(y_val_fold)
        val_pos = int(y_val_fold.sum())
        
        if len(val_unique) < 2:
            logger.warning(
                f"CV fold {fold_idx + 1}/{n_splits} skipped: validation set has only one class {val_unique.tolist()}"
            )
            continue
        
        if val_pos < min_val_pos:
            logger.warning(
                f"CV fold {fold_idx + 1}/{n_splits} skipped: validation set has only {val_pos} positives "
                f"(required >= {min_val_pos})"
            )
            continue
        
        # Train model on this fold
        if model_type == 'lightgbm':
            # For LightGBM, model_fn should be a callable that takes (X_train, y_train) and returns fitted model
            model = model_fn(X_train_fold, y_train_fold)
            y_pred_fold = (model.predict(X_val_fold) > 0.5).astype(int)
        else:
            # For sklearn, model_fn() returns unfitted model, then we fit it
            model = model_fn()
            model.fit(X_train_fold, y_train_fold)
            y_pred_fold = model.predict(X_val_fold)
        
        fold_f1 = f1_score(y_val_fold, y_pred_fold, average='binary', zero_division=0)
        f1_scores.append(fold_f1)
        folds_used += 1
        logger.info(
            f"CV fold {fold_idx + 1}/{n_splits}: F1={fold_f1:.4f} "
            f"(train_pos={train_pos}, val_pos={val_pos})"
        )
    
    return f1_scores, folds_used


def compute_time_series_cv_f1(X, y, times, model_fn, model_type='sklearn', n_splits=3, 
                               min_train_pos=10, min_val_pos=5, adaptive=True):
    """Compute F1 score using time-series cross-validation with adaptive retries.
    
    Sorts data by times (bucket_start) ascending, then applies TimeSeriesSplit.
    Skips folds where training or validation set don't have both classes AND minimum positives.
    If adaptive=True (default), tries relaxed parameters before giving up.
    
    Args:
        X: Feature matrix (pandas DataFrame or numpy array)
        y: Target labels (pandas Series or numpy array)
        times: Time values for sorting (pandas Series, array, or column name)
        model_fn: For sklearn: callable() -> unfitted model. For lightgbm: callable(X_train, y_train) -> fitted model
        model_type: 'sklearn' or 'lightgbm' (determines how model_fn is used)
        n_splits: Number of CV splits (default 3, reduced from 5 for short windows)
        min_train_pos: Minimum positive samples required in training fold (default 10)
        min_val_pos: Minimum positive samples required in validation fold (default 5)
        adaptive: If True, try relaxed parameters before giving up (default True)
        
    Returns:
        tuple: (mean_f1, std_f1, folds_used) where folds_used is count of valid folds.
               Returns (None, None, 0) if all retries fail (signals fallback needed).
    """
    # Convert to numpy arrays for indexing
    X_is_df = isinstance(X, pd.DataFrame)
    if X_is_df:
        X_values = X.values
    else:
        X_values = np.asarray(X)
    
    if isinstance(y, pd.Series):
        y_values = y.values
    else:
        y_values = np.asarray(y)
    
    # Sort by times (ascending)
    if isinstance(times, (pd.Series, pd.Index)):
        times_arr = times.values
    elif isinstance(times, str):
        # If times is a column name, this shouldn't happen if X is already prepared
        raise ValueError("times must be array-like, not a string column name")
    else:
        times_arr = np.asarray(times)
    
    sort_indices = np.argsort(times_arr)
    X_sorted = X_values[sort_indices]
    y_sorted = y_values[sort_indices]
    
    # Try original parameters first
    logger.info(
        f"Running time-series CV with {n_splits} splits, "
        f"min_train_pos={min_train_pos}, min_val_pos={min_val_pos}"
    )
    f1_scores, folds_used = _run_time_series_cv_single_attempt(
        X_sorted, y_sorted, model_fn, model_type, n_splits, min_train_pos, min_val_pos
    )
    
    # If successful, return immediately
    if folds_used > 0:
        mean_f1 = np.mean(f1_scores)
        std_f1 = np.std(f1_scores) if len(f1_scores) > 1 else 0.0
        
        if folds_used < 2:
            logger.warning(
                f"WARNING: Only {folds_used} valid fold(s) out of {n_splits}. "
                f"CV metrics may be unreliable. Consider increasing WINDOW_MINUTES or adjusting min_train_pos/min_val_pos."
            )
        
        logger.info(
            f"Time-series CV completed: {folds_used}/{n_splits} valid folds, "
            f"mean F1={mean_f1:.4f} ± {std_f1:.4f}"
        )
        return mean_f1, std_f1, folds_used
    
    # If 0 folds and adaptive=True, try relaxed parameters
    if adaptive and folds_used == 0:
        logger.warning(
            f"Time-series CV with original parameters produced 0 valid folds. "
            f"Trying adaptive retries with relaxed parameters..."
        )
        
        # Retry 1: n_splits=2 (bigger folds), keep min_train_pos=10, min_val_pos=5
        retry1_n_splits = 2
        retry1_min_train_pos = min_train_pos
        retry1_min_val_pos = min_val_pos
        
        logger.info(
            f"Adaptive retry 1: n_splits={retry1_n_splits}, "
            f"min_train_pos={retry1_min_train_pos}, min_val_pos={retry1_min_val_pos}"
        )
        f1_scores, folds_used = _run_time_series_cv_single_attempt(
            X_sorted, y_sorted, model_fn, model_type, retry1_n_splits, 
            retry1_min_train_pos, retry1_min_val_pos
        )
        
        if folds_used > 0:
            mean_f1 = np.mean(f1_scores)
            std_f1 = np.std(f1_scores) if len(f1_scores) > 1 else 0.0
            logger.info(
                f"Time-series CV (adaptive retry 1) completed: {folds_used}/{retry1_n_splits} valid folds, "
                f"mean F1={mean_f1:.4f} ± {std_f1:.4f}"
            )
            return mean_f1, std_f1, folds_used
        
        # Retry 2: n_splits=2, relaxed min_train_pos and min_val_pos=1
        retry2_n_splits = 2
        retry2_min_train_pos = max(5, min_train_pos // 2)
        retry2_min_val_pos = 1
        
        logger.info(
            f"Adaptive retry 2: n_splits={retry2_n_splits}, "
            f"min_train_pos={retry2_min_train_pos}, min_val_pos={retry2_min_val_pos}"
        )
        f1_scores, folds_used = _run_time_series_cv_single_attempt(
            X_sorted, y_sorted, model_fn, model_type, retry2_n_splits, 
            retry2_min_train_pos, retry2_min_val_pos
        )
        
        if folds_used > 0:
            mean_f1 = np.mean(f1_scores)
            std_f1 = np.std(f1_scores) if len(f1_scores) > 1 else 0.0
            logger.info(
                f"Time-series CV (adaptive retry 2) completed: {folds_used}/{retry2_n_splits} valid folds, "
                f"mean F1={mean_f1:.4f} ± {std_f1:.4f}"
            )
            return mean_f1, std_f1, folds_used
    
    # All attempts failed
    import os
    window_minutes = os.getenv('WINDOW_MINUTES', '120')
    logger.warning(
        f"Time-series CV failed: 0 valid folds after all retries. "
        f"All folds failed to meet requirements (both classes AND minimum positives).\n"
        f"This indicates insufficient class diversity over time in the training set.\n"
        f"Fallback to StratifiedKFold should be used for MVP evaluation.\n"
        f"RECOMMENDATIONS:\n"
        f"  - Increase WINDOW_MINUTES (currently {window_minutes}) to capture more temporal variation\n"
        f"  - Verify data ingestion is capturing alerts correctly\n"
        f"  - Check label distribution across time buckets\n"
        f"  - Consider using LABEL_TARGET=presence_now for MVP mode"
    )
    return None, None, 0


def train_lightgbm_no_early_stopping(X_train, y_train, num_boost_round=100):
    """Train LightGBM model without early stopping (for CV).
    
    Args:
        X_train: Training features
        y_train: Training labels
        num_boost_round: Fixed number of boosting rounds (default 100)
        
    Returns:
        Trained LightGBM model
    """
    train_data = lgb.Dataset(X_train, label=y_train)
    
    params = {
        'objective': 'binary',
        'metric': 'binary_logloss',
        'boosting_type': 'gbdt',
        'num_leaves': 31,
        'learning_rate': 0.05,
        'feature_fraction': 0.9,
        'bagging_fraction': 0.8,
        'bagging_freq': 5,
        'verbose': -1
    }
    
    model = lgb.train(
        params,
        train_data,
        num_boost_round=num_boost_round,
        callbacks=[lgb.log_evaluation(period=0)]
    )
    
    return model


def run_stratified_cv_fallback(model_name, estimator, X, y, model_type='sklearn', n_splits=5, random_state=42):
    """Run StratifiedKFold CV as fallback when time-series CV fails.
    
    Uses shuffled stratified K-fold cross-validation, which is suitable for MVP/demo
    evaluation when temporal diversity is insufficient for time-series CV.
    
    Args:
        model_name: Name of the model (for logging)
        estimator: For sklearn: callable() -> unfitted model. For lightgbm: callable(X_train, y_train) -> fitted model
        X: Feature matrix (pandas DataFrame or numpy array)
        y: Target labels (pandas Series or numpy array)
        model_type: 'sklearn' or 'lightgbm' (determines how estimator is used)
        n_splits: Number of CV splits (default 5)
        random_state: Random state for shuffling (default 42)
        
    Returns:
        tuple: (mean_f1, std_f1, folds_used, per_fold_scores) where per_fold_scores is list of F1 scores
    """
    # Convert to numpy arrays
    X_is_df = isinstance(X, pd.DataFrame)
    if X_is_df:
        X_values = X.values
    else:
        X_values = np.asarray(X)
    
    if isinstance(y, pd.Series):
        y_values = y.values
    else:
        y_values = np.asarray(y)
    
    # Check that we have both classes
    unique_classes = np.unique(y_values)
    if len(unique_classes) < 2:
        logger.error(
            f"StratifiedKFold fallback failed: data has only one class {unique_classes.tolist()}. "
            f"Cannot perform stratified CV."
        )
        return 0.0, 0.0, 0, []
    
    # Use StratifiedKFold with shuffling
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    f1_scores = []
    folds_used = 0
    
    logger.info(
        f"Running StratifiedKFold CV fallback for {model_name} with {n_splits} splits "
        f"(shuffle=True, random_state={random_state})"
    )
    
    for fold_idx, (train_idx, val_idx) in enumerate(skf.split(X_values, y_values)):
        X_train_fold = X_values[train_idx]
        y_train_fold = y_values[train_idx]
        X_val_fold = X_values[val_idx]
        y_val_fold = y_values[val_idx]
        
        # Train model on this fold
        if model_type == 'lightgbm':
            # For LightGBM, estimator should be a callable that takes (X_train, y_train) and returns fitted model
            model = estimator(X_train_fold, y_train_fold)
            y_pred_fold = (model.predict(X_val_fold) > 0.5).astype(int)
        else:
            # For sklearn, estimator() returns unfitted model, then we fit it
            model = estimator()
            model.fit(X_train_fold, y_train_fold)
            y_pred_fold = model.predict(X_val_fold)
        
        fold_f1 = f1_score(y_val_fold, y_pred_fold, average='binary', zero_division=0)
        f1_scores.append(fold_f1)
        folds_used += 1
        
        train_pos = int(y_train_fold.sum())
        val_pos = int(y_val_fold.sum())
        logger.info(
            f"StratifiedKFold fold {fold_idx + 1}/{n_splits}: F1={fold_f1:.4f} "
            f"(train_pos={train_pos}, val_pos={val_pos})"
        )
    
    if folds_used == 0:
        logger.error(f"StratifiedKFold CV fallback failed: 0 valid folds for {model_name}")
        return 0.0, 0.0, 0, []
    
    mean_f1 = np.mean(f1_scores)
    std_f1 = np.std(f1_scores) if len(f1_scores) > 1 else 0.0
    
    logger.info(
        f"StratifiedKFold CV fallback completed for {model_name}: {folds_used}/{n_splits} folds, "
        f"mean F1={mean_f1:.4f} ± {std_f1:.4f}"
    )
    
    return mean_f1, std_f1, folds_used, f1_scores


def check_feature_label_correlation(X_train, y_train, feature_names, top_k=3, warning_threshold=0.8):
    """Check correlation between features and label to detect shortcut learning or label leakage.
    
    Computes Pearson correlation between each feature and label on training set only.
    Returns top-k features by absolute correlation and warns if any correlation exceeds threshold.
    
    Args:
        X_train: Training features (pandas DataFrame or numpy array)
        y_train: Training labels (pandas Series or numpy array)
        feature_names: List of feature names (required if X_train is numpy array)
        top_k: Number of top features to return (default 3)
        warning_threshold: Absolute correlation threshold for warning (default 0.8)
        
    Returns:
        dict: {
            'top_features': [(name, corr), ...],  # List of (feature_name, correlation) tuples
            'has_warning': bool,  # True if any abs(corr) > warning_threshold
            'max_corr': float  # Maximum absolute correlation
        }
    """
    # Convert to numpy arrays if needed
    if isinstance(X_train, pd.DataFrame):
        X_values = X_train.values
        if feature_names is None:
            feature_names = X_train.columns.tolist()
    else:
        X_values = np.asarray(X_train)
        if feature_names is None:
            feature_names = [f'feature_{i}' for i in range(X_values.shape[1])]
    
    if isinstance(y_train, pd.Series):
        y_values = y_train.values
    else:
        y_values = np.asarray(y_train)
    
    # Compute correlations
    correlations = []
    for i, feature_name in enumerate(feature_names):
        feature_values = X_values[:, i]
        # Handle NaN values (skip if too many NaN)
        valid_mask = ~(np.isnan(feature_values) | np.isnan(y_values))
        if np.sum(valid_mask) < 10:  # Need at least 10 valid pairs
            continue
        
        feature_clean = feature_values[valid_mask]
        y_clean = y_values[valid_mask]
        
        # Compute Pearson correlation
        corr = np.corrcoef(feature_clean, y_clean)[0, 1]
        if np.isnan(corr):
            continue
        
        correlations.append((feature_name, float(corr)))
    
    # Sort by absolute correlation (descending)
    correlations.sort(key=lambda x: abs(x[1]), reverse=True)
    
    # Get top-k
    top_features = correlations[:top_k]
    
    # Check for warnings
    max_corr = max([abs(corr) for _, corr in correlations]) if correlations else 0.0
    has_warning = max_corr > warning_threshold
    
    return {
        'top_features': top_features,
        'has_warning': has_warning,
        'max_corr': float(max_corr)
    }

