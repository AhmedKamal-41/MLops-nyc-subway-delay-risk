import logging
import pandas as pd
from pathlib import Path
from sklearn.linear_model import LogisticRegression
import lightgbm as lgb

logger = logging.getLogger(__name__)


def load_data(data_dir):
    """Load train/val/test parquet files.
    
    Args:
        data_dir: Path to data directory
        
    Returns:
        tuple: (train_df, val_df, test_df)
    """
    data_path = Path(data_dir)
    train_df = pd.read_parquet(data_path / 'train.parquet')
    val_df = pd.read_parquet(data_path / 'val.parquet')
    test_df = pd.read_parquet(data_path / 'test.parquet')
    
    logger.info(f"Loaded data: train={len(train_df)}, val={len(val_df)}, test={len(test_df)}")
    return train_df, val_df, test_df


def prepare_features(df):
    """Extract numeric feature columns, excluding metadata columns.
    
    Args:
        df: DataFrame with features and label
        
    Returns:
        tuple: (X, y) where X is feature matrix, y is target
    """
    exclude_cols = ['line_id', 'stop_id', 'label']
    if 'bucket_start' in df.columns:
        exclude_cols.append('bucket_start')
    
    feature_cols = [col for col in df.columns if col not in exclude_cols and df[col].dtype in ['int64', 'float64']]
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
    return X, y


def check_class_balance(y_train, y_val, y_test):
    """Check if we have at least 2 classes in each set for binary classification.
    
    Args:
        y_train: Training labels
        y_val: Validation labels  
        y_test: Test labels
        
    Raises:
        ValueError: If training set has only one class
    """
    train_classes = y_train.unique()
    val_classes = y_val.unique()
    test_classes = y_test.unique()
    
    train_counts = y_train.value_counts().to_dict()
    val_counts = y_val.value_counts().to_dict()
    test_counts = y_test.value_counts().to_dict()
    
    logger.info(f"Class distribution - Train: {train_counts}, Val: {val_counts}, Test: {test_counts}")
    
    if len(train_classes) < 2:
        raise ValueError(
            f"Training set contains only one class: {train_classes}. "
            f"Cannot train binary classifier.\n"
            f"This usually means there are no alerts in the training data window. "
            f"Possible solutions:\n"
            f"  1. Collect more data with alerts present\n"
            f"  2. Adjust the label window (currently 15 minutes forward)\n"
            f"  3. Check if alerts_count > 0 in your station_minute_facts table\n"
            f"  4. Verify data ingestion is capturing alerts correctly"
        )
    
    if len(val_classes) < 2:
        logger.warning(f"Validation set contains only one class: {val_classes}")
    
    if len(test_classes) < 2:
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

