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
    X = df[feature_cols]
    y = df['label']
    
    logger.info(f"Prepared features: {len(feature_cols)} numeric columns")
    return X, y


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

