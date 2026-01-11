#!/usr/bin/env python3
import sys
import json
import logging
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

import mlflow
import mlflow.sklearn
import mlflow.lightgbm
import joblib
import numpy as np
import pandas as pd
from nyc_delay_risk.training.train import (
    load_data, prepare_features, check_class_balance, 
    train_logistic_regression, train_lightgbm, train_lightgbm_no_early_stopping,
    compute_time_series_cv_f1, check_feature_label_correlation
)
from nyc_delay_risk.training.evaluate import evaluate_model, plot_confusion_matrix, compute_baseline_metrics
from sklearn.linear_model import LogisticRegression
import lightgbm as lgb

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)


def evaluate_model_safe(model, X, y, model_type='sklearn'):
    """Evaluate model, handling single-class sets by returning None for invalid metrics.
    
    Args:
        model: Trained model
        X: Features
        y: True labels
        model_type: 'sklearn' or 'lightgbm'
        
    Returns:
        dict: Metrics with None/nan for single-class sets
    """
    unique_classes = np.unique(y)
    if len(unique_classes) < 2:
        # Single-class set: return None for all metrics
        return {
            'accuracy': None,
            'precision': None,
            'recall': None,
            'f1': None,
            'roc_auc': None
        }
    else:
        # Both classes exist: compute normally
        return evaluate_model(model, X, y, model_type=model_type)


def extract_times_from_df(df):
    """Extract bucket_start times from dataframe (index or column).
    
    Args:
        df: DataFrame with bucket_start in index or columns
        
    Returns:
        pandas Series or array of times
    """
    # Check if index is DatetimeIndex (bucket_start is set as index in build.py)
    if isinstance(df.index, pd.DatetimeIndex):
        return df.index
    # Check if bucket_start is in columns
    elif 'bucket_start' in df.columns:
        return df['bucket_start']
    # Check if index name is bucket_start (might not be DatetimeIndex but named)
    elif df.index.name == 'bucket_start':
        return df.index
    else:
        # Try to infer from index if it looks like datetime
        try:
            pd.to_datetime(df.index)
            return df.index
        except:
            raise ValueError(
                "bucket_start not found in dataframe index or columns. "
                "Expected bucket_start as DatetimeIndex or column."
            )


def main():
    # Setup paths
    project_root = Path(__file__).parent.parent
    data_dir = project_root / 'data'
    models_dir = project_root / 'models'
    models_dir.mkdir(exist_ok=True)
    
    # Load data
    logger.info("Loading data...")
    train_df, val_df, test_df = load_data(data_dir)
    
    # Prepare features
    logger.info("Preparing features...")
    X_train, y_train = prepare_features(train_df)
    
    # Feature-label correlation check (on training set only to avoid leakage)
    logger.info("Checking feature-label correlations (training set only)...")
    feature_names = X_train.columns.tolist() if isinstance(X_train, pd.DataFrame) else None
    corr_report = check_feature_label_correlation(X_train, y_train, feature_names, top_k=3, warning_threshold=0.8)
    
    print("\n=== Feature-Label Correlation Check (Training Set) ===")
    if corr_report['top_features']:
        print("Top 3 features by absolute correlation with label:")
        for idx, (feature_name, corr) in enumerate(corr_report['top_features'], 1):
            print(f"  {idx}. {feature_name}: corr={corr:.4f}")
    else:
        print("  No valid correlations computed (insufficient data or all NaN)")
    
    if corr_report['has_warning']:
        max_feature = max(corr_report['top_features'], key=lambda x: abs(x[1]))
        max_feature_name, max_corr = max_feature
        print(f"\n⚠️  WARNING: Feature '{max_feature_name}' has high correlation (|corr|={abs(max_corr):.2f}) with label.")
        print("This may indicate shortcut learning or label leakage. Consider:")
        print("  - Forecasting label (LABEL_TARGET=onset) instead of presence_now")
        print("  - Adding longer history to reduce temporal correlation")
        print("  - Reviewing feature engineering to remove proxies for alerts_count")
        logger.warning(f"High feature-label correlation detected: {max_feature_name} has |corr|={abs(max_corr):.2f}")
    print("")
    
    # Handle None val/test (cv_only or val_only_ok mode)
    if val_df is not None:
        X_val, y_val = prepare_features(val_df)
    else:
        X_val, y_val = None, None
        logger.info("Val set is None. Skipping holdout validation.")
    
    if test_df is not None:
        X_test, y_test = prepare_features(test_df)
    else:
        X_test, y_test = None, None
        logger.info("Test set is None. Skipping holdout test evaluation.")
    
    # Extract times for CV from X_train (X_train preserves index if bucket_start is index)
    # If bucket_start is not in index, try to extract from original train_df
    try:
        if isinstance(X_train.index, pd.DatetimeIndex):
            train_times = X_train.index
        elif 'bucket_start' in train_df.columns:
            train_times = train_df['bucket_start']
        else:
            train_times = extract_times_from_df(train_df)
    except Exception as e:
        logger.warning(f"Could not extract times from X_train, trying train_df: {e}")
        train_times = extract_times_from_df(train_df)
    
    # Check class balance before training (handle None val/test)
    logger.info("Checking class balance...")
    if val_df is not None and test_df is not None:
        check_class_balance(y_train, y_val, y_test)
    elif val_df is not None:
        check_class_balance(y_train, y_val, pd.Series([]))  # Empty series for test
    else:
        check_class_balance(y_train, pd.Series([]), pd.Series([]))  # Empty series for val and test
    
    # Check holdout validity
    if val_df is None or test_df is None:
        holdout_valid = False
        if val_df is None and test_df is None:
            eval_mode = "cv_only"
            logger.warning("Val and Test sets are None (cv_only mode). Using time-series CV for all evaluation.")
        elif test_df is None:
            eval_mode = "val_only_ok"
            val_classes = np.unique(y_val) if y_val is not None else []
            holdout_valid = (len(val_classes) >= 2) if y_val is not None else False
            if not holdout_valid:
                logger.warning(f"Val set has single class: {val_classes.tolist()}. Using CV for primary evaluation.")
        else:
            eval_mode = "cv_only"
    else:
        val_classes = np.unique(y_val)
        test_classes = np.unique(y_test)
        holdout_valid = (len(val_classes) >= 2) and (len(test_classes) >= 2)
        eval_mode = "holdout" if holdout_valid else "cv_primary"
        
        if not holdout_valid:
            logger.warning(
                f"Holdout validation/test sets have single class: val={val_classes.tolist()}, test={test_classes.tolist()}. "
                f"Holdout metrics will not be meaningful. Using time-series CV on training set instead."
            )
    
    # Set MLflow experiment
    mlflow.set_experiment("nyc_delay_risk")
    
    # Model selection criteria (eval_mode already determined above)
    if holdout_valid:
        best_score = -1.0  # Will use val F1
    else:
        best_score = -1.0  # Will use CV F1 mean
        # Run CV on training set to get baseline scores
        logger.info(f"Running time-series cross-validation on training set (eval_mode={eval_mode})...")
    
    best_model = None
    best_model_name = None
    last_metrics = {}
    best_cv_f1_mean = -1.0
    
    # Train Logistic Regression
    logger.info("Training Logistic Regression...")
    with mlflow.start_run(run_name="logistic_regression"):
        lr_model = train_logistic_regression(X_train, y_train)
        
        # Evaluate holdout sets (skip if None or invalid)
        if val_df is not None:
            val_metrics = evaluate_model_safe(lr_model, X_val, y_val, model_type='sklearn')
        else:
            val_metrics = None
        
        if test_df is not None:
            test_metrics = evaluate_model_safe(lr_model, X_test, y_test, model_type='sklearn')
        else:
            test_metrics = None
        
        # Run CV if holdout invalid or None
        cv_f1_mean, cv_f1_std, cv_folds_used = None, None, None
        cv_type = "timeseries"
        if not holdout_valid or val_df is None:
            logger.info("Computing time-series CV for Logistic Regression...")
            lr_model_fn = lambda: LogisticRegression(
                solver='liblinear', class_weight='balanced', max_iter=200, random_state=42
            )
            cv_f1_mean, cv_f1_std, cv_folds_used = compute_time_series_cv_f1(
                X_train, y_train, train_times, lr_model_fn, model_type='sklearn', 
                n_splits=3, min_train_pos=10, min_val_pos=5
            )
            
            # Check if fallback needed (cv_f1_mean is None means 0 folds after retries)
            if cv_f1_mean is None:
                logger.warning(
                    "Time-series CV produced 0 valid folds due to insufficient temporal diversity. "
                    "Falling back to StratifiedKFold(shuffle=True) for MVP evaluation."
                )
                from nyc_delay_risk.training.train import run_stratified_cv_fallback
                cv_f1_mean, cv_f1_std, cv_folds_used, _ = run_stratified_cv_fallback(
                    "logistic_regression", lr_model_fn, X_train, y_train, 
                    model_type='sklearn', n_splits=5, random_state=42
                )
                cv_type = "stratified_fallback"
                eval_mode = "random_cv_fallback"
                
                print("\n⚠️  Data Collection Recommendation:")
                print("To enable real time-series evaluation, collect longer history by running")
                print("ingestion continuously (e.g., python scripts/ingest_loop.py for 30-60 minutes)")
                print("or run a scheduler, then rebuild dataset.")
        
        # Compute baseline metrics for val/test (for sanity checking)
        val_baseline = None
        test_baseline = None
        if val_df is not None and y_val is not None and len(np.unique(y_val)) >= 2:
            val_baseline = compute_baseline_metrics(y_val, n_runs=20, random_state=42)
        if test_df is not None and y_test is not None and len(np.unique(y_test)) >= 2:
            test_baseline = compute_baseline_metrics(y_test, n_runs=20, random_state=42)
        
        # Log metrics to MLflow
        mlflow.log_param("eval_mode", eval_mode)
        mlflow.log_param("cv_type", cv_type)
        
        if holdout_valid and val_metrics is not None and test_metrics is not None:
            for metric, value in val_metrics.items():
                mlflow.log_metric(f"val_{metric}", value)
            for metric, value in test_metrics.items():
                mlflow.log_metric(f"test_{metric}", value)
            
            # Log baseline metrics to MLflow
            if val_baseline is not None:
                mlflow.log_metric("val_baseline_majority_f1", val_baseline['majority_class_f1'])
                mlflow.log_metric("val_baseline_random_f1_mean", val_baseline['random_f1_mean'])
                mlflow.log_metric("val_baseline_random_f1_std", val_baseline['random_f1_std'])
            if test_baseline is not None:
                mlflow.log_metric("test_baseline_majority_f1", test_baseline['majority_class_f1'])
                mlflow.log_metric("test_baseline_random_f1_mean", test_baseline['random_f1_mean'])
                mlflow.log_metric("test_baseline_random_f1_std", test_baseline['random_f1_std'])
        else:
            if val_df is None or test_df is None:
                logger.warning(f"Holdout not evaluable (val_df={val_df is not None}, test_df={test_df is not None}); using CV metrics instead.")
            else:
                logger.warning("Holdout val/test single-class; metrics not meaningful; using CV metrics instead.")
            
            # Log None/nan for invalid/missing holdout sets
            for metric in ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']:
                if val_metrics is not None:
                    mlflow.log_metric(f"val_{metric}", float('nan') if val_metrics.get(metric) is None else val_metrics[metric])
                else:
                    mlflow.log_metric(f"val_{metric}", float('nan'))
                if test_metrics is not None:
                    mlflow.log_metric(f"test_{metric}", float('nan') if test_metrics.get(metric) is None else test_metrics[metric])
                else:
                    mlflow.log_metric(f"test_{metric}", float('nan'))
            
            # Log CV metrics
            if cv_f1_mean is not None:
                mlflow.log_metric("cv_f1_mean", cv_f1_mean)
                mlflow.log_metric("cv_f1_std", cv_f1_std)
                mlflow.log_metric("cv_folds_used", cv_folds_used)
        
        mlflow.sklearn.log_model(lr_model, "model")
        
        # Model selection
        if holdout_valid and val_metrics is not None:
            score = val_metrics['f1']
            test_f1_str = f", Test F1: {test_metrics['f1']:.4f}" if test_metrics is not None and test_metrics.get('f1') is not None else ""
            
            # Print baseline metrics for comparison
            print("\n--- Logistic Regression Evaluation ---")
            if val_baseline is not None:
                print(f"Val Baseline metrics (for comparison):")
                print(f"  Majority-class F1: {val_baseline['majority_class_f1']:.4f}")
                print(f"  Random baseline F1: {val_baseline['random_f1_mean']:.4f} ± {val_baseline['random_f1_std']:.4f} (mean ± std over 20 runs)")
                print(f"  Positive rate: {val_baseline['positive_rate']:.2%}")
            if test_baseline is not None:
                print(f"Test Baseline metrics (for comparison):")
                print(f"  Majority-class F1: {test_baseline['majority_class_f1']:.4f}")
                print(f"  Random baseline F1: {test_baseline['random_f1_mean']:.4f} ± {test_baseline['random_f1_std']:.4f} (mean ± std over 20 runs)")
                print(f"  Positive rate: {test_baseline['positive_rate']:.2%}")
            print(f"Model metrics:")
            logger.info(f"Logistic Regression - Val F1: {score:.4f}{test_f1_str}")
            if test_metrics is not None and test_metrics.get('f1') is not None:
                logger.info(f"Logistic Regression - Test F1: {test_metrics['f1']:.4f}")
        else:
            if cv_f1_mean is None:
                raise ValueError(
                    "CV evaluation failed: time-series CV produced 0 folds and fallback was not attempted. "
                    "This should not happen - fallback should have been triggered."
                )
            score = cv_f1_mean
            cv_type_str = f"({cv_type})" if cv_type != "timeseries" else ""
            logger.info(
                f"Logistic Regression - CV F1: {cv_f1_mean:.4f} ± {cv_f1_std:.4f} "
                f"({cv_folds_used} folds, {cv_type_str}), Holdout not evaluable (eval_mode={eval_mode})"
            )
        
        if score > best_score:
            best_score = score
            best_model = lr_model
            best_model_name = "logistic_regression"
            last_metrics = {
                'val': val_metrics, 
                'test': test_metrics, 
                'model': 'logistic_regression',
                'cv_f1_mean': cv_f1_mean,
                'cv_f1_std': cv_f1_std,
                'cv_folds_used': cv_folds_used,
                'eval_mode': eval_mode,
                'cv_type': cv_type
            }
            best_cv_f1_mean = cv_f1_mean if cv_f1_mean is not None else best_cv_f1_mean
    
    # Train LightGBM
    logger.info("Training LightGBM...")
    with mlflow.start_run(run_name="lightgbm"):
        if holdout_valid and val_df is not None:
            lgb_model = train_lightgbm(X_train, y_train, X_val, y_val)
        else:
            # For invalid/missing holdout, train without early stopping (use fixed rounds)
            logger.info(f"Training LightGBM without early stopping (holdout invalid or None, eval_mode={eval_mode})...")
            lgb_model = train_lightgbm_no_early_stopping(X_train, y_train, num_boost_round=100)
        
        # Evaluate holdout sets (skip if None or invalid)
        if val_df is not None:
            val_metrics = evaluate_model_safe(lgb_model, X_val, y_val, model_type='lightgbm')
        else:
            val_metrics = None
        
        if test_df is not None:
            test_metrics = evaluate_model_safe(lgb_model, X_test, y_test, model_type='lightgbm')
        else:
            test_metrics = None
        
        # Run CV if holdout invalid or None
        cv_f1_mean, cv_f1_std, cv_folds_used = None, None, None
        cv_type = "timeseries"
        if not holdout_valid or val_df is None:
            logger.info("Computing time-series CV for LightGBM...")
            lgb_model_fn = lambda X_tr, y_tr: train_lightgbm_no_early_stopping(X_tr, y_tr, num_boost_round=100)
            cv_f1_mean, cv_f1_std, cv_folds_used = compute_time_series_cv_f1(
                X_train, y_train, train_times, lgb_model_fn, model_type='lightgbm', 
                n_splits=3, min_train_pos=10, min_val_pos=5
            )
            
            # Check if fallback needed (cv_f1_mean is None means 0 folds after retries)
            if cv_f1_mean is None:
                logger.warning(
                    "Time-series CV produced 0 valid folds due to insufficient temporal diversity. "
                    "Falling back to StratifiedKFold(shuffle=True) for MVP evaluation."
                )
                from nyc_delay_risk.training.train import run_stratified_cv_fallback
                cv_f1_mean, cv_f1_std, cv_folds_used, _ = run_stratified_cv_fallback(
                    "lightgbm", lgb_model_fn, X_train, y_train, 
                    model_type='lightgbm', n_splits=5, random_state=42
                )
                cv_type = "stratified_fallback"
                eval_mode = "random_cv_fallback"
                
                print("\n⚠️  Data Collection Recommendation:")
                print("To enable real time-series evaluation, collect longer history by running")
                print("ingestion continuously (e.g., python scripts/ingest_loop.py for 30-60 minutes)")
                print("or run a scheduler, then rebuild dataset.")
        
        # Compute baseline metrics for val/test (for sanity checking)
        lgb_val_baseline = None
        lgb_test_baseline = None
        if val_df is not None and y_val is not None and len(np.unique(y_val)) >= 2:
            lgb_val_baseline = compute_baseline_metrics(y_val, n_runs=20, random_state=42)
        if test_df is not None and y_test is not None and len(np.unique(y_test)) >= 2:
            lgb_test_baseline = compute_baseline_metrics(y_test, n_runs=20, random_state=42)
        
        # Log metrics to MLflow
        mlflow.log_param("eval_mode", eval_mode)
        mlflow.log_param("cv_type", cv_type)
        
        if holdout_valid and val_metrics is not None and test_metrics is not None:
            for metric, value in val_metrics.items():
                mlflow.log_metric(f"val_{metric}", value)
            for metric, value in test_metrics.items():
                mlflow.log_metric(f"test_{metric}", value)
            
            # Log baseline metrics to MLflow
            if lgb_val_baseline is not None:
                mlflow.log_metric("val_baseline_majority_f1", lgb_val_baseline['majority_class_f1'])
                mlflow.log_metric("val_baseline_random_f1_mean", lgb_val_baseline['random_f1_mean'])
                mlflow.log_metric("val_baseline_random_f1_std", lgb_val_baseline['random_f1_std'])
            if lgb_test_baseline is not None:
                mlflow.log_metric("test_baseline_majority_f1", lgb_test_baseline['majority_class_f1'])
                mlflow.log_metric("test_baseline_random_f1_mean", lgb_test_baseline['random_f1_mean'])
                mlflow.log_metric("test_baseline_random_f1_std", lgb_test_baseline['random_f1_std'])
        else:
            if val_df is None or test_df is None:
                logger.warning(f"Holdout not evaluable (val_df={val_df is not None}, test_df={test_df is not None}); using CV metrics instead.")
            else:
                logger.warning("Holdout val/test single-class; metrics not meaningful; using CV metrics instead.")
            
            # Log None/nan for invalid/missing holdout sets
            for metric in ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']:
                if val_metrics is not None:
                    mlflow.log_metric(f"val_{metric}", float('nan') if val_metrics.get(metric) is None else val_metrics[metric])
                else:
                    mlflow.log_metric(f"val_{metric}", float('nan'))
                if test_metrics is not None:
                    mlflow.log_metric(f"test_{metric}", float('nan') if test_metrics.get(metric) is None else test_metrics[metric])
                else:
                    mlflow.log_metric(f"test_{metric}", float('nan'))
            
            # Log CV metrics
            if cv_f1_mean is not None:
                mlflow.log_metric("cv_f1_mean", cv_f1_mean)
                mlflow.log_metric("cv_f1_std", cv_f1_std)
                mlflow.log_metric("cv_folds_used", cv_folds_used)
        
        mlflow.lightgbm.log_model(lgb_model, "model")
        
        # Plot confusion matrix for test set only if both classes exist and test is not None
        if test_df is not None and y_test is not None and len(np.unique(y_test)) >= 2:
            y_test_pred = (lgb_model.predict(X_test) > 0.5).astype(int)
            cm_path = models_dir / 'confusion_matrix.png'
            plot_confusion_matrix(y_test, y_test_pred, cm_path)
            mlflow.log_artifact(str(cm_path))
        else:
            if test_df is None:
                logger.warning("Skipping confusion matrix: test set is None (cv_only or val_only_ok mode)")
            else:
                logger.warning("Skipping confusion matrix: test set has only one class")
        
        # Model selection
        if holdout_valid and val_metrics is not None:
            score = val_metrics['f1']
            test_f1_str = f", Test F1: {test_metrics['f1']:.4f}" if test_metrics is not None and test_metrics.get('f1') is not None else ""
            
            # Print baseline metrics for comparison
            print("\n--- LightGBM Evaluation ---")
            if lgb_val_baseline is not None:
                print(f"Val Baseline metrics (for comparison):")
                print(f"  Majority-class F1: {lgb_val_baseline['majority_class_f1']:.4f}")
                print(f"  Random baseline F1: {lgb_val_baseline['random_f1_mean']:.4f} ± {lgb_val_baseline['random_f1_std']:.4f} (mean ± std over 20 runs)")
                print(f"  Positive rate: {lgb_val_baseline['positive_rate']:.2%}")
            if lgb_test_baseline is not None:
                print(f"Test Baseline metrics (for comparison):")
                print(f"  Majority-class F1: {lgb_test_baseline['majority_class_f1']:.4f}")
                print(f"  Random baseline F1: {lgb_test_baseline['random_f1_mean']:.4f} ± {lgb_test_baseline['random_f1_std']:.4f} (mean ± std over 20 runs)")
                print(f"  Positive rate: {lgb_test_baseline['positive_rate']:.2%}")
            print(f"Model metrics:")
            logger.info(f"LightGBM - Val F1: {score:.4f}{test_f1_str}")
            if test_metrics is not None and test_metrics.get('f1') is not None:
                logger.info(f"LightGBM - Test F1: {test_metrics['f1']:.4f}")
        else:
            if cv_f1_mean is None:
                raise ValueError(
                    "CV evaluation failed: time-series CV produced 0 folds and fallback was not attempted. "
                    "This should not happen - fallback should have been triggered."
                )
            score = cv_f1_mean
            cv_type_str = f"({cv_type})" if cv_type != "timeseries" else ""
            logger.info(
                f"LightGBM - CV F1: {cv_f1_mean:.4f} ± {cv_f1_std:.4f} "
                f"({cv_folds_used} folds, {cv_type_str}), Holdout not evaluable (eval_mode={eval_mode})"
            )
        
        if score > best_score:
            best_score = score
            best_model = lgb_model
            best_model_name = "lightgbm"
            last_metrics = {
                'val': val_metrics, 
                'test': test_metrics, 
                'model': 'lightgbm',
                'cv_f1_mean': cv_f1_mean,
                'cv_f1_std': cv_f1_std,
                'cv_folds_used': cv_folds_used,
                'eval_mode': eval_mode,
                'cv_type': cv_type
            }
            best_cv_f1_mean = cv_f1_mean if cv_f1_mean is not None else best_cv_f1_mean
    
    # Save best model
    if best_model is not None:
        best_model_path = models_dir / 'best_model.pkl'
        joblib.dump(best_model, best_model_path)
        score_str = f"CV F1: {best_cv_f1_mean:.4f}" if not holdout_valid else f"Val F1: {best_score:.4f}"
        logger.info(f"Saved best model ({best_model_name}) to {best_model_path} with {score_str}")
    
    # Save last metrics
    metrics_path = models_dir / 'last_metrics.json'
    # Convert None to null for JSON serialization
    metrics_to_save = {}
    for key, value in last_metrics.items():
        if key in ['val', 'test'] and isinstance(value, dict):
            metrics_to_save[key] = {k: (None if v is None else v) for k, v in value.items()}
        else:
            metrics_to_save[key] = value
    
    with open(metrics_path, 'w') as f:
        json.dump(metrics_to_save, f, indent=2, default=str)
    logger.info(f"Saved metrics to {metrics_path}")
    
    # Print summary
    print("\n=== Training Summary ===")
    print(f"Best model: {best_model_name}")
    if holdout_valid:
        print(f"Best val F1: {best_score:.4f}")
    else:
        print(f"Best CV F1 mean: {best_cv_f1_mean:.4f}")
        print(f"Eval mode: {eval_mode} (holdout sets had single class)")
    
    if last_metrics:
        if holdout_valid and last_metrics.get('val') is not None and last_metrics.get('test') is not None:
            print(f"\nValidation metrics:")
            for metric, value in last_metrics['val'].items():
                print(f"  {metric}: {value:.4f}" if value is not None else f"  {metric}: N/A")
            print(f"\nTest metrics:")
            for metric, value in last_metrics['test'].items():
                print(f"  {metric}: {value:.4f}" if value is not None else f"  {metric}: N/A")
        else:
            print(f"\nCV metrics:")
            cv_mean = last_metrics.get('cv_f1_mean')
            cv_std = last_metrics.get('cv_f1_std')
            folds_used = last_metrics.get('cv_folds_used')
            cv_type = last_metrics.get('cv_type', 'timeseries')
            print(f"  F1 mean: {cv_mean:.4f}" if cv_mean is not None else "  F1 mean: N/A")
            print(f"  F1 std: {cv_std:.4f}" if cv_std is not None else "  F1 std: N/A")
            print(f"  Folds used: {folds_used}" if folds_used is not None else "  Folds used: N/A")
            print(f"  CV type: {cv_type}")
            if eval_mode == "cv_only":
                print(f"\nHoldout sets were not available (cv_only mode).")
            elif eval_mode == "val_only_ok":
                print(f"\nTest set was not available (val_only_ok mode).")
            elif eval_mode == "random_cv_fallback":
                print(f"\nUsed StratifiedKFold fallback due to insufficient temporal diversity for time-series CV.")
            else:
                print(f"\nHoldout sets were single-class and not evaluable.")
    
    logger.info("Training complete")
    sys.exit(0)


if __name__ == '__main__':
    main()

