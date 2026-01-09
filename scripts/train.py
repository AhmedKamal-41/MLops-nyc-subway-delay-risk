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
from nyc_delay_risk.training.train import load_data, prepare_features, check_class_balance, train_logistic_regression, train_lightgbm
from nyc_delay_risk.training.evaluate import evaluate_model, plot_confusion_matrix

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)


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
    X_val, y_val = prepare_features(val_df)
    X_test, y_test = prepare_features(test_df)
    
    # Check class balance before training
    logger.info("Checking class balance...")
    check_class_balance(y_train, y_val, y_test)
    
    # Set MLflow experiment
    mlflow.set_experiment("nyc_delay_risk")
    
    best_val_f1 = -1.0
    best_model = None
    best_model_name = None
    last_metrics = {}
    
    # Train Logistic Regression
    logger.info("Training Logistic Regression...")
    with mlflow.start_run(run_name="logistic_regression"):
        lr_model = train_logistic_regression(X_train, y_train)
        
        # Evaluate
        val_metrics = evaluate_model(lr_model, X_val, y_val, model_type='sklearn')
        test_metrics = evaluate_model(lr_model, X_test, y_test, model_type='sklearn')
        
        # Log metrics
        for metric, value in val_metrics.items():
            mlflow.log_metric(f"val_{metric}", value)
        for metric, value in test_metrics.items():
            mlflow.log_metric(f"test_{metric}", value)
        
        mlflow.sklearn.log_model(lr_model, "model")
        
        # Check if best
        if val_metrics['f1'] > best_val_f1:
            best_val_f1 = val_metrics['f1']
            best_model = lr_model
            best_model_name = "logistic_regression"
            last_metrics = {'val': val_metrics, 'test': test_metrics, 'model': 'logistic_regression'}
        
        logger.info(f"Logistic Regression - Val F1: {val_metrics['f1']:.4f}, Test F1: {test_metrics['f1']:.4f}")
    
    # Train LightGBM
    logger.info("Training LightGBM...")
    with mlflow.start_run(run_name="lightgbm"):
        lgb_model = train_lightgbm(X_train, y_train, X_val, y_val)
        
        # Evaluate
        val_metrics = evaluate_model(lgb_model, X_val, y_val, model_type='lightgbm')
        test_metrics = evaluate_model(lgb_model, X_test, y_test, model_type='lightgbm')
        
        # Log metrics
        for metric, value in val_metrics.items():
            mlflow.log_metric(f"val_{metric}", value)
        for metric, value in test_metrics.items():
            mlflow.log_metric(f"test_{metric}", value)
        
        mlflow.lightgbm.log_model(lgb_model, "model")
        
        # Plot confusion matrix for test set
        y_test_pred = (lgb_model.predict(X_test) > 0.5).astype(int)
        cm_path = models_dir / 'confusion_matrix.png'
        plot_confusion_matrix(y_test, y_test_pred, cm_path)
        mlflow.log_artifact(str(cm_path))
        
        # Check if best
        if val_metrics['f1'] > best_val_f1:
            best_val_f1 = val_metrics['f1']
            best_model = lgb_model
            best_model_name = "lightgbm"
            last_metrics = {'val': val_metrics, 'test': test_metrics, 'model': 'lightgbm'}
        
        logger.info(f"LightGBM - Val F1: {val_metrics['f1']:.4f}, Test F1: {test_metrics['f1']:.4f}")
    
    # Save best model
    if best_model is not None:
        best_model_path = models_dir / 'best_model.pkl'
        joblib.dump(best_model, best_model_path)
        logger.info(f"Saved best model ({best_model_name}) to {best_model_path} with val F1: {best_val_f1:.4f}")
    
    # Save last metrics
    metrics_path = models_dir / 'last_metrics.json'
    with open(metrics_path, 'w') as f:
        json.dump(last_metrics, f, indent=2)
    logger.info(f"Saved metrics to {metrics_path}")
    
    # Print summary
    print("\n=== Training Summary ===")
    print(f"Best model: {best_model_name}")
    print(f"Best val F1: {best_val_f1:.4f}")
    if last_metrics:
        print(f"\nValidation metrics:")
        for metric, value in last_metrics['val'].items():
            print(f"  {metric}: {value:.4f}")
        print(f"\nTest metrics:")
        for metric, value in last_metrics['test'].items():
            print(f"  {metric}: {value:.4f}")
    
    logger.info("Training complete")
    sys.exit(0)


if __name__ == '__main__':
    main()

