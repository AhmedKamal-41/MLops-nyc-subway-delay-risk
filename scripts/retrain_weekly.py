#!/usr/bin/env python3
import sys
import json
import logging
import shutil
from pathlib import Path
import subprocess

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)


def main():
    project_root = Path(__file__).parent.parent
    models_dir = project_root / 'models'
    data_dir = project_root / 'data'
    
    # Backup previous model and metrics if they exist
    previous_model_path = models_dir / 'best_model.pkl'
    previous_metrics_path = models_dir / 'last_metrics.json'
    backup_model_path = models_dir / 'best_model_backup.pkl'
    backup_metrics_path = models_dir / 'last_metrics_backup.json'
    
    previous_test_f1 = None
    
    if previous_model_path.exists():
        shutil.copy2(previous_model_path, backup_model_path)
        logger.info("Backed up previous model")
    
    if previous_metrics_path.exists():
        shutil.copy2(previous_metrics_path, backup_metrics_path)
        try:
            with open(previous_metrics_path, 'r') as f:
                previous_metrics = json.load(f)
                previous_test_f1 = previous_metrics.get('test', {}).get('f1')
                logger.info(f"Previous test F1: {previous_test_f1:.4f}")
        except Exception as e:
            logger.warning(f"Could not load previous metrics: {e}")
    
    # Step 1: Rebuild dataset
    logger.info("Step 1: Rebuilding dataset...")
    try:
        result = subprocess.run(
            [sys.executable, str(project_root / 'scripts' / 'build_dataset.py')],
            cwd=project_root,
            capture_output=True,
            text=True,
            check=True
        )
        logger.info("Dataset rebuild complete")
    except subprocess.CalledProcessError as e:
        logger.error(f"Dataset rebuild failed: {e.stderr}")
        sys.exit(1)
    
    # Step 2: Retrain model
    logger.info("Step 2: Retraining model...")
    try:
        result = subprocess.run(
            [sys.executable, str(project_root / 'scripts' / 'train.py')],
            cwd=project_root,
            capture_output=True,
            text=True,
            check=True
        )
        logger.info("Model training complete")
    except subprocess.CalledProcessError as e:
        logger.error(f"Model training failed: {e.stderr}")
        # Restore backup if training failed
        if backup_model_path.exists() and previous_model_path.exists():
            shutil.copy2(backup_model_path, previous_model_path)
            logger.info("Restored previous model after training failure")
        sys.exit(1)
    
    # Step 3: Load new metrics and compare
    logger.info("Step 3: Comparing test F1 scores...")
    
    if not previous_metrics_path.exists():
        logger.warning("No metrics found after training. Keeping new model.")
        sys.exit(0)
    
    try:
        with open(previous_metrics_path, 'r') as f:
            new_metrics = json.load(f)
            new_test_f1 = new_metrics.get('test', {}).get('f1')
    except Exception as e:
        logger.error(f"Could not load new metrics: {e}")
        sys.exit(1)
    
    if previous_test_f1 is None:
        logger.warning("Previous test F1 not available. Model replaced.")
        sys.exit(0)
    
    improvement = new_test_f1 - previous_test_f1
    threshold = 0.01
    
    print("\n=== Weekly Retraining Summary ===")
    print(f"Previous test F1: {previous_test_f1:.4f}")
    print(f"New test F1:      {new_test_f1:.4f}")
    print(f"Improvement:      {improvement:+.4f}")
    print(f"Threshold:        {threshold:.4f}")
    
    if improvement >= threshold:
        logger.info(f"Test F1 improved by {improvement:.4f} (>= {threshold:.4f}). Model replaced.")
        print(f"✅ Model replaced (improvement >= threshold)")
        sys.exit(0)
    else:
        logger.info(f"Test F1 improvement {improvement:.4f} < {threshold:.4f}. Restoring previous model.")
        print(f"❌ Model NOT replaced (improvement < threshold)")
        
        # Restore previous model and metrics
        if backup_model_path.exists():
            shutil.copy2(backup_model_path, previous_model_path)
            logger.info("Restored previous model")
        if backup_metrics_path.exists():
            shutil.copy2(backup_metrics_path, previous_metrics_path)
            logger.info("Restored previous metrics")
        
        sys.exit(0)


if __name__ == '__main__':
    main()

