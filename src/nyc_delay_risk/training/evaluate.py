import logging
import json
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt

logger = logging.getLogger(__name__)


def evaluate_model(model, X, y, model_type='sklearn'):
    """Evaluate model and compute metrics.
    
    Args:
        model: Trained model
        X: Features
        y: True labels
        model_type: 'sklearn' or 'lightgbm'
        
    Returns:
        dict: Metrics (accuracy, precision, recall, f1, roc_auc)
    """
    if model_type == 'lightgbm':
        y_pred = (model.predict(X) > 0.5).astype(int)
        y_pred_proba = model.predict(X)
    else:
        y_pred = model.predict(X)
        y_pred_proba = model.predict_proba(X)[:, 1]
    
    metrics = {
        'accuracy': accuracy_score(y, y_pred),
        'precision': precision_score(y, y_pred, zero_division=0),
        'recall': recall_score(y, y_pred, zero_division=0),
        'f1': f1_score(y, y_pred, zero_division=0),
        'roc_auc': roc_auc_score(y, y_pred_proba) if len(np.unique(y)) > 1 else 0.0
    }
    
    return metrics


def plot_confusion_matrix(y_true, y_pred, save_path):
    """Create and save confusion matrix plot.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        save_path: Path to save PNG file
    """
    cm = confusion_matrix(y_true, y_pred)
    
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(cm, interpolation='nearest', cmap='Blues')
    ax.figure.colorbar(im, ax=ax)
    
    # Add text annotations
    thresh = cm.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(cm[i, j], 'd'),
                   ha="center", va="center",
                   color="white" if cm[i, j] > thresh else "black")
    
    ax.set(xticks=np.arange(cm.shape[1]),
           yticks=np.arange(cm.shape[0]),
           title='Confusion Matrix',
           ylabel='True Label',
           xlabel='Predicted Label')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    logger.info(f"Saved confusion matrix to {save_path}")


def compute_baseline_metrics(y_true, n_runs=20, random_state=42):
    """Compute baseline metrics for sanity checking model performance.
    
    Computes two baselines:
    1. Majority-class baseline: Always predict the most common class
    2. Random baseline: Predict with probability = positive_rate, averaged over n_runs
    
    Args:
        y_true: True labels (pandas Series, numpy array, or list)
        n_runs: Number of random runs for random baseline (default 20)
        random_state: Random seed for reproducibility (default 42)
        
    Returns:
        dict: {
            'majority_class_f1': float,
            'random_f1_mean': float,
            'random_f1_std': float,
            'positive_rate': float
        }
    """
    # Convert to numpy array
    if not isinstance(y_true, np.ndarray):
        y_true = np.asarray(y_true)
    
    if len(y_true) == 0:
        return {
            'majority_class_f1': 0.0,
            'random_f1_mean': 0.0,
            'random_f1_std': 0.0,
            'positive_rate': 0.0
        }
    
    unique_classes, counts = np.unique(y_true, return_counts=True)
    positive_rate = float(np.mean(y_true))
    
    # Majority-class baseline
    majority_class = unique_classes[np.argmax(counts)]
    y_pred_majority = np.full(len(y_true), majority_class)
    majority_class_f1 = f1_score(y_true, y_pred_majority, zero_division=0)
    
    # Random baseline: predict with probability = positive_rate
    rng = np.random.RandomState(random_state)
    random_f1_scores = []
    
    for _ in range(n_runs):
        y_pred_random = (rng.random(len(y_true)) < positive_rate).astype(int)
        fold_f1 = f1_score(y_true, y_pred_random, zero_division=0)
        random_f1_scores.append(fold_f1)
    
    random_f1_mean = np.mean(random_f1_scores)
    random_f1_std = np.std(random_f1_scores) if len(random_f1_scores) > 1 else 0.0
    
    return {
        'majority_class_f1': float(majority_class_f1),
        'random_f1_mean': float(random_f1_mean),
        'random_f1_std': float(random_f1_std),
        'positive_rate': float(positive_rate)
    }

