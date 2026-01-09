import logging
import joblib
from pathlib import Path

logger = logging.getLogger(__name__)


def load_model(model_path):
    """Load model from pickle file.
    
    Args:
        model_path: Path to model file (best_model.pkl)
        
    Returns:
        Loaded model
    """
    model = joblib.load(model_path)
    logger.info(f"Loaded model from {model_path}")
    return model

