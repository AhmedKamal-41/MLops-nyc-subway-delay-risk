import logging
import os
from pathlib import Path
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from prometheus_fastapi_instrumentator import Instrumentator

import sys
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from app.schemas import PredictRequest, PredictResponse
from nyc_delay_risk.serving.model_loader import load_model
from nyc_delay_risk.serving.features_online import compute_features
import pandas as pd
import numpy as np

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="NYC Subway Delay Risk API")

# Add Prometheus instrumentation
Instrumentator().instrument(app).expose(app)

# Global model variable (lazy loaded)
_model = None
_model_type = None


def get_model():
    """Lazy load model on first request."""
    global _model, _model_type
    
    if _model is None:
        model_path = Path(os.getenv('MODEL_PATH', '/app/models/best_model.pkl'))
        if not model_path.exists():
            raise HTTPException(status_code=500, detail=f"Model not found at {model_path}")
        
        _model = load_model(model_path)
        
        # Detect model type
        if hasattr(_model, 'predict_proba'):
            _model_type = 'sklearn'
        else:
            _model_type = 'lightgbm'
        
        logger.info(f"Model loaded: {_model_type}")
    
    return _model, _model_type


@app.get("/health")
async def health():
    """Health check endpoint."""
    return {"status": "ok"}


@app.post("/predict", response_model=PredictResponse)
async def predict(request: PredictRequest):
    """Predict delay risk for a line/stop combination."""
    try:
        # Load model
        model, model_type = get_model()
        
        # Compute features
        features_dict, as_of = compute_features(request.line_id, request.stop_id)
        
        # Convert features to DataFrame and extract numeric columns in correct order
        # This matches the training feature extraction logic
        features_df = pd.DataFrame([features_dict])
        exclude_cols = ['line_id', 'stop_id', 'label']
        if 'bucket_start' in features_df.columns:
            exclude_cols.append('bucket_start')
        
        feature_cols = [col for col in features_df.columns if col not in exclude_cols and features_df[col].dtype in ['int64', 'float64']]
        X = features_df[feature_cols].values
        
        # Make prediction
        if model_type == 'lightgbm':
            probability = float(model.predict(X)[0])
            label = int(probability > 0.5)
        else:
            probability = float(model.predict_proba(X)[0, 1])
            label = int(model.predict(X)[0])
        
        return PredictResponse(
            probability=probability,
            label=label,
            features=features_dict,
            as_of=as_of
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Prediction error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))

