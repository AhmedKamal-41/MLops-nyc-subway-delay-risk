from pydantic import BaseModel
from datetime import datetime
from typing import Dict


class PredictRequest(BaseModel):
    line_id: str
    stop_id: str


class PredictResponse(BaseModel):
    probability: float
    label: int
    features: Dict[str, float]
    as_of: datetime

