# src/api/schemas.py

from typing import Dict, List, Optional

from pydantic import BaseModel, Field


# ---------- Request Schemas ----------

class PredictRequest(BaseModel):
    text: str = Field(..., description="Arabic news content to analyze.")


class BatchPredictRequest(BaseModel):
    texts: List[str] = Field(..., description="List of Arabic texts to analyze.")


class AnalyzeArticleRequest(BaseModel):
    title: Optional[str] = None
    content: str = Field(..., description="Full Arabic article content.")
    source: Optional[str] = None
    url: Optional[str] = None


# ---------- Response Schemas ----------

class PredictionResult(BaseModel):
    label: str
    probabilities: Dict[str, float]
    risk_score: float
    model_version: Optional[str] = None
    text: Optional[str] = None  # echo text (optional)


class BatchPredictionResult(BaseModel):
    results: List[PredictionResult]


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_name: Optional[str] = None