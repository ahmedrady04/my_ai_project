# src/db/crud.py

from typing import Optional, Dict, Any

from sqlalchemy.orm import Session

from src.db.models import PredictionLog


def create_prediction_log(
    db: Session,
    *,
    input_text: str,
    predicted_label: str,
    probabilities: Optional[Dict[str, float]],
    risk_score: Optional[float],
    model_version: Optional[str],
    source: str = "api",
) -> PredictionLog:
    db_obj = PredictionLog(
        input_text=input_text,
        predicted_label=predicted_label,
        probabilities=probabilities,
        risk_score=risk_score,
        model_version=model_version,
        source=source,
    )
    db.add(db_obj)
    db.commit()
    db.refresh(db_obj)
    return db_obj