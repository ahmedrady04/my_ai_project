# src/db/models.py

from datetime import datetime

from sqlalchemy import (
    Column,
    Integer,
    String,
    Float,
    DateTime,
    Text,
)
from sqlalchemy.dialects.postgresql import JSONB

from src.db.session import Base


class PredictionLog(Base):
    __tablename__ = "prediction_logs"

    id = Column(Integer, primary_key=True, index=True)
    input_text = Column(Text, nullable=False)
    predicted_label = Column(String(50), nullable=False)
    probabilities = Column(JSONB, nullable=True)   # {label: prob}
    risk_score = Column(Float, nullable=True)
    model_version = Column(String(100), nullable=True)
    source = Column(String(100), nullable=True)    # e.g., "api", "rss_ingestion"
    spans = Column(JSONB, nullable=True)           # list of propaganda spans
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)