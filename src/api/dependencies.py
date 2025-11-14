# src/api/dependencies.py

from typing import Generator

from fastapi import Depends
from sqlalchemy.orm import Session

from src.db.session import SessionLocal
from src.models.transformer.infer_transformer import TransformerMisinfoDetector
from src.config.settings import settings


# Global singleton-like detector, initialized in startup event (main.py)
detector_instance: TransformerMisinfoDetector | None = None


def get_db() -> Generator[Session, None, None]:
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def get_detector() -> TransformerMisinfoDetector:
    global detector_instance
    if detector_instance is None:
        # Fallback lazy init (just in case startup didn't run)
        detector_instance = TransformerMisinfoDetector(model_dir=settings.MODEL_DIR)
    return detector_instance