# src/api/dependencies.py

from typing import Generator, Optional

from fastapi import Depends
from sqlalchemy.orm import Session

from src.db.session import SessionLocal
from src.models.transformer.infer_transformer import TransformerMisinfoDetector
from src.models.transformer.span_detection import PropagandaSpanDetector
from src.config.settings import settings

_classifier_instance: Optional[TransformerMisinfoDetector] = None
_span_detector_instance: Optional[PropagandaSpanDetector] = None


def get_db() -> Generator[Session, None, None]:
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def get_detector() -> TransformerMisinfoDetector:
    global _classifier_instance
    if _classifier_instance is None:
        _classifier_instance = TransformerMisinfoDetector(model_dir=settings.MODEL_DIR)
    return _classifier_instance


def get_span_detector() -> Optional[PropagandaSpanDetector]:
    global _span_detector_instance

    if not settings.ENABLE_SPAN_DETECTOR:
        return None

    if _span_detector_instance is None:
        try:
            _span_detector_instance = PropagandaSpanDetector(model_dir=settings.SPAN_MODEL_DIR)
        except FileNotFoundError:
            _span_detector_instance = None

    return _span_detector_instance