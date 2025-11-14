# src/api/main.py

from typing import List, Optional

from fastapi import FastAPI, Depends
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.orm import Session

from src.api.schemas import (
    PredictRequest,
    BatchPredictRequest,
    AnalyzeArticleRequest,
    PredictionResult,
    BatchPredictionResult,
    HealthResponse,
    PropagandaSpan,
    AnalyzeArticleResult,
)
from src.api.dependencies import get_db, get_detector, get_span_detector
from src.config.settings import settings
from src.db.crud import create_prediction_log
from src.models.transformer.infer_transformer import TransformerMisinfoDetector
from src.models.transformer.span_detection import PropagandaSpanDetector


app = FastAPI(
    title=settings.APP_NAME,
    version="0.1.0",
    description="API for Arabic misinformation & propaganda detection.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def startup_event():
    _ = get_detector()
    _ = get_span_detector()


@app.get("/health", response_model=HealthResponse)
def health_check():
    detector = get_detector()
    model_loaded = detector is not None
    model_name = None
    if model_loaded:
        model_name = detector.model.config._name_or_path

    return HealthResponse(
        status="ok",
        model_loaded=model_loaded,
        model_name=model_name,
    )


@app.post("/predict", response_model=PredictionResult)
def predict(
    request: PredictRequest,
    db: Session = Depends(get_db),
    detector: TransformerMisinfoDetector = Depends(get_detector),
):
    result = detector.predict_one(request.text)

    create_prediction_log(
        db,
        input_text=request.text,
        predicted_label=result["label"],
        probabilities=result["probabilities"],
        risk_score=result["risk_score"],
        model_version=detector.model.config._name_or_path,
        source="api",
        spans=None,
    )

    return PredictionResult(
        label=result["label"],
        probabilities=result["probabilities"],
        risk_score=result["risk_score"],
        model_version=detector.model.config._name_or_path,
        text=request.text,
    )


@app.post("/batch_predict", response_model=BatchPredictionResult)
def batch_predict(
    request: BatchPredictRequest,
    db: Session = Depends(get_db),
    detector: TransformerMisinfoDetector = Depends(get_detector),
):
    outputs = []
    for text in request.texts:
        res = detector.predict_one(text)
        outputs.append(res)

        create_prediction_log(
            db,
            input_text=text,
            predicted_label=res["label"],
            probabilities=res["probabilities"],
            risk_score=res["risk_score"],
            model_version=detector.model.config._name_or_path,
            source="api_batch",
            spans=None,
        )

    results = [
        PredictionResult(
            label=o["label"],
            probabilities=o["probabilities"],
            risk_score=o["risk_score"],
            model_version=detector.model.config._name_or_path,
            text=o["raw_text"],
        )
        for o in outputs
    ]

    return BatchPredictionResult(results=results)


@app.post("/analyze_article", response_model=AnalyzeArticleResult)
def analyze_article(
    request: AnalyzeArticleRequest,
    db: Session = Depends(get_db),
    detector: TransformerMisinfoDetector = Depends(get_detector),
    span_detector: Optional[PropagandaSpanDetector] = Depends(get_span_detector),
):
    full_text = f"{request.title or ''}\n{request.content}".strip()
    result = detector.predict_one(full_text)

    spans: List[PropagandaSpan] = []
    spans_json: List[dict] = []

    if span_detector is not None:
        span_preds = span_detector.analyze_article(full_text)
        for sp in span_preds:
            span_obj = PropagandaSpan(
                sentence=sp.sentence,
                label=sp.label,
                probabilities=sp.probabilities,
                risk_score=sp.risk_score,
                start_char=sp.start_char,
                end_char=sp.end_char,
            )
            spans.append(span_obj)
            spans_json.append(span_obj.dict())

    create_prediction_log(
        db,
        input_text=full_text,
        predicted_label=result["label"],
        probabilities=result["probabilities"],
        risk_score=result["risk_score"],
        model_version=detector.model.config._name_or_path,
        source=request.source or "api_article",
        spans=spans_json,
    )

    return AnalyzeArticleResult(
        label=result["label"],
        probabilities=result["probabilities"],
        risk_score=result["risk_score"],
        model_version=detector.model.config._name_or_path,
        text=full_text,
        spans=spans,
    )