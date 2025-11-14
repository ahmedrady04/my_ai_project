# src/api/main.py

from typing import List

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
)
from src.api.dependencies import get_db, get_detector, detector_instance
from src.config.settings import settings
from src.db.crud import create_prediction_log
from src.models.transformer.infer_transformer import TransformerMisinfoDetector


app = FastAPI(
    title=settings.APP_NAME,
    version="0.1.0",
    description="API for Arabic misinformation & propaganda detection.",
)

# Basic CORS (relax as needed)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # tighten in prod
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def startup_event():
    """
    Load the transformer model once at startup.
    """
    global detector_instance
    if detector_instance is None:
        detector_instance = TransformerMisinfoDetector(model_dir=settings.MODEL_DIR)
        # You can log model info here
        print(f"[API] Loaded model from {settings.MODEL_DIR}")


@app.get("/health", response_model=HealthResponse)
def health_check():
    """
    Simple health endpoint.
    """
    model_loaded = detector_instance is not None
    model_name = None
    if model_loaded:
        model_name = detector_instance.model.config._name_or_path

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
    """
    Predict label / probabilities / risk for a single Arabic text.
    """
    result = detector.predict_one(request.text)

    # Log prediction
    create_prediction_log(
        db,
        input_text=request.text,
        predicted_label=result["label"],
        probabilities=result["probabilities"],
        risk_score=result["risk_score"],
        model_version=detector.model.config._name_or_path,
        source="api",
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
    """
    Predict for a list of texts. Optionally logs all predictions.
    """
    outputs = []
    for text in request.texts:
        res = detector.predict_one(text)
        outputs.append(res)

        # You may choose to log only high-risk predictions, etc.
        create_prediction_log(
            db,
            input_text=text,
            predicted_label=res["label"],
            probabilities=res["probabilities"],
            risk_score=res["risk_score"],
            model_version=detector.model.config._name_or_path,
            source="api_batch",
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


@app.post("/analyze_article", response_model=PredictionResult)
def analyze_article(
    request: AnalyzeArticleRequest,
    db: Session = Depends(get_db),
    detector: TransformerMisinfoDetector = Depends(get_detector),
):
    """
    Analyze a full article (title + content).
    For now, we just concatenate title + content and classify.
    Later, this endpoint can:
      - run sentence-level analysis
      - highlight propaganda spans
    """
    full_text = f"{request.title or ''}\n{request.content}".strip()
    result = detector.predict_one(full_text)

    # Log prediction (source could be extended with request.source or request.url)
    create_prediction_log(
        db,
        input_text=full_text,
        predicted_label=result["label"],
        probabilities=result["probabilities"],
        risk_score=result["risk_score"],
        model_version=detector.model.config._name_or_path,
        source=request.source or "api_article",
    )

    return PredictionResult(
        label=result["label"],
        probabilities=result["probabilities"],
        risk_score=result["risk_score"],
        model_version=detector.model.config._name_or_path,
        text=full_text,
    )