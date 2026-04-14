# backend/main.py
"""
FastAPI backend for MaternalHealthAI Dashboard.
Serves model predictions and research metrics.
Completely decoupled from the ML training codebase.
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from schemas import PredictionRequest, PredictionResponse
from predictor import predict, get_experiments_summary, get_feature_importance, get_confusion_matrix

app = FastAPI(
    title="MaternalHealthAI API",
    description="Clinical decision support API for maternal health risk prediction. Serves a Soft Voting Ensemble (XGBoost + Extra Trees + Random Forest) trained on SMOTE synthetic data.",
    version="1.0.0",
)

# CORS — allow React dev server
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://localhost:3000",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/", tags=["Health"])
def root():
    return {
        "status": "online",
        "api": "MaternalHealthAI",
        "version": "1.0.0",
        "docs": "/docs",
    }


@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
def predict_risk(request: PredictionRequest):
    """
    Predict maternal health risk level from 6 raw clinical vitals.

    Returns risk classification (Low / Mid / High), per-class confidence
    scores, clinical alert flags, and a recommendation message.
    """
    try:
        result = predict(request.model_dump())
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")


@app.get("/metrics/summary", tags=["Research Metrics"])
def metrics_summary():
    """
    Returns accuracy and high-risk recall for all models across
    Experiment 1 (Real→Real) and Experiment 2 (SMOTE→Real).
    """
    try:
        return get_experiments_summary()
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/metrics/feature-importance", tags=["Research Metrics"])
def feature_importance():
    """Returns XGBoost feature importance scores (normalized)."""
    try:
        return get_feature_importance()
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/metrics/confusion-matrix/{experiment}", tags=["Research Metrics"])
def confusion_matrix(experiment: int = 2):
    """
    Returns confusion matrix for the specified experiment (1 or 2).
    """
    if experiment not in (1, 2):
        raise HTTPException(status_code=400, detail="Experiment must be 1 or 2")
    try:
        return get_confusion_matrix(experiment)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
