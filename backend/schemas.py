# backend/schemas.py
from pydantic import BaseModel, Field
from typing import List, Optional


class PredictionRequest(BaseModel):
    """Raw clinical inputs from a clinician or nurse. Only the 6 original features needed."""
    age: float = Field(..., ge=10, le=70, description="Patient age in years", example=25)
    systolic_bp: float = Field(..., ge=60, le=200, description="Systolic Blood Pressure (mmHg)", example=120)
    diastolic_bp: float = Field(..., ge=40, le=140, description="Diastolic Blood Pressure (mmHg)", example=80)
    blood_sugar: float = Field(..., ge=4.0, le=20.0, description="Blood glucose (mmol/L)", example=7.5)
    body_temp: float = Field(..., ge=96.0, le=105.0, description="Body temperature (°F)", example=98.6)
    heart_rate: float = Field(..., ge=40, le=160, description="Heart rate (bpm)", example=75)


class ClassProbability(BaseModel):
    label: str
    probability: float
    color: str


class ClinicalFlags(BaseModel):
    hypertension: bool
    fever: bool
    tachycardia: bool
    high_blood_sugar: bool


class PredictionResponse(BaseModel):
    """Model prediction output with probabilities and clinical context."""
    prediction: str          # "Low Risk" | "Mid Risk" | "High Risk"
    prediction_code: int     # 0, 1, 2
    confidence: float        # Probability of predicted class
    probabilities: List[ClassProbability]
    clinical_flags: ClinicalFlags
    recommendation: str
    model_used: str


class ModelMetric(BaseModel):
    model: str
    accuracy: float
    high_risk_recall: float
    roc_auc_ovr: Optional[float] = None


class ExperimentSummary(BaseModel):
    experiment: str
    description: str
    metrics: List[ModelMetric]


class FeatureImportanceItem(BaseModel):
    feature: str
    importance: float


class ConfusionMatrixResponse(BaseModel):
    labels: List[str]
    matrix: List[List[int]]
    experiment: str
