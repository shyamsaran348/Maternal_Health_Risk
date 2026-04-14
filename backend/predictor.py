# backend/predictor.py
"""
Inference engine for Maternal Health Risk Prediction.

DESIGN PRINCIPLE:
  - This file is completely self-contained.
  - It does NOT import from the ML research code.
  - It loads pre-trained models from results/experiment_2/models/.
  - Feature engineering is replicated here (same logic, research code untouched).
  - Scaler is re-fitted on the raw CSV at startup (Option A).
"""

from __future__ import annotations

import os
import json
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Optional
from sklearn.preprocessing import StandardScaler

import xgboost as xgb

# -------------------------------------------------------------------
# Paths  (resolved relative to this file, not CWD)
# -------------------------------------------------------------------
BACKEND_DIR   = Path(__file__).resolve().parent
PROJECT_ROOT  = BACKEND_DIR.parent
ML_DIR        = PROJECT_ROOT / "maternal-health-risk-prediction-experiment-2-synthetic-training"
MODELS_DIR    = ML_DIR / "results" / "experiment_2" / "models"
DATA_PATH     = ML_DIR / "data" / "maternal_health.csv"
EXP1_METRICS  = ML_DIR / "results" / "experiment_1" / "metrics"
EXP2_METRICS  = ML_DIR / "results" / "experiment_2" / "metrics"

# -------------------------------------------------------------------
# Constants (mirrors config.py in ML code — NOT imported from it)
# -------------------------------------------------------------------
CLASS_MAPPING = {"low risk": 0, "mid risk": 1, "high risk": 2}
CLASS_LABELS  = ["Low Risk", "Mid Risk", "High Risk"]
CLASS_COLORS  = ["#22c55e", "#f59e0b", "#ef4444"]

RAW_FEATURES = ["Age", "SystolicBP", "DiastolicBP", "BS", "BodyTemp", "HeartRate"]

ALL_FEATURES = [
    "Age", "SystolicBP", "DiastolicBP", "BS", "BodyTemp", "HeartRate",
    "PulsePressure", "MAP", "FeverFlag", "TachycardiaFlag",
    "BP_Ratio", "HighBP_Flag", "Age_BS_Interaction",
    "Age_Squared", "BS_Squared", "SystolicBP_Squared",
    "HeartRate_BP_Ratio", "Age_Group", "BS_Group", "BP_Category",
]

RECOMMENDATIONS = {
    0: "Low risk detected. Continue routine prenatal check-ups every 4 weeks. Maintain a healthy diet and regular mild exercise.",
    1: "Moderate risk detected. Increase monitoring frequency to bi-weekly visits. Review blood pressure and glucose trends with your physician.",
    2: "HIGH RISK DETECTED. Immediate clinical consultation is strongly advised. Close monitoring of blood pressure and blood glucose is critical.",
}


# -------------------------------------------------------------------
# Feature Engineering (replicated from preprocessing.py — self-contained)
# -------------------------------------------------------------------
def _add_medical_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute all derived clinical features — identical logic to the ML pipeline."""
    df = df.copy()
    df["PulsePressure"]       = df["SystolicBP"] - df["DiastolicBP"]
    df["MAP"]                 = (df["SystolicBP"] + 2 * df["DiastolicBP"]) / 3
    df["FeverFlag"]           = (df["BodyTemp"] >= 99.5).astype(int)
    df["TachycardiaFlag"]     = (df["HeartRate"] >= 100).astype(int)
    df["BP_Ratio"]            = df["SystolicBP"] / df["DiastolicBP"]
    df["HighBP_Flag"]         = (df["SystolicBP"] >= 140).astype(int)
    df["Age_BS_Interaction"]  = df["Age"] * df["BS"]
    df["Age_Squared"]         = df["Age"] ** 2
    df["BS_Squared"]          = df["BS"] ** 2
    df["SystolicBP_Squared"]  = df["SystolicBP"] ** 2
    df["HeartRate_BP_Ratio"]  = df["HeartRate"] / (df["SystolicBP"] + 1)
    df["Age_Group"]           = pd.cut(df["Age"],  bins=[0, 20, 30, 40, 100], labels=False)
    df["BS_Group"]            = pd.cut(df["BS"],   bins=[0, 7, 8, 10, 20],   labels=False)
    df["BP_Category"]         = (df["SystolicBP"] >= 140).astype(int) + (df["SystolicBP"] >= 160).astype(int)
    return df


# -------------------------------------------------------------------
# Scaler (re-fitted on the real CSV at startup — Option A)
# -------------------------------------------------------------------
def _build_scaler() -> StandardScaler:
    """Fit a StandardScaler on the real dataset (same split / same process as training)."""
    df = pd.read_csv(DATA_PATH)
    df.columns = df.columns.str.strip()
    # Normalize label casing
    df["RiskLevel"] = df["RiskLevel"].str.strip().str.lower()
    df["RiskLevel"] = df["RiskLevel"].map(CLASS_MAPPING)
    df = _add_medical_features(df)
    X = df[ALL_FEATURES]
    scaler = StandardScaler()
    scaler.fit(X)
    return scaler


# -------------------------------------------------------------------
# Model Registry
# -------------------------------------------------------------------
class ModelRegistry:
    """Loads and holds all pre-trained models. Singleton pattern."""

    def __init__(self):
        print("[predictor] Loading models from:", MODELS_DIR)
        self.xgb_model  = self._load_xgboost()
        self.et_model   = self._load_joblib("extra_trees.joblib")
        self.rf_model   = self._load_joblib("random_forest.joblib")
        self.scaler     = _build_scaler()
        print("[predictor] All models loaded successfully.")

    def _load_xgboost(self):
        model = xgb.XGBClassifier()
        model.load_model(str(MODELS_DIR / "xgboost.json"))
        return model

    def _load_joblib(self, filename: str):
        return joblib.load(MODELS_DIR / filename)


# Module-level singleton — loaded once on import
_registry: ModelRegistry | None = None


def get_registry() -> ModelRegistry:
    global _registry
    if _registry is None:
        _registry = ModelRegistry()
    return _registry


# -------------------------------------------------------------------
# Soft Voting Prediction
# -------------------------------------------------------------------
def predict(raw_input: dict) -> dict:
    """
    Run Soft Voting Ensemble (XGBoost + Extra Trees + Random Forest)
    on a single patient's raw clinical values.

    Parameters
    ----------
    raw_input : dict
        Keys: age, systolic_bp, diastolic_bp, blood_sugar, body_temp, heart_rate

    Returns
    -------
    dict matching PredictionResponse schema
    """
    reg = get_registry()

    # Build DataFrame with original column names
    row = {
        "Age":        raw_input["age"],
        "SystolicBP": raw_input["systolic_bp"],
        "DiastolicBP":raw_input["diastolic_bp"],
        "BS":         raw_input["blood_sugar"],
        "BodyTemp":   raw_input["body_temp"],
        "HeartRate":  raw_input["heart_rate"],
    }
    df = pd.DataFrame([row])
    df = _add_medical_features(df)
    X_raw = df[ALL_FEATURES]

    # Scale
    X_scaled = reg.scaler.transform(X_raw)

    # Predict probabilities from all three models
    proba_xgb = reg.xgb_model.predict_proba(X_scaled)
    proba_et  = reg.et_model.predict_proba(X_scaled)
    proba_rf  = reg.rf_model.predict_proba(X_scaled)

    # Average (Soft Voting)
    avg_proba = (proba_xgb + proba_et + proba_rf) / 3.0
    pred_code = int(np.argmax(avg_proba[0]))
    confidence = float(avg_proba[0][pred_code])

    # Clinical flags
    clinical_flags = {
        "hypertension":      raw_input["systolic_bp"] >= 140,
        "fever":             raw_input["body_temp"] >= 99.5,
        "tachycardia":       raw_input["heart_rate"] >= 100,
        "high_blood_sugar":  raw_input["blood_sugar"] >= 11.0,
    }

    probabilities = [
        {"label": CLASS_LABELS[i], "probability": round(float(avg_proba[0][i]), 4), "color": CLASS_COLORS[i]}
        for i in range(3)
    ]

    return {
        "prediction":      CLASS_LABELS[pred_code],
        "prediction_code": pred_code,
        "confidence":      round(confidence, 4),
        "probabilities":   probabilities,
        "clinical_flags":  clinical_flags,
        "recommendation":  RECOMMENDATIONS[pred_code],
        "model_used":      "Soft Voting Ensemble (XGBoost + Extra Trees + Random Forest)",
    }


# -------------------------------------------------------------------
# Metrics helpers (served to the Results dashboard)
# -------------------------------------------------------------------
def _parse_summary_csv(csv_path: Path) -> list:
    df = pd.read_csv(csv_path)
    results = []
    for _, row in df.iterrows():
        entry = {"model": row.get("model", "Unknown")}
        if "accuracy" in row:
            entry["accuracy"] = round(float(row["accuracy"]), 4)
        if "high_risk_recall" in row:
            entry["high_risk_recall"] = round(float(row["high_risk_recall"]), 4)
        if "roc_auc_ovr" in row:
            entry["roc_auc_ovr"] = round(float(row["roc_auc_ovr"]), 4)
        results.append(entry)
    return results


def get_experiments_summary() -> list:
    summaries = []
    for exp_num, exp_dir, desc in [
        (1, EXP1_METRICS, "Real Data → Real Test (Baseline)"),
        (2, EXP2_METRICS, "SMOTE Synthetic → Real Test (Privacy-Preserving)"),
    ]:
        csv_path = exp_dir / "summary.csv"
        if csv_path.exists():
            summaries.append({
                "experiment": f"Experiment {exp_num}",
                "description": desc,
                "metrics": _parse_summary_csv(csv_path),
            })
    return summaries


def get_feature_importance() -> list:
    """Extract feature importance from the saved XGBoost model."""
    reg = get_registry()
    importance = reg.xgb_model.get_booster().get_fscore()
    if not importance:
        # Fallback: use sklearn-style feature importances
        scores = reg.xgb_model.feature_importances_
        importance = {feat: float(scores[i]) for i, feat in enumerate(ALL_FEATURES)}

    total = sum(importance.values()) or 1.0
    items = [
        {"feature": k, "importance": round(v / total, 4)}
        for k, v in importance.items()
    ]
    return sorted(items, key=lambda x: x["importance"], reverse=True)


def get_confusion_matrix(experiment: int = 2) -> dict:
    """Return confusion matrix data for a given experiment."""
    metrics_dir = EXP1_METRICS if experiment == 1 else EXP2_METRICS

    # Read from soft_voting.json if available, else random_forest.json
    for fname in ["soft_voting.json", "random_forest.json"]:
        fpath = metrics_dir / fname
        if fpath.exists():
            with open(fpath) as f:
                data = json.load(f)
            return {
                "labels": ["Low Risk", "Mid Risk", "High Risk"],
                "matrix": data.get("confusion_matrix", []),
                "experiment": f"Experiment {experiment}",
            }
    return {"labels": CLASS_LABELS, "matrix": [], "experiment": f"Experiment {experiment}"}
