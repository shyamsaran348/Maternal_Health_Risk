# src/utils.py

import json
import joblib
from pathlib import Path


def save_metrics(metrics: dict, filepath: str):
    """Save metrics dictionary to a JSON file."""
    Path(filepath).parent.mkdir(parents=True, exist_ok=True)
    with open(filepath, "w") as f:
        json.dump(metrics, f, indent=4)


def save_sklearn_model(model, filepath: str):
    """Save a scikit-learn model or other joblib-serializable object."""
    Path(filepath).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, filepath)


def load_sklearn_model(filepath: str):
    """Load a scikit-learn model or other joblib-serializable object."""
    return joblib.load(filepath)
