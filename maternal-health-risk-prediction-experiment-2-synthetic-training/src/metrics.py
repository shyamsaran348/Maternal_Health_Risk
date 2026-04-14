# src/metrics.py

import numpy as np
from typing import Dict

from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    roc_auc_score
)


def evaluate_model(
    model,
    X_test: np.ndarray,
    y_test: np.ndarray,
    model_name: str,
    is_neural_net: bool = False
) -> Dict:
    """
    Evaluate a trained model using mandatory metrics.

    Returns
    -------
    dict
        Evaluation metrics.
    """
    # Predictions
    if is_neural_net:
        y_proba = model.predict(X_test, verbose=0)
        y_pred = np.argmax(y_proba, axis=1)
    else:
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)

    # Core metrics
    accuracy = accuracy_score(y_test, y_pred)

    precision, recall, f1, support = precision_recall_fscore_support(
        y_test,
        y_pred,
        labels=[0, 1, 2],
        zero_division=0
    )

    # High Risk recall (class 2)
    high_risk_recall = recall[2]

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1, 2])

    # ROC-AUC (One-vs-Rest)
    roc_auc = roc_auc_score(
        y_test,
        y_proba,
        multi_class="ovr"
    )

    return {
        "model": model_name,
        "accuracy": accuracy,
        "precision_per_class": precision.tolist(),
        "recall_per_class": recall.tolist(),
        "f1_per_class": f1.tolist(),
        "high_risk_recall": high_risk_recall,
        "confusion_matrix": cm.tolist(),
        "roc_auc_ovr": roc_auc
    }
