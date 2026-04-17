# src/baseline_models.py

import numpy as np
from typing import Dict

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from src.metrics import evaluate_model


def train_logistic_regression(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray
) -> Dict:
    """
    Train and evaluate Logistic Regression baseline.

    Returns
    -------
    dict
        Trained model and evaluation metrics.
    """
    model = LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=42
    )

    model.fit(X_train, y_train)

    metrics = evaluate_model(
        model=model,
        X_test=X_test,
        y_test=y_test,
        model_name="Logistic Regression"
    )

    return {
        "model": model,
        "metrics": metrics
    }


def train_decision_tree(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray
) -> Dict:
    """
    Train and evaluate Decision Tree baseline.

    Returns
    -------
    dict
        Trained model and evaluation metrics.
    """
    model = DecisionTreeClassifier(
        criterion="gini",
        class_weight="balanced",
        random_state=42
    )

    model.fit(X_train, y_train)

    metrics = evaluate_model(
        model=model,
        X_test=X_test,
        y_test=y_test,
        model_name="Decision Tree"
    )

    return {
        "model": model,
        "metrics": metrics
    }


def train_all_baselines(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray
) -> Dict[str, Dict]:
    """
    Train all baseline models.

    Returns
    -------
    dict
        Baseline model results.
    """
    results = {}

    results["logistic_regression"] = train_logistic_regression(
        X_train, y_train, X_test, y_test
    )

    results["decision_tree"] = train_decision_tree(
        X_train, y_train, X_test, y_test
    )

    return results
