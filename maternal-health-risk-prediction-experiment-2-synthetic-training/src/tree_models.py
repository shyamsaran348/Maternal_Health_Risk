# src/tree_models.py

import numpy as np
from typing import Dict

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold

from src.metrics import evaluate_model


def train_random_forest(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray
) -> Dict:
    """
    Train and evaluate Random Forest with RandomizedSearchCV.
    """
    param_distributions = {
        "n_estimators": [200, 300, 500, 700, 1000],
        "max_depth": [10, 15, 20, 30, None],
        "min_samples_split": [2, 3, 5, 10],
        "min_samples_leaf": [1, 2, 3, 4],
        "max_features": ["sqrt", "log2", 0.5, 0.7, None],
        "criterion": ["gini", "entropy"],
    }

    base_model = RandomForestClassifier(
        random_state=42,
        n_jobs=-1
    )

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    search = RandomizedSearchCV(
        estimator=base_model,
        param_distributions=param_distributions,
        n_iter=100,
        scoring="accuracy",
        cv=cv,
        n_jobs=-1,
        verbose=0,
        random_state=42,
    )

    search.fit(X_train, y_train)

    best_model = search.best_estimator_

    metrics = evaluate_model(
        model=best_model,
        X_test=X_test,
        y_test=y_test,
        model_name="Random Forest"
    )

    feature_importance = best_model.feature_importances_

    return {
        "model": best_model,
        "best_params": search.best_params_,
        "metrics": metrics,
        "feature_importance": feature_importance
    }
