# src/boosting_models.py

import numpy as np
from typing import Dict

from xgboost import XGBClassifier
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold

from src.metrics import evaluate_model


def train_xgboost(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    class_weights: dict = None
) -> Dict:
    """
    Train and evaluate XGBoost with RandomizedSearchCV.
    """
    param_distributions = {
        "n_estimators": [200, 300, 500, 800],
        "max_depth": [4, 5, 7, 9, 11],
        "learning_rate": [0.01, 0.03, 0.05, 0.1, 0.15],
        "subsample": [0.7, 0.8, 0.9, 1.0],
        "colsample_bytree": [0.6, 0.7, 0.8, 0.9, 1.0],
        "min_child_weight": [1, 2, 3, 5],
        "reg_alpha": [0, 0.01, 0.1, 1.0],
        "reg_lambda": [0.5, 1, 2, 5],
        "gamma": [0, 0.1, 0.5, 1.0],
    }

    base_model = XGBClassifier(
        objective="multi:softprob",
        num_class=3,
        eval_metric="mlogloss",
        random_state=42,
        n_jobs=-1,
    )

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    search = RandomizedSearchCV(
        estimator=base_model,
        param_distributions=param_distributions,
        n_iter=120,
        scoring="accuracy",
        cv=cv,
        n_jobs=-1,
        verbose=0,
        random_state=42,
    )

    # Compute sample weights from class weights if provided
    fit_params = {}
    if class_weights is not None:
        sample_weights = np.array([class_weights.get(int(y), 1.0) for y in y_train])
        fit_params["sample_weight"] = sample_weights

    search.fit(X_train, y_train, **fit_params)

    best_model = search.best_estimator_

    metrics = evaluate_model(
        model=best_model,
        X_test=X_test,
        y_test=y_test,
        model_name="XGBoost"
    )

    feature_importance = best_model.feature_importances_

    return {
        "model": best_model,
        "best_params": search.best_params_,
        "metrics": metrics,
        "feature_importance": feature_importance
    }
