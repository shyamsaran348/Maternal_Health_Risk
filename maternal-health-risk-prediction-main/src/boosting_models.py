# src/boosting_models.py

import numpy as np
from typing import Dict

from xgboost import XGBClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from src.metrics import evaluate_model


def train_xgboost(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray
) -> Dict:
    """
    Train and evaluate XGBoost with controlled hyperparameter tuning.

    Returns
    -------
    dict
        Trained model, metrics, and feature importance.
    """
    param_grid = {
        "n_estimators": [100, 200],
        "max_depth": [3, 5],
        "learning_rate": [0.05, 0.1],
        "subsample": [0.8, 1.0],
        "colsample_bytree": [0.8, 1.0]
    }

    base_model = XGBClassifier(
        objective="multi:softprob",
        num_class=3,
        eval_metric="mlogloss",
        random_state=42,
        n_jobs=-1,
        use_label_encoder=False
    )

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    grid_search = GridSearchCV(
        estimator=base_model,
        param_grid=param_grid,
        scoring="recall_weighted",
        cv=cv,
        n_jobs=-1,
        verbose=0
    )

    grid_search.fit(X_train, y_train)

    best_model = grid_search.best_estimator_

    metrics = evaluate_model(
        model=best_model,
        X_test=X_test,
        y_test=y_test,
        model_name="XGBoost"
    )

    feature_importance = best_model.feature_importances_

    return {
        "model": best_model,
        "best_params": grid_search.best_params_,
        "metrics": metrics,
        "feature_importance": feature_importance
    }
