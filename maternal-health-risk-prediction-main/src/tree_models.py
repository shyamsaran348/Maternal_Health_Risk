# src/tree_models.py

import numpy as np
from typing import Dict

from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from src.metrics import evaluate_model


def train_random_forest(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray
) -> Dict:
    """
    Train and evaluate Random Forest with controlled hyperparameter tuning.
    """
    param_grid = {
        "n_estimators": [100, 200],
        "max_depth": [None, 10, 20],
        "min_samples_split": [2, 5],
        "min_samples_leaf": [1, 2]
    }

    base_model = RandomForestClassifier(
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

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
        model_name="Random Forest"
    )

    feature_importance = best_model.feature_importances_

    return {
        "model": best_model,
        "best_params": grid_search.best_params_,
        "metrics": metrics,
        "feature_importance": feature_importance
    }


def train_extra_trees(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray
) -> Dict:
    """
    Train and evaluate Extra Trees with controlled hyperparameter tuning.
    """
    param_grid = {
        "n_estimators": [100, 200],
        "max_depth": [None, 10, 20],
        "min_samples_split": [2, 5],
        "min_samples_leaf": [1, 2]
    }

    base_model = ExtraTreesClassifier(
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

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
        model_name="Extra Trees"
    )

    feature_importance = best_model.feature_importances_

    return {
        "model": best_model,
        "best_params": grid_search.best_params_,
        "metrics": metrics,
        "feature_importance": feature_importance
    }
