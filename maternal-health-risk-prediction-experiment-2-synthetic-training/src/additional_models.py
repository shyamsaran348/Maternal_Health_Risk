# src/additional_models.py

import numpy as np
from typing import Dict

from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
)
from sklearn.svm import SVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedKFold
import lightgbm as lgb

from src.metrics import evaluate_model


def train_extra_trees(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> Dict:
    """
    Train ExtraTreesClassifier — higher randomness than RF,
    often better generalization on noisy/synthetic data.
    """
    param_distributions = {
        "n_estimators": [200, 300, 500, 700, 1000],
        "max_depth": [10, 15, 20, 30, None],
        "min_samples_split": [2, 3, 5, 10],
        "min_samples_leaf": [1, 2, 3, 4],
        "max_features": ["sqrt", "log2", 0.5, 0.7, None],
        "criterion": ["gini", "entropy"],
    }

    base = ExtraTreesClassifier(
        random_state=42,
        n_jobs=-1,
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    search = RandomizedSearchCV(
        estimator=base,
        param_distributions=param_distributions,
        n_iter=100,
        scoring="accuracy",
        cv=cv,
        n_jobs=-1,
        verbose=0,
        random_state=42,
    )
    search.fit(X_train, y_train)
    best = search.best_estimator_

    metrics = evaluate_model(best, X_test, y_test, "Extra Trees")
    return {
        "model": best,
        "best_params": search.best_params_,
        "metrics": metrics,
        "feature_importance": best.feature_importances_,
    }


def train_gradient_boosting(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    class_weights: dict = None,
) -> Dict:
    """
    Train sklearn GradientBoostingClassifier — different boosting
    implementation than XGBoost, adds ensemble diversity.
    """
    param_distributions = {
        "n_estimators": [200, 300, 400, 500],
        "max_depth": [3, 4, 5, 6],
        "learning_rate": [0.03, 0.05, 0.1],
        "subsample": [0.8, 0.9, 1.0],
        "min_samples_split": [2, 5, 10],
        "min_samples_leaf": [1, 2, 5],
        "max_features": ["sqrt", "log2", None],
    }

    base = GradientBoostingClassifier(
        random_state=42,
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    search = RandomizedSearchCV(
        estimator=base,
        param_distributions=param_distributions,
        n_iter=40,
        scoring="accuracy",
        cv=cv,
        n_jobs=-1,
        verbose=0,
        random_state=42,
    )

    # Pass sample weights if provided
    fit_params = {}
    if class_weights is not None:
        sample_w = np.array([class_weights.get(int(y), 1.0) for y in y_train])
        fit_params["sample_weight"] = sample_w

    search.fit(X_train, y_train, **fit_params)
    best = search.best_estimator_

    metrics = evaluate_model(best, X_test, y_test, "Gradient Boosting")
    return {
        "model": best,
        "best_params": search.best_params_,
        "metrics": metrics,
        "feature_importance": best.feature_importances_,
    }


def train_svm(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> Dict:
    """
    Train calibrated SVM — very different decision surface than
    tree-based models, maximizes ensemble diversity.
    """
    param_grid = {
        "C": [0.1, 1.0, 10.0, 100.0],
        "gamma": ["scale", "auto", 0.01],
        "kernel": ["rbf"],
    }

    base = SVC(
        random_state=42,
        probability=False,      # Faster; we calibrate afterwards
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    grid = GridSearchCV(
        estimator=base,
        param_grid=param_grid,
        scoring="accuracy",
        cv=cv,
        n_jobs=-1,
        verbose=0,
    )
    grid.fit(X_train, y_train)

    # Calibrate probabilities using CalibratedClassifierCV
    calibrated = CalibratedClassifierCV(
        grid.best_estimator_,
        cv=5,
        method="sigmoid",
    )
    calibrated.fit(X_train, y_train)

    metrics = evaluate_model(calibrated, X_test, y_test, "SVM (Calibrated)")
    return {
        "model": calibrated,
        "best_params": grid.best_params_,
        "metrics": metrics,
    }


def train_hist_gradient_boosting(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    class_weights: dict = None,
) -> Dict:
    """
    Train sklearn HistGradientBoostingClassifier — fast, handles
    large datasets well, different from regular GBM and XGBoost.
    """
    param_distributions = {
        "max_iter": [200, 300, 500, 700],
        "max_depth": [4, 5, 7, 10, None],
        "learning_rate": [0.01, 0.03, 0.05, 0.1, 0.15],
        "min_samples_leaf": [3, 5, 10, 20],
        "l2_regularization": [0.0, 0.01, 0.1, 1.0],
        "max_bins": [128, 255],
    }

    base = HistGradientBoostingClassifier(
        random_state=42,
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    search = RandomizedSearchCV(
        estimator=base,
        param_distributions=param_distributions,
        n_iter=50,
        scoring="accuracy",
        cv=cv,
        n_jobs=-1,
        verbose=0,
        random_state=42,
    )

    # HistGradientBoosting supports sample_weight in fit
    fit_params = {}
    if class_weights is not None:
        sample_w = np.array([class_weights.get(int(y), 1.0) for y in y_train])
        fit_params["sample_weight"] = sample_w

    search.fit(X_train, y_train, **fit_params)
    best = search.best_estimator_

    metrics = evaluate_model(best, X_test, y_test, "HistGradientBoosting")
    return {
        "model": best,
        "best_params": search.best_params_,
        "metrics": metrics,
    }


def train_lightgbm(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    class_weights: dict = None,
) -> Dict:
    """
    Train LightGBM classifier with RandomizedSearchCV.
    Fast gradient boosting with leaf-wise tree growth.
    """
    param_distributions = {
        "n_estimators": [300, 500, 700, 1000],
        "max_depth": [4, 5, 7, 9, -1],
        "learning_rate": [0.01, 0.03, 0.05, 0.1],
        "subsample": [0.7, 0.8, 0.9, 1.0],
        "colsample_bytree": [0.6, 0.7, 0.8, 0.9, 1.0],
        "min_child_samples": [5, 10, 20, 30],
        "reg_alpha": [0, 0.01, 0.1, 1.0],
        "reg_lambda": [0, 0.1, 1.0, 5.0],
        "num_leaves": [15, 31, 50, 70],
    }

    base = lgb.LGBMClassifier(
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    search = RandomizedSearchCV(
        estimator=base,
        param_distributions=param_distributions,
        n_iter=80,
        scoring="accuracy",
        cv=cv,
        n_jobs=-1,
        verbose=0,
        random_state=42,
    )

    fit_params = {}
    if class_weights is not None:
        sample_w = np.array([class_weights.get(int(y), 1.0) for y in y_train])
        fit_params["sample_weight"] = sample_w

    search.fit(X_train, y_train, **fit_params)
    best = search.best_estimator_

    metrics = evaluate_model(best, X_test, y_test, "LightGBM")
    return {
        "model": best,
        "best_params": search.best_params_,
        "metrics": metrics,
        "feature_importance": best.feature_importances_,
    }
