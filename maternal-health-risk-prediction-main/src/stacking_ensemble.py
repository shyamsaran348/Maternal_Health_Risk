# src/stacking_ensemble.py

import numpy as np
from typing import Dict, List

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from src.metrics import evaluate_model


def get_model_proba(model, X: np.ndarray, is_neural_net: bool = False) -> np.ndarray:
    """
    Get class probability predictions from a model.
    """
    if is_neural_net:
        return model.predict(X, verbose=0)
    return model.predict_proba(X)


def generate_oof_predictions(
    models: List,
    X: np.ndarray,
    y: np.ndarray,
    is_neural_net: List[bool],
    n_splits: int = 5
) -> np.ndarray:
    """
    Generate out-of-fold predictions for stacking.

    Returns
    -------
    np.ndarray
        OOF probability features.
    """

    # 🔒 Ensure positional indexing
    y = np.asarray(y)

    skf = StratifiedKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=42
    )

    n_classes = len(np.unique(y))
    oof_preds = np.zeros((X.shape[0], len(models) * n_classes))

    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
        X_train_fold, X_val_fold = X[train_idx], X[val_idx]
        y_train_fold = y[train_idx]

        for i, model in enumerate(models):

            # 🔒 CASE 1: Neural network (MLP) — DO NOT CLONE
            if is_neural_net[i]:
                probs = get_model_proba(
                    model,
                    X_val_fold,
                    is_neural_net=True
                )

            # 🔒 CASE 2: Sklearn models — CLONE + RETRAIN
            else:
                model_clone = model.__class__(**model.get_params())
                model_clone.fit(X_train_fold, y_train_fold)

                probs = get_model_proba(
                    model_clone,
                    X_val_fold,
                    is_neural_net=False
                )

            start = i * n_classes
            end = start + n_classes
            oof_preds[val_idx, start:end] = probs

    return oof_preds



def generate_test_predictions(
    models: List,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    is_neural_net: List[bool]
) -> np.ndarray:
    """
    Train base models on full training data and predict probabilities on test set.
    """
    n_classes = len(np.unique(y_train))
    test_preds = np.zeros((X_test.shape[0], len(models) * n_classes))

    for i, model in enumerate(models):
        model.fit(X_train, y_train)

        probs = get_model_proba(
            model,
            X_test,
            is_neural_net=is_neural_net[i]
        )

        start = i * n_classes
        end = start + n_classes
        test_preds[:, start:end] = probs

    return test_preds


def train_stacking_ensemble(
    base_models: List,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    is_neural_net: List[bool]
) -> Dict:
    """
    Train and evaluate Hybrid Stacking Ensemble.

    Returns
    -------
    dict
        Stacking model and metrics.
    """
    # Level 1: OOF predictions
    oof_train = generate_oof_predictions(
        models=base_models,
        X=X_train,
        y=y_train,
        is_neural_net=is_neural_net
    )

    # Level 1: Test predictions
    test_meta_features = generate_test_predictions(
        models=base_models,
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        is_neural_net=is_neural_net
    )

    # Level 2: Meta-model
    meta_model = LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=42
    )

    meta_model.fit(oof_train, y_train)

    metrics = evaluate_model(
        model=meta_model,
        X_test=test_meta_features,
        y_test=y_test,
        model_name="Hybrid Stacking Ensemble"
    )

    return {
        "meta_model": meta_model,
        "metrics": metrics
    }
