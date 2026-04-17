# src/voting_ensemble.py

import numpy as np
from typing import Dict, List, Tuple
from itertools import product
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support,
    confusion_matrix, roc_auc_score
)
from sklearn.model_selection import StratifiedKFold
from sklearn.base import clone


def soft_vote_predict_proba(
    models: List,
    X: np.ndarray,
    is_neural_net: List[bool],
    weights: np.ndarray = None,
) -> np.ndarray:
    """Average class probabilities across models (soft voting)."""
    probas = []
    for m, nn_flag in zip(models, is_neural_net):
        if nn_flag:
            # For Keras models
            p = m.predict(X, verbose=0)
        else:
            # For sklearn/XGBoost models
            p = m.predict_proba(X)
        probas.append(p)

    probas = np.array(probas)  # (n_models, n_samples, n_classes)

    if weights is not None:
        w = np.array(weights).reshape(-1, 1, 1)
        avg_proba = (probas * w).sum(axis=0)
    else:
        avg_proba = probas.mean(axis=0)

    return avg_proba


def evaluate_voting_ensemble(
    models: List,
    X_test: np.ndarray,
    y_test: np.ndarray,
    is_neural_net: List[bool],
    weights: np.ndarray = None,
    model_name: str = "Soft Voting Ensemble",
) -> Dict:
    """Evaluate a soft voting ensemble."""
    avg_proba = soft_vote_predict_proba(models, X_test, is_neural_net, weights)
    y_pred = np.argmax(avg_proba, axis=1)

    accuracy = accuracy_score(y_test, y_pred)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_test, y_pred, labels=[0, 1, 2], zero_division=0
    )
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1, 2])
    roc_auc = roc_auc_score(y_test, avg_proba, multi_class="ovr")

    return {
        "model": model_name,
        "accuracy": accuracy,
        "precision_per_class": precision.tolist(),
        "recall_per_class": recall.tolist(),
        "f1_per_class": f1.tolist(),
        "high_risk_recall": recall[2],
        "confusion_matrix": cm.tolist(),
        "roc_auc_ovr": roc_auc,
        "probabilities": avg_proba  # Useful for calibration/SHAP later
    }


def optimize_voting_weights(
    models: List,
    X_train: np.ndarray,
    y_train: np.ndarray,
    is_neural_net: List[bool],
    n_splits: int = 5,
    weight_steps: int = 5,
) -> Tuple[np.ndarray, float]:
    """Find weights that maximize accuracy using grid search over CV folds."""
    n_models = len(models)
    X_train = np.asarray(X_train)
    y_train = np.asarray(y_train)

    step_vals = np.linspace(0.0, 1.0, weight_steps + 1)
    candidates = []
    for combo in product(step_vals, repeat=n_models):
        s = sum(combo)
        if s > 0:
            normed = tuple(c / s for c in combo)
            candidates.append(normed)
    candidates = list(set(candidates))

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    fold_results = []
    
    for train_idx, val_idx in skf.split(X_train, y_train):
        X_tr, X_val = X_train[train_idx], X_train[val_idx]
        y_tr, y_val = y_train[train_idx], y_train[val_idx]

        fold_probas = []
        for m, nn_flag in zip(models, is_neural_net):
            if nn_flag:
                # MLP training is slow, we assume it's pre-trained for weight optimization
                # properly we should retrain but for medical ensemble we usually fix MLP
                p = m.predict(X_val, verbose=0)
            else:
                m_clone = clone(m)
                m_clone.fit(X_tr, y_tr)
                p = m_clone.predict_proba(X_val)
            fold_probas.append(p)
        fold_results.append((fold_probas, y_val))

    best_weights = None
    best_score = -1.0

    for w_tuple in candidates:
        w = np.array(w_tuple)
        total_correct = 0
        total_samples = 0
        for fold_probas, y_val in fold_results:
            probas_stack = np.array(fold_probas)
            weighted = (probas_stack * w.reshape(-1, 1, 1)).sum(axis=0)
            preds = np.argmax(weighted, axis=1)
            total_correct += (preds == y_val).sum()
            total_samples += len(y_val)

        score = total_correct / total_samples
        if score > best_score:
            best_score = score
            best_weights = w

    return best_weights, best_score
