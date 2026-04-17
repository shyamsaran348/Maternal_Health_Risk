# src/cost_sensitive_xgboost.py
# Cost-Sensitive XGBoost with Asymmetric Clinical Loss Function

import numpy as np
from typing import Dict, Tuple
from xgboost import XGBClassifier
from sklearn.model_selection import StratifiedKFold
from src.metrics import evaluate_model


# ============================================================
# Clinical Cost Matrix
# Rows = True class, Cols = Predicted class
# Index mapping: {0: Low, 1: Mid, 2: High}
#
# Rationale:
#   C[2,0] = 10 : Predicting Low when truth is High = WORST
#   C[2,1] = 2  : Predicting Mid when truth is High = bad but triggers monitoring
#   C[0,2] = 5  : Predicting High when truth is Low = unnecessary escalation
#   C[1,2] = 3  : Predicting High when truth is Mid = cautious but wasteful
#   C[0,1] = 1, C[1,0] = 1 : Low-Mid confusions are mild
# ============================================================
COST_MATRIX = np.array([
    [0, 1, 5],
    [1, 0, 3],
    [10, 2, 0]
], dtype=np.float64)


def _softmax(x: np.ndarray) -> np.ndarray:
    """Numerically stable softmax across last axis."""
    e_x = np.exp(x - np.max(x, axis=1, keepdims=True))
    return e_x / e_x.sum(axis=1, keepdims=True)


def asymmetric_clinical_obj(y_true: np.ndarray, y_pred_raw: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Custom XGBoost objective implementing asymmetric clinical cost.

    Computes gradient and hessian for multi-class classification where
    the loss is weighted by the clinical cost matrix. This makes the
    model optimize directly for minimizing clinical harm rather than
    symmetric cross-entropy.

    Parameters
    ----------
    y_true : np.ndarray
        True labels (integer encoded), shape (N,).
    y_pred_raw : np.ndarray
        Raw predictions (logits) from XGBoost, shape (N * n_classes,).
        XGBoost flattens multi-class predictions row-major.

    Returns
    -------
    grad : np.ndarray
        Gradient, shape (N * n_classes,).
    hess : np.ndarray
        Hessian (diagonal approx), shape (N * n_classes,).
    """
    n_classes = 3
    n_samples = len(y_true)

    # Reshape from flat to (N, 3)
    y_pred_raw = y_pred_raw.reshape(n_samples, n_classes)

    # Softmax to get probabilities
    probs = _softmax(y_pred_raw)

    # One-hot encode true labels
    y_onehot = np.zeros((n_samples, n_classes))
    y_onehot[np.arange(n_samples), y_true.astype(int)] = 1.0

    # Cost weights: for each sample, get the cost row for its true class
    # cost_weights[i, j] = cost of predicting class j when truth is y_true[i]
    cost_weights = COST_MATRIX[y_true.astype(int)]  # (N, 3)

    # Normalize cost weights per sample so they scale gradients proportionally
    # Add 1 to avoid zero-gradient for correct predictions
    cost_weights = cost_weights + 1.0

    # Gradient: cost-weighted softmax gradient
    # Standard softmax CE gradient: grad = probs - y_onehot
    # Cost-weighted: grad = cost_weights * (probs - y_onehot)
    grad = cost_weights * (probs - y_onehot)

    # Hessian (diagonal Newton-Raphson approximation):
    # Standard: hess = probs * (1 - probs)
    # Cost-weighted: hess = cost_weights * probs * (1 - probs)
    hess = cost_weights * probs * (1.0 - probs)

    # Clip hessian to avoid numerical issues
    hess = np.maximum(hess, 1e-6)

    return grad.flatten(), hess.flatten()


def train_cost_sensitive_xgboost(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    n_cv_splits: int = 5
) -> Dict:
    """
    Train XGBoost with the asymmetric clinical cost objective.

    Uses a focused hyperparameter search to find the best configuration
    under the custom loss, then evaluates on the held-out test set.

    Parameters
    ----------
    X_train, y_train : Training data
    X_test, y_test : Held-out test data
    n_cv_splits : Number of CV folds for hyperparameter selection

    Returns
    -------
    dict
        Trained model, metrics, and best parameters.
    """
    print("  Training Cost-Sensitive XGBoost with Asymmetric Clinical Loss...")

    y_train_np = np.asarray(y_train).astype(int)
    y_test_np = np.asarray(y_test).astype(int)

    # Hyperparameter candidates (focused grid for custom objective)
    param_candidates = [
        {"n_estimators": 200, "max_depth": 4, "learning_rate": 0.05, "subsample": 0.8, "colsample_bytree": 0.8, "reg_alpha": 0.1, "reg_lambda": 1.0},
        {"n_estimators": 300, "max_depth": 5, "learning_rate": 0.03, "subsample": 0.8, "colsample_bytree": 0.8, "reg_alpha": 0.05, "reg_lambda": 1.5},
        {"n_estimators": 200, "max_depth": 5, "learning_rate": 0.05, "subsample": 0.9, "colsample_bytree": 0.9, "reg_alpha": 0.0, "reg_lambda": 1.0},
        {"n_estimators": 150, "max_depth": 3, "learning_rate": 0.1, "subsample": 0.8, "colsample_bytree": 1.0, "reg_alpha": 0.1, "reg_lambda": 1.0},
        {"n_estimators": 250, "max_depth": 4, "learning_rate": 0.05, "subsample": 0.85, "colsample_bytree": 0.85, "reg_alpha": 0.05, "reg_lambda": 1.2},
    ]

    skf = StratifiedKFold(n_splits=n_cv_splits, shuffle=True, random_state=42)

    best_score = -1.0
    best_params = None

    for params in param_candidates:
        fold_recalls = []

        for train_idx, val_idx in skf.split(X_train, y_train_np):
            X_tr, X_val = X_train[train_idx], X_train[val_idx]
            y_tr, y_val = y_train_np[train_idx], y_train_np[val_idx]

            model = XGBClassifier(
                objective=asymmetric_clinical_obj,
                num_class=3,
                disable_default_eval_metric=True,
                random_state=42,
                n_jobs=-1,
                use_label_encoder=False,
                **params
            )
            model.fit(X_tr, y_tr, verbose=False)

            y_pred_val = model.predict(X_val)

            # Optimize for High-Risk Recall (class 2)
            hr_mask = (y_val == 2)
            if hr_mask.sum() > 0:
                hr_recall = (y_pred_val[hr_mask] == 2).sum() / hr_mask.sum()
            else:
                hr_recall = 0.0
            fold_recalls.append(hr_recall)

        mean_recall = np.mean(fold_recalls)
        if mean_recall > best_score:
            best_score = mean_recall
            best_params = params

    print(f"  Best CV High-Risk Recall: {best_score:.4f}")
    print(f"  Best Params: {best_params}")

    # Train final model with best params on full training set
    final_model = XGBClassifier(
        objective=asymmetric_clinical_obj,
        num_class=3,
        disable_default_eval_metric=True,
        random_state=42,
        n_jobs=-1,
        use_label_encoder=False,
        **best_params
    )
    final_model.fit(X_train, y_train_np, verbose=False)

    # Evaluate on test set
    metrics = evaluate_model(
        model=final_model,
        X_test=X_test,
        y_test=y_test_np,
        model_name="Cost-Sensitive XGBoost"
    )

    print(f"  Test Accuracy: {metrics['accuracy']:.4f}")
    print(f"  Test HR-Recall: {metrics['high_risk_recall']:.4f}")

    return {
        "model": final_model,
        "best_params": best_params,
        "metrics": metrics,
        "feature_importance": final_model.feature_importances_,
        "cost_matrix": COST_MATRIX.tolist()
    }
