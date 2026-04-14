# src/hierarchical_classifier.py

"""
Hierarchical (Cascade) Classifier
==================================

Strategy:
  Stage 1 — Binary: High Risk vs Not-High-Risk
             (easy boundary, >95% accuracy expected)
  Stage 2 — Binary: Low Risk vs Mid Risk
             (hard boundary, but now focused entirely on this task)

At prediction time:
  1. Run Stage 1 on every sample
  2. Samples predicted "High" → final label = 2
  3. Remaining samples → run Stage 2 → final label ∈ {0, 1}
"""

import numpy as np
from typing import Dict, Tuple

from sklearn.ensemble import (
    GradientBoostingClassifier,
    RandomForestClassifier,
    ExtraTreesClassifier,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    roc_auc_score,
)


class HierarchicalRiskClassifier:
    """Two-stage cascade for 3-class maternal health risk."""

    def __init__(self):
        self.stage1_model = None  # Binary: High (1) vs Not-High (0)
        self.stage2_model = None  # Binary: Low (0) vs Mid (1)
        self._fitted = False

    # ------------------------------------------------------------------ #
    #  STAGE 1 — High Risk detector
    # ------------------------------------------------------------------ #
    @staticmethod
    def _make_binary_high(y):
        """Map: High-Risk (2) → 1, everything else → 0."""
        return (np.asarray(y) == 2).astype(int)

    def _train_stage1(self, X, y_binary):
        param_grid = {
            "n_estimators": [300, 500, 700],
            "max_depth": [5, 7, 10],
            "learning_rate": [0.05, 0.1],
            "subsample": [0.8, 1.0],
            "min_samples_leaf": [1, 3],
        }
        base = GradientBoostingClassifier(random_state=42)
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        grid = GridSearchCV(
            base, param_grid, scoring="accuracy", cv=cv, n_jobs=-1, verbose=0
        )
        grid.fit(X, y_binary)
        self.stage1_model = grid.best_estimator_
        acc = accuracy_score(y_binary, self.stage1_model.predict(X))
        print(f"    Stage-1 (High detector) train acc: {acc:.4f}  params: {grid.best_params_}")

    # ------------------------------------------------------------------ #
    #  STAGE 2 — Low / Mid discriminator
    # ------------------------------------------------------------------ #
    @staticmethod
    def _filter_not_high(X, y):
        """Keep only Low (0) and Mid (1) samples."""
        mask = np.asarray(y) != 2
        return X[mask], np.asarray(y)[mask]

    def _train_stage2(self, X, y):
        param_grid = {
            "n_estimators": [300, 500, 700],
            "max_depth": [5, 7, 10, None],
            "min_samples_split": [2, 5],
            "min_samples_leaf": [1, 2, 3],
            "max_features": ["sqrt", "log2", None],
        }
        base = ExtraTreesClassifier(
            class_weight="balanced", random_state=42, n_jobs=-1
        )
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        grid = GridSearchCV(
            base, param_grid, scoring="accuracy", cv=cv, n_jobs=-1, verbose=0
        )
        grid.fit(X, y)
        self.stage2_model = grid.best_estimator_
        acc = accuracy_score(y, self.stage2_model.predict(X))
        print(f"    Stage-2 (Low/Mid) train acc: {acc:.4f}  params: {grid.best_params_}")

    # ------------------------------------------------------------------ #
    #  PUBLIC API
    # ------------------------------------------------------------------ #
    def fit(self, X, y):
        y = np.asarray(y)

        # Stage 1
        y_bin_high = self._make_binary_high(y)
        self._train_stage1(X, y_bin_high)

        # Stage 2 — only Low and Mid samples
        X_lm, y_lm = self._filter_not_high(X, y)
        self._train_stage2(X_lm, y_lm)

        self._fitted = True
        return self

    def predict(self, X):
        X = np.asarray(X)
        n = X.shape[0]
        final_preds = np.zeros(n, dtype=int)

        # Stage 1: separate High from rest
        s1_preds = self.stage1_model.predict(X)
        high_mask = s1_preds == 1

        final_preds[high_mask] = 2  # High Risk

        # Stage 2: classify remaining as Low or Mid
        not_high_mask = ~high_mask
        if not_high_mask.any():
            s2_preds = self.stage2_model.predict(X[not_high_mask])
            final_preds[not_high_mask] = s2_preds

        return final_preds

    def predict_proba(self, X):
        """
        Approximate 3-class probabilities from the cascade.
        P(High) = P_stage1(High)
        P(Low)  = P_stage1(Not-High) * P_stage2(Low)
        P(Mid)  = P_stage1(Not-High) * P_stage2(Mid)
        """
        X = np.asarray(X)
        n = X.shape[0]
        proba = np.zeros((n, 3))

        p_high = self.stage1_model.predict_proba(X)[:, 1]  # P(High)
        p_not_high = 1.0 - p_high

        s2_proba = self.stage2_model.predict_proba(X)  # shape (n, 2) → [P(Low), P(Mid)]

        proba[:, 0] = p_not_high * s2_proba[:, 0]  # Low  = P(NotHigh) * P(Low|NotHigh)
        proba[:, 1] = p_not_high * s2_proba[:, 1]  # Mid  = P(NotHigh) * P(Mid|NotHigh)
        proba[:, 2] = p_high                        # High

        # Normalize
        row_sums = proba.sum(axis=1, keepdims=True)
        proba = proba / np.maximum(row_sums, 1e-10)

        return proba


def train_hierarchical_classifier(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> Dict:
    """
    Train and evaluate the hierarchical cascade classifier.
    """
    model = HierarchicalRiskClassifier()
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_test, y_pred, labels=[0, 1, 2], zero_division=0
    )
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1, 2])
    roc_auc = roc_auc_score(y_test, y_proba, multi_class="ovr")

    metrics = {
        "model": "Hierarchical Cascade",
        "accuracy": accuracy,
        "precision_per_class": precision.tolist(),
        "recall_per_class": recall.tolist(),
        "f1_per_class": f1.tolist(),
        "high_risk_recall": recall[2],
        "confusion_matrix": cm.tolist(),
        "roc_auc_ovr": roc_auc,
    }

    return {
        "model": model,
        "metrics": metrics,
    }
