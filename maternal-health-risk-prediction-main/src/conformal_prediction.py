# src/conformal_prediction.py
# Conformal Prediction for Distribution-Free Coverage Guarantees

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple
from sklearn.base import BaseEstimator, ClassifierMixin
from mapie.classification import CrossConformalClassifier
from sklearn.model_selection import StratifiedKFold

from src.config import CLASS_MAPPING


# Reverse mapping: 0 -> "Low", 1 -> "Mid", 2 -> "High"
CLASS_NAMES = {v: k.replace(" Risk", "") for k, v in CLASS_MAPPING.items()}


def run_conformal_prediction(
    ensemble_wrapper: BaseEstimator,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    alpha_levels: List[float] = None,
    cv_splits: int = 5,
) -> Dict:
    """
    Apply conformal prediction to the ensemble using MAPIE.
    Uses CrossConformalClassifier to maximize data efficiency.
    """
    if alpha_levels is None:
        alpha_levels = [0.05, 0.10, 0.15, 0.20]

    print(f"  Running Cross-Conformal Prediction (CV={cv_splits})...")
    
    y_train_np = np.asarray(y_train).astype(int)
    y_test_np = np.asarray(y_test).astype(int)

    confidence_levels = [1 - a for a in alpha_levels]

    # Use CrossConformalClassifier for robust coverage
    mapie_clf = CrossConformalClassifier(
        estimator=ensemble_wrapper,
        confidence_level=confidence_levels,
        cv=cv_splits,
        conformity_score="lac",
        random_state=42,
        n_jobs=-1
    )

    # Fit and conformalize (internal CV)
    mapie_clf.fit_conformalize(X_train, y_train_np)

    # Predict with conformal sets
    y_pred, y_pred_sets = mapie_clf.predict_set(X_test)

    results = {
        "alpha_levels": alpha_levels,
        "y_pred": y_pred,
        "per_alpha": {}
    }

    print("\n  Conformal Prediction Results:")
    print(f"  {'Alpha':<8} {'Coverage':<12} {'Avg Set Size':<15} {'Singleton%':<12} {'Empty%':<10}")
    print("  " + "-" * 57)

    for i, alpha in enumerate(alpha_levels):
        # y_pred_sets shape: (n_samples, n_classes, n_alphas)
        # Note: MAPIE 1.3 might return different shapes if multiple confidence levels are used
        # Let's check the shape and handle it
        if len(y_pred_sets.shape) == 3:
            pred_sets = y_pred_sets[:, :, i]  # (n_samples, n_classes) boolean
        else:
            pred_sets = y_pred_sets # for single alpha case

        # Metrics
        set_sizes = pred_sets.sum(axis=1)
        avg_set_size = set_sizes.mean()
        singleton_pct = (set_sizes == 1).mean() * 100
        empty_pct = (set_sizes == 0).mean() * 100

        # Coverage: true label is in the prediction set
        coverage = np.mean([
            pred_sets[j, y_test_np[j]]
            for j in range(len(y_test_np))
        ]) * 100

        # High-Risk specific coverage
        hr_mask = y_test_np == 2
        if hr_mask.sum() > 0:
            hr_coverage = np.mean([
                pred_sets[j, 2]
                for j in range(len(y_test_np)) if y_test_np[j] == 2
            ]) * 100
        else:
            hr_coverage = 0.0

        # Per-class set size analysis
        per_class_set_size = {}
        for cls in [0, 1, 2]:
            cls_mask = y_test_np == cls
            if cls_mask.sum() > 0:
                per_class_set_size[CLASS_NAMES[cls]] = float(set_sizes[cls_mask].mean())

        results["per_alpha"][alpha] = {
            "coverage": coverage,
            "avg_set_size": avg_set_size,
            "singleton_pct": singleton_pct,
            "empty_pct": empty_pct,
            "hr_coverage": hr_coverage,
            "per_class_set_size": per_class_set_size,
            "pred_sets": pred_sets,
            "set_sizes": set_sizes
        }

        print(f"  {alpha:<8.2f} {coverage:<12.2f} {avg_set_size:<15.3f} {singleton_pct:<12.1f} {empty_pct:<10.1f}")

    return results


def get_conformal_prediction_sets_readable(
    pred_sets: np.ndarray,
    y_test: np.ndarray
) -> pd.DataFrame:
    """
    Convert boolean prediction sets to human-readable format.

    Parameters
    ----------
    pred_sets : np.ndarray
        Boolean array, shape (n_samples, n_classes)
    y_test : np.ndarray
        True labels

    Returns
    -------
    pd.DataFrame
        DataFrame with columns: True_Label, Prediction_Set, Set_Size, Covered
    """
    records = []
    for i in range(len(y_test)):
        classes_in_set = [CLASS_NAMES[c] for c in range(3) if pred_sets[i, c]]
        set_str = "{" + ", ".join(classes_in_set) + "}" if classes_in_set else "{∅}"
        covered = pred_sets[i, int(y_test[i])]
        records.append({
            "True_Label": CLASS_NAMES[int(y_test[i])],
            "Prediction_Set": set_str,
            "Set_Size": int(pred_sets[i].sum()),
            "Covered": bool(covered)
        })

    return pd.DataFrame(records)
