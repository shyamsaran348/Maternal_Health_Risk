# src/enhanced_train_pipeline.py
# Enhanced Training Pipeline Model 2.0: Calibrated Stacking & Safety-Certified

import pandas as pd
import numpy as np
import json
import os

from src.data_loader import load_and_validate_data
from src.preprocessing import preprocess_pipeline
from src.tree_models import train_random_forest, train_extra_trees
from src.boosting_models import train_xgboost, train_catboost, train_lightgbm
from src.mlp_model import train_mlp
from src.stacking_ensemble import train_calibrated_stack
from src.conformal_prediction import (
    run_conformal_prediction,
    get_conformal_prediction_sets_readable
)
from src.selective_classification import (
    classify_with_rejection,
    generate_selective_report
)
from src.utils import save_metrics, save_sklearn_model


def run_enhanced_pipeline():
    """
    Full enhanced training pipeline Model 2.0.
    Phases:
    1. Load & preprocess (Phase 2.0 FE)
    2. Train base models (RF, ET, XGB, Cat, Lgbm, MLP)
    3. Calibrated Stacking (LR Meta-learner)
    4. Conformal Prediction (Safety Certification)
    5. Selective Classification (Abstention)
    6. Save all artifacts
    """

    # ============================================================
    # Phase 1: Load & Preprocess
    # ============================================================
    print("\n" + "=" * 60)
    print("ENHANCED PIPELINE 2.0 — Phase 1: Loading & Preprocessing")
    print("=" * 60)
    df = load_and_validate_data()
    X_train, X_test, y_train, y_test, scaler, class_weights = preprocess_pipeline(df)

    os.makedirs("results/models", exist_ok=True)
    os.makedirs("results/metrics", exist_ok=True)
    save_sklearn_model(scaler, "results/models/scaler.joblib")

    y_train_np = np.asarray(y_train).astype(int)
    y_test_np = np.asarray(y_test).astype(int)

    # ============================================================
    # Phase 2: Train Base Models (Model 2.0 Suite)
    # ============================================================
    print("\n" + "=" * 60)
    print("ENHANCED PIPELINE 2.0 — Phase 2: Training Base Models")
    print("=" * 60)

    print("\n  [2.1] Random Forest")
    rf_res = train_random_forest(X_train, y_train, X_test, y_test)
    rf_res["is_nn"] = False

    print("\n  [2.2] Extra Trees")
    et_res = train_extra_trees(X_train, y_train, X_test, y_test)
    et_res["is_nn"] = False

    print("\n  [2.3] XGBoost (Optuna)")
    xgb_res = train_xgboost(X_train, y_train, X_test, y_test)
    xgb_res["is_nn"] = False

    print("\n  [2.4] CatBoost")
    cat_res = train_catboost(X_train, y_train, X_test, y_test)
    cat_res["is_nn"] = False

    print("\n  [2.5] LightGBM")
    lgbm_res = train_lightgbm(X_train, y_train, X_test, y_test)
    lgbm_res["is_nn"] = False

    print("\n  [2.6] MLP Neural Network")
    mlp_res = train_mlp(X_train, y_train, X_test, y_test, class_weights)
    mlp_res["is_nn"] = True

    # ============================================================
    # Phase 3: Calibrated Stacking Ensemble [NEW]
    # ============================================================
    print("\n" + "=" * 60)
    print("ENHANCED PIPELINE 2.0 — Phase 3: Calibrated Stacking Ensemble")
    print("=" * 60)

    base_results = [rf_res, et_res, xgb_res, cat_res, lgbm_res, mlp_res]
    stack_results = train_calibrated_stack(
        base_results, X_train, y_train, X_test, y_test
    )
    stack_model = stack_results["model"]
    
    print(f"  Stacked Accuracy: {stack_results['metrics']['accuracy']:.4f}")
    print(f"  Stacked HR-Recall: {stack_results['metrics']['high_risk_recall']:.4f}")

    # ============================================================
    # Phase 4: Conformal Prediction (Safety Certification)
    # ============================================================
    print("\n" + "=" * 60)
    print("ENHANCED PIPELINE 2.0 — Phase 4: Conformal Prediction [NEW]")
    print("=" * 60)

    # Use the STACKED model directly (it is now sklearn-compatible)
    conformal_results = run_conformal_prediction(
        ensemble_wrapper=stack_model,
        X_train=X_train,
        y_train=y_train_np,
        X_test=X_test,
        y_test=y_test_np,
        alpha_levels=[0.05, 0.10, 0.15, 0.20]
    )

    primary_alpha = 0.10
    primary_sets = conformal_results["per_alpha"][primary_alpha]["pred_sets"]
    readable_df = get_conformal_prediction_sets_readable(primary_sets, y_test_np)
    readable_df.to_csv("results/metrics/conformal_prediction_sets.csv", index=False)

    # ============================================================
    # Phase 5: Selective Classification (Abstention)
    # ============================================================
    print("\n" + "=" * 60)
    print("ENHANCED PIPELINE 2.0 — Phase 5: Selective Classification [NEW]")
    print("=" * 60)

    stack_probs = stack_model.predict_proba(X_test)
    selective_results = classify_with_rejection(
        pred_sets=primary_sets,
        y_pred_point=np.argmax(stack_probs, axis=1),
        y_test=y_test_np,
        ensemble_probs=stack_probs
    )

    selective_report = generate_selective_report(
        selective_results, conformal_results, alpha=primary_alpha
    )
    selective_report.to_csv("results/metrics/selective_classification_report.csv", index=False)

    # ============================================================
    # Phase 6: Save Artifacts
    # ============================================================
    print("\n" + "=" * 60)
    print("ENHANCED PIPELINE 2.0 — Phase 6: Saving All Artifacts")
    print("=" * 60)

    save_sklearn_model(stack_model, "results/models/calibrated_stack.joblib")

    # Save summary metrics
    summary_rows = [
        {"model": "Random Forest", "accuracy": rf_res["metrics"]["accuracy"], "high_risk_recall": rf_res["metrics"]["high_risk_recall"]},
        {"model": "CatBoost", "accuracy": cat_res["metrics"]["accuracy"], "high_risk_recall": cat_res["metrics"]["high_risk_recall"]},
        {"model": "LightGBM", "accuracy": lgbm_res["metrics"]["accuracy"], "high_risk_recall": lgbm_res["metrics"]["high_risk_recall"]},
        {"model": "XGBoost", "accuracy": xgb_res["metrics"]["accuracy"], "high_risk_recall": xgb_res["metrics"]["high_risk_recall"]},
        {"model": "Calibrated Stack", "accuracy": stack_results["metrics"]["accuracy"], "high_risk_recall": stack_results["metrics"]["high_risk_recall"]},
    ]
    pd.DataFrame(summary_rows).to_csv("results/metrics/model2.0_summary.csv", index=False)

    # Save selective summary
    selective_summary = {
        "coverage": selective_results["coverage"],
        "selective_accuracy": selective_results["selective_accuracy"],
        "selective_hr_recall": selective_results["selective_hr_recall"],
        "n_abstained": selective_results["n_abstained"],
    }
    with open("results/metrics/model2.0_selective_summary.json", "w") as f:
        json.dump(selective_summary, f, indent=2)

    print("\n  ENHANCED PIPELINE 2.0 COMPLETE")
    return stack_results


if __name__ == "__main__":
    run_enhanced_pipeline()


if __name__ == "__main__":
    run_enhanced_pipeline()
