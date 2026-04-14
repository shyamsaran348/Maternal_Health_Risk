# src/train_pipeline.py

import pandas as pd
import numpy as np

from src.data_loader import load_and_validate_data
from src.preprocessing import preprocess_pipeline
from src.baseline_models import train_all_baselines
from src.tree_models import train_random_forest
from src.boosting_models import train_xgboost
from src.mlp_model import train_mlp
from src.stacking_ensemble import train_stacking_ensemble
from src.threshold_optimization import tune_high_risk_threshold
from src.utils import save_metrics, save_sklearn_model


def run_training_pipeline():
    # ============================
    # Phase 1: Load & validate
    # ============================
    df = load_and_validate_data()

    # ============================
    # Phase 2: Preprocessing
    # ============================
    X_train, X_test, y_train, y_test, scaler, class_weights = preprocess_pipeline(df)

    # ============================
    # Phase 3: Baseline models
    # ============================
    baseline_results = train_all_baselines(
        X_train, y_train, X_test, y_test
    )

    # ============================
    # Phase 4: Strong ML models
    # ============================
    rf_results = train_random_forest(
        X_train, y_train, X_test, y_test
    )

    xgb_results = train_xgboost(
        X_train, y_train, X_test, y_test
    )

    # ============================
    # Phase 5: MLP
    # ============================
    mlp_results = train_mlp(
        X_train, y_train, X_test, y_test, class_weights
    )

    # ============================
    # Phase 6: Stacking Ensemble
    # ============================
    base_models = [
        rf_results["model"],
        xgb_results["model"],
        mlp_results["model"]
    ]

    is_neural_net = [False, False, True]

    stacking_results = train_stacking_ensemble(
        base_models=base_models,
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        is_neural_net=is_neural_net
    )

    # ============================
    # 🔵 Phase 10B: Threshold Optimization (NEW)
    # ============================
    print("\n=== PHASE 10B: HIGH-RISK THRESHOLD OPTIMIZATION (XGBoost) ===")

    xgb_model = xgb_results["model"]

    # Get class probabilities on test set
    xgb_probs = xgb_model.predict_proba(X_test)

    threshold_results = tune_high_risk_threshold(
        probs=xgb_probs,
        y_true=y_test,
        thresholds=np.arange(0.25, 0.55, 0.05)
    )

    threshold_summary = []

    for r in threshold_results:
        print(
            f"Threshold={r['threshold']:.2f} | "
            f"Macro-F1={r['macro_f1']:.4f} | "
            f"High-Risk Recall={r['high_risk_recall']:.4f}"
        )

        threshold_summary.append({
            "threshold": r["threshold"],
            "macro_f1": r["macro_f1"],
            "high_risk_recall": r["high_risk_recall"]
        })

    # Save threshold tuning results
    pd.DataFrame(threshold_summary).to_csv(
        "results/metrics/xgboost_threshold_optimization.csv",
        index=False
    )

    # ============================
    # 🔒 SAVE METRICS (BASE MODELS)
    # ============================
    save_metrics(rf_results["metrics"], "results/metrics/random_forest.json")
    save_metrics(xgb_results["metrics"], "results/metrics/xgboost.json")
    save_metrics(mlp_results["metrics"], "results/metrics/mlp.json")
    save_metrics(stacking_results["metrics"], "results/metrics/stacking.json")

    # ============================
    # 🔒 SAVE MODELS
    # ============================
    save_sklearn_model(
        rf_results["model"],
        "results/models/random_forest.joblib"
    )

    xgb_results["model"].save_model(
        "results/models/xgboost.json"
    )

    mlp_results["model"].save(
        "results/models/mlp.keras"
    )

    save_sklearn_model(
        stacking_results["meta_model"],
        "results/models/stacking_meta.joblib"
    )

    # ============================
    # 📄 SAVE PAPER SUMMARY CSV
    # ============================
    summary = [
        {
            "model": "Random Forest",
            "accuracy": rf_results["metrics"]["accuracy"],
            "high_risk_recall": rf_results["metrics"]["high_risk_recall"]
        },
        {
            "model": "XGBoost",
            "accuracy": xgb_results["metrics"]["accuracy"],
            "high_risk_recall": xgb_results["metrics"]["high_risk_recall"]
        },
        {
            "model": "MLP",
            "accuracy": mlp_results["metrics"]["accuracy"],
            "high_risk_recall": mlp_results["metrics"]["high_risk_recall"]
        },
        {
            "model": "Stacking",
            "accuracy": stacking_results["metrics"]["accuracy"],
            "high_risk_recall": stacking_results["metrics"]["high_risk_recall"]
        }
    ]

    pd.DataFrame(summary).to_csv(
        "results/metrics/summary.csv",
        index=False
    )

    return {
        "baseline": baseline_results,
        "random_forest": rf_results,
        "xgboost": xgb_results,
        "mlp": mlp_results,
        "stacking": stacking_results,
        "threshold_optimization": threshold_summary
    }
