# src/train_pipeline.py

import pandas as pd
import numpy as np
import os

from src.data_loader import load_and_validate_data
from src.preprocessing import preprocess_pipeline
from src.baseline_models import train_all_baselines
from src.tree_models import train_random_forest, train_extra_trees
from src.boosting_models import train_xgboost
from src.mlp_model import train_mlp
from src.stacking_ensemble import train_stacking_ensemble
from src.voting_ensemble import evaluate_voting_ensemble, optimize_voting_weights
from src.threshold_optimization import tune_high_risk_threshold
from src.utils import save_metrics, save_sklearn_model


def run_training_pipeline():
    # ============================
    # Phase 1: Load & validate
    # ============================
    print("\n--- Phase 1: Loading & Validating Data ---")
    df = load_and_validate_data()

    # ============================
    # Phase 2: Preprocessing
    # ============================
    print("\n--- Phase 2: Preprocessing ---")
    X_train, X_test, y_train, y_test, scaler, class_weights = preprocess_pipeline(df)
    
    # Save the scaler (Crucial for downstream analysis scripts)
    os.makedirs("results/models", exist_ok=True)
    save_sklearn_model(scaler, "results/models/scaler.joblib")
    print("  Scaler saved to results/models/scaler.joblib")

    # ============================
    # Phase 3: Baseline models
    # ============================
    print("\n--- Phase 3: Training Baseline Models ---")
    baseline_results = train_all_baselines(X_train, y_train, X_test, y_test)

    # ============================
    # Phase 4: Strong ML models
    # ============================
    print("\n--- Phase 4: Training Strong Tree-Based Models ---")
    rf_results = train_random_forest(X_train, y_train, X_test, y_test)
    et_results = train_extra_trees(X_train, y_train, X_test, y_test)
    xgb_results = train_xgboost(X_train, y_train, X_test, y_test)

    # ============================
    # Phase 5: MLP
    # ============================
    print("\n--- Phase 5: Training MLP Neural Network ---")
    mlp_results = train_mlp(X_train, y_train, X_test, y_test, class_weights)

    # ============================
    # Phase 6: Soft Voting Ensemble (RF + XGB + ET)
    # ============================
    print("\n--- Phase 6: Optimizing Soft Voting Ensemble ---")
    ensemble_member_results = [rf_results, et_results, xgb_results]
    ensemble_models = [r["model"] for r in ensemble_member_results]
    is_neural_net = [False, False, False] # Trees are not NNs

    # Optimize weights via CV
    best_weights, best_cv_score = optimize_voting_weights(
        models=ensemble_models,
        X_train=X_train,
        y_train=y_train,
        is_neural_net=is_neural_net,
        n_splits=5
    )
    print(f"  Best Weights: {best_weights}")

    voting_results = evaluate_voting_ensemble(
        models=ensemble_models,
        X_test=X_test,
        y_test=y_test,
        is_neural_net=is_neural_net,
        weights=best_weights,
        model_name="Soft Voting Ensemble"
    )
    
    # Save best weights
    np.save("results/models/voting_weights.npy", best_weights)

    # ============================
    # Phase 7: Stacking Ensemble
    # ============================
    print("\n--- Phase 7: Training Stacking Ensemble ---")
    base_models = [rf_results["model"], xgb_results["model"], mlp_results["model"]]
    nn_flags = [False, False, True]

    stacking_results = train_stacking_ensemble(
        base_models=base_models,
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        is_neural_net=nn_flags
    )

    # ============================
    # Phase 8: Threshold Optimization (on Voting Ensemble)
    # ============================
    print("\n--- Phase 8: High-Risk Threshold Optimization ---")
    # Using Soft Voting probas as they are more calibrated
    voting_probs = voting_results["probabilities"]
    threshold_results = tune_high_risk_threshold(
        probs=voting_probs,
        y_true=y_test,
        thresholds=np.arange(0.25, 0.55, 0.05)
    )

    threshold_summary = []
    for r in threshold_results:
        threshold_summary.append({
            "threshold": r["threshold"],
            "macro_f1": r["macro_f1"],
            "high_risk_recall": r["high_risk_recall"]
        })

    # Save threshold tuning results
    pd.DataFrame(threshold_summary).to_csv(
        "results/metrics/ensemble_threshold_optimization.csv",
        index=False
    )

    # ============================
    # Phase 9: Save All Artifacts
    # ============================
    print("\n--- Phase 9: Saving Metrics & Models ---")
    
    metrics_to_save = {
        "random_forest": rf_results["metrics"],
        "extra_trees": et_results["metrics"],
        "xgboost": xgb_results["metrics"],
        "mlp": mlp_results["metrics"],
        "voting_ensemble": voting_results,
        "stacking_ensemble": stacking_results["metrics"]
    }

    for name, m in metrics_to_save.items():
        # Remove numpy arrays or large items for JSON safety if necessary
        # voting_results has a 'probabilities' key which is large, remove it for JSON
        if "probabilities" in m:
            m = m.copy()
            del m["probabilities"]
        save_metrics(m, f"results/metrics/{name}.json")

    # Save Models
    save_sklearn_model(rf_results["model"], "results/models/random_forest.joblib")
    save_sklearn_model(et_results["model"], "results/models/extra_trees.joblib")
    xgb_results["model"].save_model("results/models/xgboost.json")
    mlp_results["model"].save("results/models/mlp.keras")
    save_sklearn_model(stacking_results["meta_model"], "results/models/stacking_meta.joblib")

    # ============================
    # Phase 10: Final Summary
    # ============================
    summary = []
    for name, m in metrics_to_save.items():
        summary.append({
            "model": m["model"],
            "accuracy": m["accuracy"],
            "high_risk_recall": m["high_risk_recall"]
        })

    pd.DataFrame(summary).to_csv("results/metrics/summary.csv", index=False)
    print("\nTraining Pipeline Complete. Summary saved to results/metrics/summary.csv")

    return {
        "random_forest": rf_results,
        "extra_trees": et_results,
        "xgboost": xgb_results,
        "mlp": mlp_results,
        "voting": voting_results,
        "stacking": stacking_results
    }


if __name__ == "__main__":
    run_training_pipeline()
