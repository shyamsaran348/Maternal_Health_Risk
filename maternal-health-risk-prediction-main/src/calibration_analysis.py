# src/calibration_analysis.py

import os
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss
from xgboost import XGBClassifier

from src.data_loader import load_and_validate_data
from src.preprocessing import preprocess_pipeline
from src.voting_ensemble import soft_vote_predict_proba
from src.utils import load_sklearn_model


def run_calibration_analysis():
    print("\n--- Running Calibration Analysis ---")
    
    # 1. Load Data
    df = load_and_validate_data()
    _, X_test, _, y_test, _, _ = preprocess_pipeline(df)
    
    # Calculate sample size for annotation
    n_high_risk = (y_test == 2).sum()
    
    # 2. Load Models
    rf = load_sklearn_model("results/models/random_forest.joblib")
    et = load_sklearn_model("results/models/extra_trees.joblib")
    xgb = XGBClassifier()
    xgb.load_model("results/models/xgboost.json")
    
    weights = np.load("results/models/voting_weights.npy")
    models = [rf, et, xgb]
    is_neural_net = [False, False, False]
    
    # 3. Get Probabilities for High Risk (Class 2)
    rf_probs = rf.predict_proba(X_test)[:, 2]
    xgb_probs = xgb.predict_proba(X_test)[:, 2]
    ensemble_probs_all = soft_vote_predict_proba(models, X_test, is_neural_net, weights)
    ensemble_probs = ensemble_probs_all[:, 2]
    
    y_test_binary = (y_test == 2).astype(int)
    
    # 4. Generate Calibration Curves
    plt.figure(figsize=(10, 8))
    
    # Perfect calibration line
    plt.plot([0, 1], [0, 1], "k--", label="Perfect Calibration (Ideal)")
    
    results_summary = []
    
    for probs, name, color in zip(
        [rf_probs, xgb_probs, ensemble_probs], 
        ["Random Forest", "XGBoost", "Soft Voting Ensemble"],
        ["blue", "red", "green"]
    ):
        prob_true, prob_pred = calibration_curve(y_test_binary, probs, n_bins=8) # Lowered bins due to small samples
        
        # Brier Score
        bs = brier_score_loss(y_test_binary, probs)
        results_summary.append(f"{name}: Brier Score = {bs:.4f}")
        
        plt.plot(prob_pred, prob_true, "s-", label=f"{name} (BS={bs:.4f})", color=color)
        print(f"  {name}: BS = {bs:.4f}")

    # Add annotation about sample size to explain variance (jaggedness)
    plt.annotate(
        f"Note: Reliability diagram variance attributed to small test sample size\n(N={n_high_risk} High Risk cases). Brier score provides the more stable metric.",
        xy=(0.05, 0.05), xycoords='axes fraction',
        bbox=dict(boxstyle="round,pad=0.3", fc="yellow", alpha=0.2),
        fontsize=9
    )

    plt.xlabel("Mean Predicted Probability")
    plt.ylabel("Fraction of Positives (Actual Outcome)")
    plt.title("Clinical Reliability Diagram (Calibration Analysis - High Risk)")
    plt.legend(loc="upper left")
    plt.grid(True, linestyle="--", alpha=0.7)
    
    # Save to Paper 1 figures
    save_path = "../latex_papers/paper1/figs/calibration_curve.pdf"
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, bbox_inches='tight')
    plt.close()
    print(f"  Calibration Curve with annotations saved to {save_path}")


if __name__ == "__main__":
    run_calibration_analysis()
