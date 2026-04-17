# src/statistical_significance.py

import os
import joblib
import pandas as pd
import numpy as np
from statsmodels.stats.contingency_tables import mcnemar
from sklearn.metrics import recall_score, f1_score
from xgboost import XGBClassifier
from typing import Tuple

from src.data_loader import load_and_validate_data
from src.preprocessing import preprocess_pipeline
from src.voting_ensemble import soft_vote_predict_proba
from src.utils import load_sklearn_model


def run_statistical_tests():
    print("\n--- Running Statistical Significance Tests ---")
    
    # 1. Load Data
    df = load_and_validate_data()
    _, X_test, _, y_test, _, _ = preprocess_pipeline(df)
    
    # 2. Load Models
    rf = load_sklearn_model("results/models/random_forest.joblib")
    et = load_sklearn_model("results/models/extra_trees.joblib")
    
    xgb = XGBClassifier()
    xgb.load_model("results/models/xgboost.json")
    
    weights = np.load("results/models/voting_weights.npy")
    
    models = [rf, et, xgb]
    is_neural_net = [False, False, False]
    
    # 3. Get Predictions
    y_pred_xgb = xgb.predict(X_test)
    
    ensemble_probs = soft_vote_predict_proba(models, X_test, is_neural_net, weights)
    y_pred_ensemble = np.argmax(ensemble_probs, axis=1)
    
    # 4. McNemar's Test (Ensemble vs XGBoost)
    m1_correct = (y_pred_ensemble == y_test.values)
    m2_correct = (y_pred_xgb == y_test.values)
    
    a = np.sum(m1_correct & m2_correct)
    b = np.sum(m1_correct & ~m2_correct)
    c = np.sum(~m1_correct & m2_correct)
    d = np.sum(~m1_correct & ~m2_correct)
    
    table = [[a, b], [c, d]]
    print(f"  Contingency Table (Ensemble vs XGBoost):\n  {table}")
    
    result = mcnemar(table, exact=True)
    print(f"  McNemar's Test P-Value: {result.pvalue:.4f}")
    if result.pvalue < 0.05:
        print("  -> The difference is STATISTICALLY SIGNIFICANT (p < 0.05).")
    else:
        print("  -> The difference is not statistically significant.")

    # 5. Bootstrapping for High-Risk Recall Confidence Intervals
    print("\n--- Bootstrapping 95% CI for High-Risk Recall (Ensemble) ---")
    np.random.seed(42)
    n_iterations = 1000
    n_size = len(y_test)
    boot_recalls = []
    
    y_test_vals = y_test.values
    
    for i in range(n_iterations):
        indices = np.random.randint(0, n_size, n_size)
        y_test_boot = y_test_vals[indices]
        y_pred_boot = y_pred_ensemble[indices]
        
        # Calculate recall for High Risk (Class 2)
        if np.sum(y_test_boot == 2) == 0:
            continue
        recall = recall_score(y_test_boot, y_pred_boot, labels=[2], average='macro', zero_division=0)
        boot_recalls.append(recall)
        
    lower = np.percentile(boot_recalls, 2.5)
    upper = np.percentile(boot_recalls, 97.5)
    
    base_recall = recall_score(y_test_vals, y_pred_ensemble, labels=[2], average='macro')
    print(f"  Ensemble High-Risk Recall: {base_recall:.4f}")
    print(f"  95% Confidence Interval: [{lower:.4f}, {upper:.4f}]")
    
    # Save statistics results to CSV for the paper
    stats_results = {
        "mcnemar_pvalue": result.pvalue,
        "high_risk_recall_mean": base_recall,
        "high_risk_recall_ci_lower": lower,
        "high_risk_recall_ci_upper": upper
    }
    pd.DataFrame([stats_results]).to_csv("results/metrics/statistical_validation.csv", index=False)
    print(f"  Statistical validation results saved to results/metrics/statistical_validation.csv")


if __name__ == "__main__":
    run_statistical_tests()
