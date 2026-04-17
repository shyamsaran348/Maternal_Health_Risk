# src/top_tier_research_validation.py

import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
from sklearn.metrics import accuracy_score, recall_score, brier_score_loss
from sklearn.calibration import calibration_curve
from statsmodels.stats.contingency_tables import mcnemar
from xgboost import XGBClassifier

from src.data_loader import load_and_validate_data
from src.preprocessing import preprocess_pipeline
from src.utils import load_sklearn_model
from src.voting_ensemble import soft_vote_predict_proba

def run_top_tier_validation():
    print("\n" + "="*60)
    print("TOP-TIER RESEARCH VALIDATION: MODEL 1.0 VS 2.0")
    print("="*60)

    # 1. Load Data
    df = load_and_validate_data()
    X_train, X_test, y_train, y_test, scaler, class_weights = preprocess_pipeline(df)
    y_train_np = np.asarray(y_train).astype(int)
    y_test_np = np.asarray(y_test).astype(int)

    # 2. Load Models
    # --- Model 2.0 (Calibrated Stack) ---
    print("\n  [1] Loading Model 2.0 (Calibrated Stack)...")
    model2 = load_sklearn_model("results/models/calibrated_stack.joblib")
    
    # --- Model 1.0 (Baseline: Soft Voting Ensemble) ---
    print("\n  [2] Training Model 1.0 (Baseline Soft-Vote) for comparison...")
    from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
    from xgboost import XGBClassifier
    
    # Baseline: Default hyperparameters, no Optuna, Soft Voting
    rf_base = RandomForestClassifier(n_estimators=100, random_state=42).fit(X_train, y_train_np)
    et_base = ExtraTreesClassifier(n_estimators=100, random_state=42).fit(X_train, y_train_np)
    xgb_base = XGBClassifier(n_estimators=100, random_state=42).fit(X_train, y_train_np)
    
    base_models = [rf_base, et_base, xgb_base]
    base_is_nn = [False, False, False]
    base_weights = [0.33, 0.33, 0.33]

    # 3. Get Predictions & Probabilities
    print("  [3] Extracting Predictions & Probabilities...")
    
    # Model 1.0
    m1_probs_all = soft_vote_predict_proba(base_models, X_test, base_is_nn, base_weights)
    m1_pred = np.argmax(m1_probs_all, axis=1)
    m1_probs_hr = m1_probs_all[:, 2] # Probabilities for High Risk
    
    # Model 2.0
    m2_probs_all = model2.predict_proba(X_test)
    m2_pred = np.argmax(m2_probs_all, axis=1)
    m2_probs_hr = m2_probs_all[:, 2] # Probabilities for High Risk

    # 4. Statistical Significance (McNemar's Test)
    print("  [4] Running McNemar's Test for Statistical Significance...")
    m1_correct = (m1_pred == y_test_np)
    m2_correct = (m2_pred == y_test_np)
    
    a = np.sum(m1_correct & m2_correct)
    b = np.sum(m1_correct & ~m2_correct) # M1 correct, M2 wrong
    c = np.sum(~m1_correct & m2_correct) # M1 wrong, M2 correct
    d = np.sum(~m1_correct & ~m2_correct)
    
    table = [[a, b], [c, d]]
    mcnemar_res = mcnemar(table, exact=True)
    print(f"      P-Value: {mcnemar_res.pvalue:.4f}")

    # 5. Accuracy Comparison (Table Data)
    print("  [5] Calculating Accuracy vs. Abstention Metrics...")
    full_acc_m1 = accuracy_score(y_test_np, m1_pred)
    full_acc_m2 = accuracy_score(y_test_np, m2_pred)
    
    # Selective accuracy for M2 (loading existing primary alpha=0.10 results)
    # Using pred sets to identify singleton vs abstained
    from src.conformal_prediction import run_conformal_prediction
    
    conformal_res = run_conformal_prediction(
        ensemble_wrapper=model2, 
        X_train=X_train, 
        y_train=y_train_np, 
        X_test=X_test, 
        y_test=y_test_np, 
        alpha_levels=[0.10]
    )
    sets = conformal_res["per_alpha"][0.10]["pred_sets"]
    
    is_singleton = (sets.sum(axis=1) == 1)
    coverage = np.mean(is_singleton)
    selective_acc = accuracy_score(y_test_np[is_singleton], m2_pred[is_singleton])
    
    # 6. Generate Reliability Diagram (Calibration Curve)
    print("  [6] Generating Reliability Diagram...")
    plt.figure(figsize=(8, 7))
    plt.plot([0, 1], [0, 1], "k--", label="Perfect Calibration")
    
    y_test_binary_hr = (y_test_np == 2).astype(int)
    
    # M1 Calibration
    m1_true, m1_pred_prob = calibration_curve(y_test_binary_hr, m1_probs_hr, n_bins=10)
    m1_bs = brier_score_loss(y_test_binary_hr, m1_probs_hr)
    plt.plot(m1_pred_prob, m1_true, "s-", label=f"Model 1.0 Ensemble (BS={m1_bs:.4f})", color="gray", alpha=0.6)
    
    # M2 Calibration
    m2_true, m2_pred_prob = calibration_curve(y_test_binary_hr, m2_probs_hr, n_bins=10)
    m2_bs = brier_score_loss(y_test_binary_hr, m2_probs_hr)
    plt.plot(m2_pred_prob, m2_true, "o-", label=f"Model 2.0 Calibrated Stack (BS={m2_bs:.4f})", color="#2c3e50", linewidth=2.5)
    
    plt.xlabel("Mean Predicted Probability", fontsize=11)
    plt.ylabel("Fraction of Positives", fontsize=11)
    plt.title("Clinical Reliability Diagram: Calibration Comparison", fontsize=13)
    plt.legend(loc="upper left")
    plt.grid(True, linestyle="--", alpha=0.5)
    
    cal_path = "../latex_papers/paper1/figs/reliability_diagram.pdf"
    os.makedirs(os.path.dirname(cal_path), exist_ok=True)
    plt.savefig(cal_path, bbox_inches='tight')
    plt.close()

    # 7. Generate Uncertainty-Error Curve
    print("  [7] Generating Uncertainty-Error Profile...")
    # Error rate vs Coverage (by varying epsilon/p_value thresholds)
    # For simplicity, we vary the max_prob threshold as a proxy for uncertainty
    thresholds = np.linspace(0.4, 0.99, 20)
    error_rates = []
    coverages = []
    
    max_probs = np.max(m2_probs_all, axis=1)
    for t in thresholds:
        mask = max_probs >= t
        if np.sum(mask) == 0: continue
        coverages.append(np.mean(mask))
        error_rates.append(1 - accuracy_score(y_test_np[mask], m2_pred[mask]))
        
    plt.figure(figsize=(8, 6))
    plt.plot(coverages, error_rates, "D-", markersize=4, color="#e74c3c", linewidth=2)
    plt.xlabel("Population Coverage (Abstention Threshold)", fontsize=11)
    plt.ylabel("Empirical Error Rate", fontsize=11)
    plt.title("Selective Risk Profile: Uncertainty vs. Error", fontsize=13)
    plt.gca().invert_xaxis() # High coverage to Low coverage (left to right)
    plt.grid(True, linestyle=":", alpha=0.6)
    
    err_path = "../latex_papers/paper1/figs/uncertainty_error_curve.pdf"
    plt.savefig(err_path, bbox_inches='tight')
    plt.close()

    # 8. Clinical Simulation Data (100 Patients)
    print("  [8] Simulating Clinical Impact (100 Patients)...")
    abstention_rate = 1 - coverage
    auto_decided = int(100 * coverage)
    deferred = 100 - auto_decided
    
    # Missed high-risk in auto-decided (M2)
    hr_actual = (y_test_np == 2)
    hr_missed_total = np.sum((m2_pred != y_test_np) & (y_test_np == 2))
    hr_missed_selective = np.sum((m2_pred[is_singleton] != y_test_np[is_singleton]) & (y_test_np[is_singleton] == 2))
    
    # Ratio scaled to 100 patients
    scaling = 100 / len(y_test_np)
    hr_cases_per_100 = int(np.sum(hr_actual) * scaling)
    hr_missed_m1_per_100 = int(np.sum((m1_pred != y_test_np) & (y_test_np == 2)) * scaling)
    hr_missed_m2_full_per_100 = int(hr_missed_total * scaling)
    hr_missed_m2_sel_per_100 = int(hr_missed_selective * scaling)

    # 9. Save all results for LaTeX update
    results = {
        "mcnemar_p": float(mcnemar_res.pvalue),
        "m1_full_acc": float(full_acc_m1),
        "m2_full_acc": float(full_acc_m2),
        "m2_sel_acc": float(selective_acc),
        "m2_coverage": float(coverage),
        "m2_abstention": float(abstention_rate),
        "clinical_simulation": {
            "n_total": 100,
            "auto_decided": auto_decided,
            "deferred": deferred,
            "hr_cases": hr_cases_per_100,
            "missed_m1": hr_missed_m1_per_100,
            "missed_m2_full": hr_missed_m2_full_per_100,
            "missed_m2_selective": hr_missed_m2_sel_per_100
        }
    }
    
    with open("results/metrics/top_tier_validation.json", "w") as f:
        json.dump(results, f, indent=4)
    
    print("\n" + "="*60)
    print("TOP-TIER VALIDATION COMPLETE")
    print(f"Results saved to results/metrics/top_tier_validation.json")
    print(f"Figures saved to latex_papers/paper1/figs/")
    print("="*60)

if __name__ == "__main__":
    run_top_tier_validation()
