# src/plot_performance_curves.py

import os
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc
from sklearn.preprocessing import label_binarize
from pathlib import Path
import xgboost as xgb

# Fix for paths when running from src/
import sys
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from src.voting_ensemble import soft_vote_predict_proba
from src.data_loader import load_and_validate_data
from src.preprocessing import preprocess_pipeline

def main():
    print("--- Generating ROC-AUC Performance Curves ---")
    
    # 1. Paths
    results_dir = PROJECT_ROOT / "results"
    models_dir = results_dir / "models"
    
    # 2. Load Models
    print("Loading ensemble components (RF, ET, XGB)...")
    try:
        rf = joblib.load(models_dir / "random_forest.joblib")
        et = joblib.load(models_dir / "extra_trees.joblib")
        
        # XGBoost
        xgb_model = xgb.XGBClassifier()
        xgb_model.load_model(str(models_dir / "xgboost.json"))
        
        # Weights (Optimized for RF, ET, XGB triplet)
        weights = np.load(models_dir / "voting_weights.npy")
        
        models = [rf, et, xgb_model]
        nn_flags = [False, False, False]
        
    except Exception as e:
        print(f"Error loading models: {e}")
        return

    # 3. Load Data & Predict
    print("Predicting on test set...")
    df = load_and_validate_data()
    _, X_test, _, y_test, _, _ = preprocess_pipeline(df)
    
    y_score = soft_vote_predict_proba(models, X_test, nn_flags, weights)
    y_test_bin = label_binarize(y_test, classes=[0, 1, 2])
    n_classes = 3
    
    # 4. Compute ROC and AUC
    fpr = dict()
    tpr = dict()
    roc_auc = dict()
    for i in range(n_classes):
        fpr[i], tpr[i], _ = roc_curve(y_test_bin[:, i], y_score[:, i])
        roc_auc[i] = auc(fpr[i], tpr[i])

    # 5. Plotting
    plt.figure(figsize=(9, 7))
    colors = ['#1f77b4', '#ff7f0e', '#d62728'] # Professional blue, orange, red
    classes = ['Low Risk', 'Mid Risk', 'High Risk']
    
    for i, color in zip(range(n_classes), colors):
        plt.plot(fpr[i], tpr[i], color=color, lw=2.5,
                 label=f'{classes[i]} (AUC = {roc_auc[i]:0.3f})')

    plt.plot([0, 1], [0, 1], 'k--', lw=1.2, alpha=0.4)
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate', fontsize=11)
    plt.ylabel('True Positive Rate', fontsize=11)
    plt.title('Receiver Operating Characteristic (ROC) - Multi-class Ensemble', fontsize=13, pad=15)
    plt.legend(loc="lower right", fontsize=10)
    plt.grid(axis='both', linestyle='--', alpha=0.3)
    
    # Save to paper figs directory
    save_path = PROJECT_ROOT.parent / "latex_papers" / "paper1" / "figs" / "roc_curves.pdf"
    os.makedirs(save_path.parent, exist_ok=True)
    plt.savefig(save_path, bbox_inches='tight', dpi=300)
    plt.close()
    
    print(f"ROC Curves successfully saved to {save_path}")

if __name__ == "__main__":
    main()
