# src/explainability_shap.py

import os
import joblib
import pandas as pd
import numpy as np
import shap
import matplotlib.pyplot as plt
from pathlib import Path
from xgboost import XGBClassifier

from src.data_loader import load_and_validate_data
from src.preprocessing import preprocess_pipeline
from src.config import FEATURE_COLUMNS, CLASS_MAPPING


def run_shap_analysis():
    print("\n--- Running SHAP Explainability Analysis ---")
    
    # 1. Load Data & Preprocessing
    df = load_and_validate_data()
    X_train, X_test, y_train, y_test, scaler, _ = preprocess_pipeline(df)
    
    # Transform back to DataFrame for better SHAP plots
    X_test_df = pd.DataFrame(X_test, columns=FEATURE_COLUMNS)
    
    # 2. Load the best XGBoost Model
    model_path = "results/models/xgboost.json"
    if not os.path.exists(model_path):
        print(f"Error: Model not found at {model_path}. Please run training pipeline first.")
        return

    model = XGBClassifier()
    model.load_model(model_path)
    
    # 3. Initialize SHAP Explainer
    # Use TreeExplainer for XGBoost
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test_df)
    
    print(f"  SHAP values type: {type(shap_values)}")
    
    # 4. Handle Multi-class outputs (List vs 3D Array)
    high_risk_idx = CLASS_MAPPING["High Risk"]
    
    # Multi-class SHAP handling
    if isinstance(shap_values, list):
        # Older versions of SHAP or specific models return a list of arrays
        sv_high_risk = shap_values[high_risk_idx]
    elif isinstance(shap_values, np.ndarray) and len(shap_values.shape) == 3:
        # Newer versions of SHAP on multi-class often return (samples, features, classes)
        # We want Class 2 (High Risk)
        sv_high_risk = shap_values[:, :, high_risk_idx]
    else:
        # Fallback or Explanation object
        try:
            # Check if it's an Explanation object (SHAP >= 0.36)
            if hasattr(shap_values, "values"):
                sv_high_risk = shap_values.values[:, :, high_risk_idx]
            else:
                sv_high_risk = shap_values
        except:
            sv_high_risk = shap_values

    # Final shape check to avoid AssertionError in beeswarm
    print(f"  Processed SHAP shape for High Risk: {sv_high_risk.shape}")
    
    # 5. Generate & Save SHAP Summary Plot
    plt.figure(figsize=(10, 6))
    shap.summary_plot(
        sv_high_risk, 
        X_test_df, 
        show=False, 
        plot_type="dot"
    )
    plt.title("SHAP Summary Plot (High-Risk Classification)")
    
    save_path = "../latex_papers/paper1/figs/shap_high_risk_summary.pdf"
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, bbox_inches='tight')
    plt.close()
    print(f"  SHAP Summary Plot saved to {save_path}")

    # 6. Generate & Save SHAP Dependence Plot (BS vs Age Interaction)
    # Requested for research novelty claim
    plt.figure(figsize=(8, 5))
    shap.dependence_plot(
        "BS", 
        sv_high_risk, 
        X_test_df, 
        interaction_index="Age", 
        show=False
    )
    save_path_dep = "../latex_papers/paper1/figs/shap_dependence_bs_age.pdf"
    plt.savefig(save_path_dep, bbox_inches='tight')
    plt.close()
    print(f"  SHAP Dependence Plot saved to {save_path_dep}")


if __name__ == "__main__":
    run_shap_analysis()
