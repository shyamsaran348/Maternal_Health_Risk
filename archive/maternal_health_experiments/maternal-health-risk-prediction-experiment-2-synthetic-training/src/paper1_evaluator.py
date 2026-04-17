import os
import sys
import joblib
import pandas as pd
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
import shap

from sklearn.calibration import calibration_curve
import xgboost as xgb

sys.path.append(str(Path(__file__).resolve().parents[1]))
from src.data_loader import load_dataset
from src.preprocessing import preprocess_pipeline
from src.config import TARGET_COLUMN, FEATURE_COLUMNS, CLASS_MAPPING

def run_paper1_eval():
    output_dir = "results/experiment_1/paper1_plots"
    os.makedirs(output_dir, exist_ok=True)
    
    print("Loading data...")
    # 1. Load Data
    df = load_dataset()
    X_train_scaled, X_test_scaled, y_train, y_test, scaler, class_weights = preprocess_pipeline(df)
    
    X_test_df = pd.DataFrame(X_test_scaled, columns=FEATURE_COLUMNS)

    # 2. SHAP Evaluation
    print("Generating SHAP summary for XGBoost...")
    xgb_model = xgb.XGBClassifier()
    xgb_model.load_model("results/experiment_1/models/xgboost.json")
    
    explainer = shap.TreeExplainer(xgb_model)
    shap_values = explainer.shap_values(X_test_df)
    
    # Identify which class corresponds to 'High Risk' (value = 2)
    plt.figure(figsize=(10, 8))
    # SHAP behavior changed across versions, often returns a numpy array (N, Features, Classes)
    if isinstance(shap_values, list):
        shap.summary_plot(shap_values[2], X_test_df, show=False)
    elif isinstance(shap_values, np.ndarray) and len(shap_values.shape) == 3:
        shap.summary_plot(shap_values[:, :, 2], X_test_df, show=False)
    else:
        shap.summary_plot(shap_values, X_test_df, show=False)
        
    plt.title("SHAP Feature Importance (High-Risk Predictors)", fontsize=14)
    plt.tight_layout()
    plt.savefig(f"{output_dir}/shap_high_risk_summary.pdf", dpi=300, bbox_inches='tight')
    plt.close()

    # 3. Calibration Curve
    print("Generating Calibration Curves...")
    rf_model = joblib.load("results/experiment_1/models/random_forest.joblib")
    
    rf_probs = rf_model.predict_proba(X_test_scaled)[:, 2] # Prob for High Risk
    xgb_probs = xgb_model.predict_proba(X_test_scaled)[:, 2]
    
    # Also load the extra trees to approximate soft voting
    et_model = joblib.load("results/experiment_1/models/extra_trees.joblib")
    et_probs = et_model.predict_proba(X_test_scaled)[:, 2]
    
    ensemble_probs = (rf_probs + xgb_probs + et_probs) / 3.0
    
    y_test_binary = (y_test.values == 2).astype(int)
    
    rf_y, rf_x = calibration_curve(y_test_binary, rf_probs, n_bins=8)
    ens_y, ens_x = calibration_curve(y_test_binary, ensemble_probs, n_bins=8)
    xgb_y, xgb_x = calibration_curve(y_test_binary, xgb_probs, n_bins=8)
    
    plt.figure(figsize=(7, 6))
    plt.plot([0, 1], [0, 1], "k:", label="Perfectly calibrated")
    plt.plot(ens_x, ens_y, "s-", color="#3b82f6", label="Soft Voting Ensemble")
    plt.plot(xgb_x, xgb_y, "o-", color="#9ca3af", label="XGBoost")
    plt.plot(rf_x, rf_y, "^-", color="#f59e0b", label="Random Forest")
    plt.xlabel("Mean Predicted Probability", fontsize=12)
    plt.ylabel("Fraction of Positives", fontsize=12)
    plt.title("Calibration Reliability Curve (High Risk Class)", fontsize=14)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{output_dir}/calibration_curve.pdf", dpi=300)
    plt.close()
    
    # 4. Error Analysis
    print("Performing Error Analysis for High Risk misclassifications...")
    # Using Soft Voting ensemble for error analysis
    y_pred_probs = (rf_model.predict_proba(X_test_scaled) + xgb_model.predict_proba(X_test_scaled) + et_model.predict_proba(X_test_scaled)) / 3.0
    y_pred = np.argmax(y_pred_probs, axis=1)
    
    error_indices = np.where((y_test.values == 2) & (y_pred != 2))[0]
    
    # Map index to get raw, unscaled features!
    # Because X_test_scaled lacks original real values.
    # We will pass inverse transformed
    X_test_unscaled = scaler.inverse_transform(X_test_scaled)
    test_df_results = pd.DataFrame(X_test_unscaled, columns=FEATURE_COLUMNS)
    test_df_results['True_Label'] = y_test.values
    test_df_results['Predicted_Label'] = y_pred
    test_df_results['Prediction_Prob_HighRisk'] = ensemble_probs
    
    errors_df = test_df_results.iloc[error_indices]
    
    errors_df.to_csv(f"{output_dir}/error_analysis_high_risk_fn.csv", index=False)
    print(f"Found {len(errors_df)} High-Risk false negatives. Saved to CSV.")
    print("Paper 1 Evaluation Complete!")

if __name__ == "__main__":
    run_paper1_eval()
