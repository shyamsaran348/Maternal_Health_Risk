# src/train_on_synthetic.py

import pandas as pd
import numpy as np
import os
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from src.data_loader import load_and_validate_data
from src.preprocessing import preprocess_pipeline
from src.config import FEATURE_COLUMNS, TARGET_COLUMN

def run_synthetic_utility_test():
    print("\n--- Running Synthetic-to-Real Utility Test ---")
    
    # 1. Load Real Data
    df_real = load_and_validate_data()
    _, X_test_real, _, y_test_real, _, _ = preprocess_pipeline(df_real)
    
    # 2. Load Synthetic Data (generated previously)
    synth_path = "data/maternal_health_synthetic_smote.csv"
    if not os.path.exists(synth_path):
        print("  Error: Synthetic dataset missing. Run generation first.")
        return
        
    df_synth = pd.read_csv(synth_path)
    # Map labels to match real data encoding
    from src.config import CLASS_MAPPING
    df_synth[TARGET_COLUMN] = df_synth[TARGET_COLUMN].map(CLASS_MAPPING)
    
    X_train_synth = df_synth[FEATURE_COLUMNS[:6]]
    y_train_synth = df_synth[TARGET_COLUMN]
    
    # Use only 6 raw features for X_test_real as well (to match synth features)
    # Actually, preprocess_pipeline returns all features. Let's slice.
    # We need to make sure the scaler applied to real data is consistent.
    
    # 3. Train Model
    print(f"  Training Random Forest on {len(X_train_synth)} synthetic samples...")
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X_train_synth, y_train_synth)
    
    # 4. Evaluate on Real
    # Note: We use raw features here because the synth data is raw.
    # In a real pipeline, we'd scale both. Let's do a raw-to-raw check first.
    
    # Get raw test features from real data
    real_raw_test = df_real.iloc[y_test_real.index][FEATURE_COLUMNS[:6]]
    y_pred = rf.predict(real_raw_test)
    
    acc = accuracy_score(y_test_real, y_pred)
    report = classification_report(y_test_real, y_pred, output_dict=True)
    
    print(f"  Foundational Accuracy (Synthetic -> Real): {acc:.4f}")
    print(f"  High-Risk Recall (Synthetic -> Real): {report['2']['recall']:.4f}")
    
    # Save results
    results = {
        "model": "Synthetic-Trained RF",
        "accuracy": acc,
        "high_risk_recall": report['2']['recall'],
        "precision": report['2']['precision'],
        "f1": report['2']['f1-score'],
        "report": report
    }
    import json
    os.makedirs("results/metrics", exist_ok=True)
    with open("results/metrics/synthetic_utility_results.json", "w") as f:
        json.dump(results, f, indent=4)
        
    print("  Results saved to results/metrics/synthetic_utility_results.json")

if __name__ == "__main__":
    run_synthetic_utility_test()
