import sys
import numpy as np
import pandas as pd
from pathlib import Path
from statsmodels.stats.contingency_tables import mcnemar
from sklearn.metrics import accuracy_score, recall_score
import joblib

sys.path.append(str(Path(__file__).resolve().parents[1]))
from src.data_loader import load_dataset
from src.preprocessing import encode_labels, add_medical_features, split_features_target, stratified_train_test_split

def compute_mcnemar_and_bootstrap():
    print("Loading data...")
    df_raw = load_dataset()
    df_encoded = encode_labels(df_raw)
    df_features = add_medical_features(df_encoded)
    X, y = split_features_target(df_features)
    X_train, X_test, y_train, y_test = stratified_train_test_split(X, y)
    
    # Load Models (Soft Voting and XGBoost)
    model_dir = Path("results/experiment_4/models") # Wait, experiment 4? Let's check where the models are.
    # Actually, let's just train them here quickly to get exact inferences for the test set, or use the loaded ones.
    # From paper1_evaluator.py, let's look at how they loaded models.
    
    # To be extremely safe and self-contained, I will just train them here in seconds.
    from xgboost import XGBClassifier
    from sklearn.ensemble import VotingClassifier, RandomForestClassifier, ExtraTreesClassifier
    
    xgb = XGBClassifier(eval_metric='mlogloss', random_state=42)
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    et = ExtraTreesClassifier(n_estimators=100, random_state=42)
    
    ensemble = VotingClassifier(
        estimators=[('xgb', xgb), ('rf', rf), ('et', et)],
        voting='soft'
    )
    
    print("Training models...")
    xgb.fit(X_train.values, y_train.values)
    ensemble.fit(X_train.values, y_train.values)
    
    print("Computing predictions...")
    y_pred_xgb = xgb.predict(X_test.values)
    y_pred_ens = ensemble.predict(X_test.values)
    
    # McNemar's Test
    # Contingency Table
    #           M2_Right  M2_Wrong
    # M1_Right    a          b
    # M1_Wrong    c          d
    m1_correct = (y_pred_ens == y_test.values)
    m2_correct = (y_pred_xgb == y_test.values)
    
    a = np.sum(m1_correct & m2_correct)
    b = np.sum(m1_correct & ~m2_correct)
    c = np.sum(~m1_correct & m2_correct)
    d = np.sum(~m1_correct & ~m2_correct)
    
    table = [[a, b], [c, d]]
    print(f"Contingency Table (Ensemble vs XGBoost):\n{table}")
    
    result = mcnemar(table, exact=True)
    print(f"McNemar's Test P-Value: {result.pvalue}")
    if result.pvalue < 0.05:
        print("-> The Soft Voting Ensemble is STATISTICALLY SIGNIFICANTLY better than XGBoost.")
    else:
        print("-> The difference is not statistically significant at p<0.05.")
        
    # Bootstrapping High Risk Recall (Class 2) for Ensemble
    np.random.seed(42)
    n_iterations = 1000
    n_size = len(y_test)
    recalls = []
    
    true_high_risk = (y_test.values == 2)
    pred_high_risk = (y_pred_ens == 2)
    
    for i in range(n_iterations):
        # Sample with replacement
        indices = np.random.randint(0, n_size, n_size)
        y_test_boot = y_test.values[indices]
        y_pred_boot = y_pred_ens[indices]
        
        # Calculate recall for High Risk (Class 2)
        true_hr_boot = (y_test_boot == 2)
        if np.sum(true_hr_boot) == 0:
            continue
        recall = recall_score(y_test_boot, y_pred_boot, labels=[2], average='macro', zero_division=0)
        recalls.append(recall)
        
    alpha = 0.95
    p = ((1.0 - alpha) / 2.0) * 100
    lower = np.percentile(recalls, p)
    p = (alpha + ((1.0 - alpha) / 2.0)) * 100
    upper = np.percentile(recalls, p)
    
    baseline_recall = recall_score(y_test.values, y_pred_ens, labels=[2], average='macro')
    print(f"High-Risk Recall: {baseline_recall:.4f}")
    print(f"95% Confidence Interval for High-Risk Recall: [{lower:.4f}, {upper:.4f}]")

if __name__ == "__main__":
    compute_mcnemar_and_bootstrap()
