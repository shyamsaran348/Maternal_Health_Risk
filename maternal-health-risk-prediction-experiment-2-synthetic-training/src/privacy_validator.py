import sys
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

sys.path.append(str(Path(__file__).resolve().parents[1]))
from src.data_loader import load_dataset
from src.preprocessing import encode_labels, add_medical_features, split_features_target, stratified_train_test_split
from src.synthetic_generator import generate_synthetic_dataset

def compute_privacy_metrics():
    print("Loading data for Privacy Verification...")
    df_raw = load_dataset()
    df_encoded = encode_labels(df_raw)
    df_features = add_medical_features(df_encoded)
    
    X, y = split_features_target(df_features)
    X_train, X_test, y_train, y_test = stratified_train_test_split(X, y)
    
    # Generate SMOTE
    print("Generating SMOTE data...")
    X_train_smote, y_train_smote = generate_synthetic_dataset(X_train.values, y_train.values, target_per_class=1500, random_state=42)
    
    # Scale Data
    scaler = StandardScaler()
    X_real_scaled = scaler.fit_transform(X_train.values)
    X_synth_scaled = scaler.transform(X_train_smote)
    
    print("Computing Distance to Closest Record (DCR)...")
    # For every synthetic record, find the closest real record
    nn = NearestNeighbors(n_neighbors=1, metric='euclidean')
    nn.fit(X_real_scaled)
    
    distances, _ = nn.kneighbors(X_synth_scaled)
    
    # A distance of 0 means the synthetic sample is an EXACT COPY of a real patient
    # This would be a massive privacy violation (memorization).
    
    exact_copies = np.sum(distances == 0)
    avg_dcr = np.mean(distances)
    min_dcr = np.min(distances[distances > 0]) if np.any(distances > 0) else 0
    percentile_5th = np.percentile(distances, 5)
    
    print(f"Total Synthetic Samples: {len(X_train_smote)}")
    print(f"Exact Copies (Privacy Violations): {exact_copies}")
    print(f"Average DCR: {avg_dcr:.4f}")
    print(f"Minimum Non-Zero DCR: {min_dcr:.4f}")
    print(f"5th Percentile DCR: {percentile_5th:.4f}")
    
    if exact_copies == 0:
        print("-> Privacy Verified: 0% exact copies generated. SMOTE produced strictly novel mathematical bounds.")
    else:
        print(f"-> WARNING: {exact_copies} exact copies found out of {len(X_train_smote)}.")

if __name__ == "__main__":
    compute_privacy_metrics()
