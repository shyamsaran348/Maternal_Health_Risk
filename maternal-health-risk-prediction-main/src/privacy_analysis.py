# src/privacy_analysis.py

import os
import pandas as pd
import numpy as np
from scipy.spatial.distance import cdist
from src.config import FEATURE_COLUMNS

def compute_dcr():
    print("\n--- Running Distance to Closest Record (DCR) Analysis ---")
    
    # 1. Load Data
    real_path = "data/maternal_health.csv"
    synth_path = "data/maternal_health_synthetic_smote.csv"
    
    if not os.path.exists(real_path) or not os.path.exists(synth_path):
        print("  Error: Data files missing.")
        return

    real_df = pd.read_csv(real_path)
    synth_df = pd.read_csv(synth_path)
    
    # Standardize features for meaningful Euclidean distance
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler()
    
    # Use only physical vitals for distance calculation
    vitals = FEATURE_COLUMNS[:6]
    real_data = scaler.fit_transform(real_df[vitals])
    synth_data = scaler.transform(synth_df[vitals])
    
    # 2. Compute Distances
    # For each synthetic record, find the distance to the closest real record
    print(f"  Computing distances for {len(synth_data)} synthetic records against {len(real_data)} real records...")
    
    # cdist(A, B) computes distance between each row in A and each row in B
    # We take the min per row (closest real record for each synthetic)
    distances = cdist(synth_data, real_data, metric='euclidean')
    min_distances = np.min(distances, axis=1)
    
    # 3. Analyze Results
    collisions = np.sum(min_distances < 1e-6) # Perfect copies
    perc_collisions = (collisions / len(synth_data)) * 100
    
    avg_dcr = np.mean(min_distances)
    median_dcr = np.median(min_distances)
    
    print(f"  Average DCR: {avg_dcr:.4f}")
    print(f"  Median DCR: {median_dcr:.4f}")
    print(f"  Total Perfect Collisions (DCR=0.00): {collisions}")
    print(f"  Collision Percentage: {perc_collisions:.2f}%")
    
    # Save results
    results = {
        "avg_dcr": avg_dcr,
        "median_dcr": median_dcr,
        "collisions": int(collisions),
        "collision_percentage": perc_collisions
    }
    pd.DataFrame([results]).to_csv("results/metrics/privacy_analysis.csv", index=False)
    print("  Privacy analysis results saved to results/metrics/privacy_analysis.csv")

if __name__ == "__main__":
    compute_dcr()
