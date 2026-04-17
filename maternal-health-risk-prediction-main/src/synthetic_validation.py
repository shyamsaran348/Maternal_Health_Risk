# src/synthetic_validation.py

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.spatial.distance import jensenshannon, cdist
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from src.config import FEATURE_COLUMNS, CLASS_MAPPING


def compute_js_divergence(real_df, synth_df, features):
    """
    Compute JS Divergence between real and synthetic data distributions per feature.
    """
    js_results = {}
    for feat in features:
        min_val = min(real_df[feat].min(), synth_df[feat].min())
        max_val = max(real_df[feat].max(), synth_df[feat].max())
        
        real_hist, _ = np.histogram(real_df[feat], bins=20, range=(min_val, max_val), density=True)
        synth_hist, _ = np.histogram(synth_df[feat], bins=20, range=(min_val, max_val), density=True)
        
        p = real_hist + 1e-10
        q = synth_hist + 1e-10
        js_div = jensenshannon(p, q)
        js_results[feat] = js_div
    return js_results


def compute_dcr_analysis(real_df, synth_df):
    """
    Compute Distance to Closest Record (DCR) to quantify privacy risk.
    """
    scaler = StandardScaler()
    vitals = FEATURE_COLUMNS[:6]
    
    real_data = scaler.fit_transform(real_df[vitals])
    synth_data = scaler.transform(synth_df[vitals])
    
    # Compute Euclidean distance to nearest neighbor
    distances = cdist(synth_data, real_data, metric='euclidean')
    min_distances = np.min(distances, axis=1)
    
    collisions = np.sum(min_distances < 1e-6)
    perc_collisions = (collisions / len(synth_data)) * 100
    
    results = {
        "avg_dcr": np.mean(min_distances),
        "median_dcr": np.median(min_distances),
        "collisions": int(collisions),
        "collision_percentage": perc_collisions
    }
    return results


def run_synthetic_validation():
    print("\n--- Running Synthetic Data Validation ---")
    
    # 1. Load Data
    real_df = pd.read_csv("data/maternal_health.csv")
    synth_path = "data/maternal_health_synthetic_smote.csv"
    
    if not os.path.exists(synth_path):
        print(f"  Error: Synthetic data not found at {synth_path}.")
        return

    synth_df = pd.read_csv(synth_path)
    
    # 2. Correlation Similarity heatmaps
    print("  Generating Correlation Similarity figures...")
    real_corr = real_df[FEATURE_COLUMNS[:6]].corr()
    synth_corr = synth_df[FEATURE_COLUMNS[:6]].corr()
    
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    sns.heatmap(real_corr, annot=True, cmap="coolwarm", fmt=".2f", ax=axes[0], vmin=-1, vmax=1)
    axes[0].set_title("Real Data Correlation")
    sns.heatmap(synth_corr, annot=True, cmap="coolwarm", fmt=".2f", ax=axes[1], vmin=-1, vmax=1)
    axes[1].set_title("Synthetic Data Correlation")
    plt.tight_layout()
    plt.savefig("../latex_papers/paper2/figs/correlation_similarity.pdf", bbox_inches='tight')
    plt.close()

    # Correlation Difference
    diff_corr = (real_corr - synth_corr).abs()
    vmax_val = max(0.15, diff_corr.max().max() * 1.1)
    plt.figure(figsize=(10, 8))
    sns.heatmap(diff_corr, annot=True, cmap="Reds", fmt=".3f", vmax=vmax_val)
    plt.title(f"Absolute Correlation Shift (vmax={vmax_val:.3f})")
    plt.savefig("../latex_papers/paper2/figs/correlation_difference.pdf", bbox_inches='tight')
    plt.close()
    
    # 3. PCA Overlap Plot
    print("  Generating PCA Overlap Plot...")
    scaler = StandardScaler()
    combined_feats = pd.concat([real_df[FEATURE_COLUMNS[:6]], synth_df[FEATURE_COLUMNS[:6]]])
    scaler.fit(combined_feats)
    
    real_scaled = scaler.transform(real_df[FEATURE_COLUMNS[:6]])
    synth_scaled = scaler.transform(synth_df[FEATURE_COLUMNS[:6]])
    
    pca = PCA(n_components=2)
    real_pca = pca.fit_transform(real_scaled)
    synth_pca = pca.transform(synth_scaled)
    
    plt.figure(figsize=(10, 8))
    plt.scatter(synth_pca[:,0], synth_pca[:,1], alpha=0.3, label="Synthetic (SMOTE)", color="orange", s=15)
    plt.scatter(real_pca[:,0], real_pca[:,1], alpha=0.7, label="Real Data", color="blue", s=25, edgecolors='white', linewidth=0.5)
    plt.title("PCA Feature Space Overlap (Real vs Synthetic)")
    plt.legend()
    plt.savefig("../latex_papers/paper2/figs/pca_high_risk_overlap.pdf", bbox_inches='tight')
    plt.close()

    # 4. Distributional Distance (JS Divergence)
    print("  Calculating JS Divergence...")
    js_divs = compute_js_divergence(real_df, synth_df, FEATURE_COLUMNS[:6])
    results = []
    for feat, div in js_divs.items():
        interpretation = "Excellent" if div < 0.05 else "Good" if div < 0.10 else "Moderate"
        results.append({"Feature": feat, "JS Divergence": f"{div:.4f}", "Status": interpretation})
    pd.DataFrame(results).to_csv("results/metrics/synthetic_js_divergence_table.csv", index=False)

    # 5. Privacy Analysis (DCR)
    print("  Calculating Privacy Metrics (DCR)...")
    dcr_results = compute_dcr_analysis(real_df, synth_df)
    pd.DataFrame([dcr_results]).to_csv("results/metrics/privacy_analysis.csv", index=False)
    
    print(f"  Collision Percentage: {dcr_results['collision_percentage']:.2f}%")
    print("  Validation Metrics Saved to results/metrics/")


if __name__ == "__main__":
    run_synthetic_validation()
