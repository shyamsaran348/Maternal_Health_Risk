# src/plot_correlation_heatmap.py

import os
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from pathlib import Path

# Fix for paths
import sys
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from src.data_loader import load_and_validate_data
from src.preprocessing import add_medical_features

def main():
    print("--- Generating Feature Correlation Heatmap ---")
    
    # 1. Load Data
    df = load_and_validate_data()
    
    # 2. Add Engineered Features
    df = add_medical_features(df)
    
    # Select only numeric features for correlation
    numeric_df = df.select_dtypes(include=['number'])
    
    # Remove Target from correlation if desired, or keep to show impact
    # Let's map RiskLevel to numbers if not already done for correlation
    if 'RiskLevel' in numeric_df.columns:
        # Check mapping
        pass
    else:
        from src.config import CLASS_MAPPING
        df['RiskLevel_Num'] = df['RiskLevel'].map(CLASS_MAPPING)
        numeric_df['RiskLevel'] = df['RiskLevel_Num']

    # Compute Correlation
    corr = numeric_df.corr()
    
    # 3. Plotting
    plt.figure(figsize=(10, 8))
    
    # Create mask for upper triangle
    import numpy as np
    mask = np.triu(np.ones_like(corr, dtype=bool))
    
    sns.heatmap(
        corr, 
        mask=mask,
        annot=True, 
        fmt=".2f", 
        cmap='coolwarm', 
        square=True, 
        linewidths=.5,
        cbar_kws={"shrink": .8},
        annot_kws={"size": 10}
    )
    
    plt.title('Clinical Feature Correlation Matrix', fontsize=14, pad=20)
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    
    # Save to paper figs
    save_path = PROJECT_ROOT.parent / "latex_papers" / "paper1" / "figs" / "feature_correlation.pdf"
    os.makedirs(save_path.parent, exist_ok=True)
    plt.savefig(save_path, bbox_inches='tight', dpi=300)
    plt.close()
    
    print(f"Correlation Heatmap saved to {save_path}")

if __name__ == "__main__":
    main()
