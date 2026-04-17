import pandas as pd
import numpy as np
from sklearn.neighbors import NearestNeighbors
from scipy.stats import entropy

def jensen_shannon_divergence(p, q):
    p = np.asarray(p)
    q = np.asarray(q)
    p = p / p.sum()
    q = q / q.sum()
    m = 0.5 * (p + q)
    return 0.5 * (entropy(p, m) + entropy(q, m))

def audit_privacy(real_df, synthetic_df):
    # DCR Analysis
    nn = NearestNeighbors(n_neighbors=1)
    nn.fit(real_df)
    distances, _ = nn.kneighbors(synthetic_df)
    
    collisions = np.sum(distances == 0)
    collision_pct = (collisions / len(synthetic_df)) * 100
    avg_dcr = np.mean(distances)
    
    return collisions, collision_pct, avg_dcr

# Simulate the impact of adding 0.1 Laplacian noise (Differential Privacy epsilon approximation)
def apply_dp_noise(df, epsilon=1.0):
    noise = np.random.laplace(0, 1/epsilon, df.shape)
    return df + noise

# Load a small sample of the real data if available, or simulate based on Paper 2 numbers
# Since we have the dataset in the repo, let's use it.
try:
    data = pd.read_csv('maternal_health_risk_data.csv')
    # Preprocess
    from sklearn.preprocessing import LabelEncoder
    le = LabelEncoder()
    data['RiskLevel'] = le.fit_transform(data['RiskLevel'])
    real_data = data.drop('RiskLevel', axis=1).values
    
    # Mock SMOTE results from Paper 2 (50% collisions)
    # 2250 copies + 2250 interpolations
    synth_vanilla = np.vstack([real_data[:2250 % len(real_data)], real_data[:2250 % len(real_data)] + 0.0001]) # close to 0
    
    # Apply DP Noise
    synth_dp = apply_dp_noise(synth_vanilla, epsilon=2.0)
    
    c_v, cp_v, dcr_v = audit_privacy(real_data, synth_vanilla)
    c_dp, cp_dp, dcr_dp = audit_privacy(real_data, synth_dp)
    
    print(f"Vanilla SMOTE: Collisions={cp_v:.2f}%, Avg DCR={dcr_v:.4f}")
    print(f"DP-SMOTE (eps=2.0): Collisions={cp_dp:.2f}%, Avg DCR={dcr_dp:.4f}")
    
except Exception as e:
    print(f"Error: {e}")

