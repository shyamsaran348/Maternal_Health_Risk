# src/synthetic_generator.py

import numpy as np
import pandas as pd
from collections import Counter
from imblearn.over_sampling import SMOTE
from src.config import FEATURE_COLUMNS, TARGET_COLUMN, CLASS_MAPPING


def generate_synthetic_dataset(
    X_train,
    y_train,
    target_per_class=1500,
    random_state=42,
):
    """
    Generate synthetic training dataset using iterative SMOTE.
    """
    X_current = np.array(X_train, dtype=np.float64)
    y_current = np.array(y_train, dtype=np.int64)

    # Iterative SMOTE to reach target_per_class
    for round_num in range(10):
        class_counts = Counter(y_current)
        if min(class_counts.values()) >= target_per_class:
            break

        sampling_strategy = {}
        for cls, count in class_counts.items():
            if count < target_per_class:
                sampling_strategy[cls] = min(count * 2, target_per_class)

        if not sampling_strategy:
            break

        min_count = min(class_counts.values())
        k = min(5, min_count - 1) if min_count > 1 else 1
        smote_scale = SMOTE(
            sampling_strategy=sampling_strategy,
            random_state=random_state + round_num,
            k_neighbors=k,
        )
        X_current, y_current = smote_scale.fit_resample(X_current, y_current)

    # Trim to exact target
    rng = np.random.RandomState(random_state)
    X_parts, y_parts = [], []

    for cls in sorted(set(y_current)):
        mask = y_current == cls
        X_cls, y_cls = X_current[mask], y_current[mask]
        if len(X_cls) > target_per_class:
            idx = rng.choice(len(X_cls), size=target_per_class, replace=False)
            X_cls, y_cls = X_cls[idx], y_cls[idx]
        X_parts.append(X_cls)
        y_parts.append(y_cls)

    X_synth = np.concatenate(X_parts)
    y_synth = np.concatenate(y_parts)

    shuffle_idx = rng.permutation(len(y_synth))
    return X_synth[shuffle_idx], y_synth[shuffle_idx]


def save_synthetic_csv(X_synth, y_synth, filepath, scaler=None):
    """
    Save synthetic data as CSV. Optional: Inverse scale if scaler provided.
    """
    if scaler:
        X_inv = scaler.inverse_transform(X_synth)
    else:
        X_inv = X_synth
        
    df = pd.DataFrame(X_inv, columns=FEATURE_COLUMNS)
    
    # Map back labels
    rev_mapping = {v: k for k, v in CLASS_MAPPING.items()}
    df[TARGET_COLUMN] = [rev_mapping[int(l)] for l in y_synth]
    
    df.to_csv(filepath, index=False)
    print(f"  Synthetic data saved to {filepath}")
