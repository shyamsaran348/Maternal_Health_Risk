import numpy as np
from collections import Counter
from imblearn.over_sampling import SMOTE


def generate_synthetic_dataset(
    X_train,
    y_train,
    target_per_class=1500,
    random_state=42,
):
    """
    Generate synthetic training dataset using iterative SMOTE.
    
    Uses pure SMOTE which preserves inter-feature correlations
    since it interpolates between real data points.

    Parameters
    ----------
    X_train : array-like
        Real training features (scaled).
    y_train : array-like
        Real training labels.
    target_per_class : int
        Desired samples per class in the final dataset.
    random_state : int
        Random seed.

    Returns
    -------
    X_synth, y_synth : np.ndarray
    """
    X_current = np.array(X_train, dtype=np.float64)
    y_current = np.array(y_train, dtype=np.int64)

    class_counts = Counter(y_current)
    print(f"  Original class distribution: {dict(class_counts)}")
    print(f"  Target per class: {target_per_class}")

    # ---- Round 1: SMOTE to balance classes ----
    smote = SMOTE(random_state=random_state, k_neighbors=5)
    X_current, y_current = smote.fit_resample(X_current, y_current)
    class_counts = Counter(y_current)
    print(f"  After SMOTE balance: {dict(class_counts)}")

    # ---- Round 2+: Iterative SMOTE to scale up ----
    for round_num in range(15):
        class_counts = Counter(y_current)
        if min(class_counts.values()) >= target_per_class:
            print(f"  Target reached after {round_num} scaling rounds")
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
            random_state=random_state + round_num + 1,
            k_neighbors=k,
        )
        X_current, y_current = smote_scale.fit_resample(X_current, y_current)

    # ---- Trim to exact target_per_class ----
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

    # Shuffle
    shuffle_idx = rng.permutation(len(y_synth))
    X_synth, y_synth = X_synth[shuffle_idx], y_synth[shuffle_idx]

    print(f"  Final synthetic dataset: {X_synth.shape[0]} samples, distribution: {dict(Counter(y_synth))}")
    return X_synth, y_synth
