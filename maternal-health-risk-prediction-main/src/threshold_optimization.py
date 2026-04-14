import numpy as np
from sklearn.metrics import f1_score, confusion_matrix


def apply_custom_thresholds(probs, thresholds):
    """
    probs: ndarray of shape (n_samples, 3)
    thresholds: dict {class_index: threshold}
    """

    preds = []

    for p in probs:
        chosen = None

        for cls, thresh in thresholds.items():
            if p[cls] >= thresh:
                chosen = cls

        if chosen is None:
            chosen = np.argmax(p)

        preds.append(chosen)

    return np.array(preds)

def tune_high_risk_threshold(
    probs,
    y_true,
    thresholds=np.arange(0.25, 0.55, 0.05)
):
    results = []

    for t in thresholds:
        preds = apply_custom_thresholds(
            probs,
            thresholds={2: t}
        )

        f1 = f1_score(y_true, preds, average="macro")
        cm = confusion_matrix(y_true, preds)

        high_risk_recall = cm[2, 2] / cm[2].sum()

        results.append({
            "threshold": t,
            "macro_f1": f1,
            "high_risk_recall": high_risk_recall,
            "confusion_matrix": cm
        })

    return results
