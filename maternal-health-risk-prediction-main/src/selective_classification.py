# src/selective_classification.py
# Selective Classification with Formal Abstention Mechanism

import numpy as np
import pandas as pd
from typing import Dict
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

from src.config import CLASS_MAPPING

CLASS_NAMES = {v: k.replace(" Risk", "") for k, v in CLASS_MAPPING.items()}


def classify_with_rejection(
    pred_sets: np.ndarray,
    y_pred_point: np.ndarray,
    y_test: np.ndarray,
    ensemble_probs: np.ndarray = None,
) -> Dict:
    """
    Selective classification using conformal prediction sets.

    Decision Rules:
    ---------------
    1. Singleton set → Model predicts the single class confidently
    2. Multi-class set containing High → Emergency escalation + Human review
    3. Multi-class set {Low, Mid} → Scheduled follow-up + Human review
    4. Empty set → Automatic escalation to human (model abstains)

    A prediction is "accepted" only if the conformal set is a singleton.
    All other cases trigger abstention (deferral to clinician).

    Parameters
    ----------
    pred_sets : np.ndarray
        Boolean conformal prediction sets, shape (n_samples, n_classes)
    y_pred_point : np.ndarray
        Point predictions from the ensemble, shape (n_samples,)
    y_test : np.ndarray
        True labels
    ensemble_probs : np.ndarray, optional
        Ensemble probability outputs, shape (n_samples, n_classes)

    Returns
    -------
    dict
        Selective classification metrics and triage breakdown.
    """
    print("\n  Running Selective Classification (Reject Option)...")

    y_test_np = np.asarray(y_test).astype(int)
    n_samples = len(y_test_np)

    set_sizes = pred_sets.sum(axis=1)

    # ==========================================
    # Categorize each prediction
    # ==========================================
    decisions = []
    for i in range(n_samples):
        classes_in_set = set(np.where(pred_sets[i])[0])
        size = len(classes_in_set)

        if size == 0:
            # Empty set: extreme uncertainty
            decisions.append({
                "action": "ABSTAIN",
                "triage": "EMERGENCY_ESCALATION",
                "reason": "Empty conformal set — maximum uncertainty",
                "predicted": None,
                "confident": False
            })
        elif size == 1:
            # Singleton: confident prediction
            predicted_class = classes_in_set.pop()
            decisions.append({
                "action": "PREDICT",
                "triage": _get_triage_action(predicted_class),
                "reason": f"Singleton set {{{CLASS_NAMES[predicted_class]}}}",
                "predicted": predicted_class,
                "confident": True
            })
        else:
            # Multi-class set: abstain but apply safety rules
            if 2 in classes_in_set:
                # High risk is in the set → emergency escalation
                triage = "EMERGENCY_ESCALATION"
                reason = f"High Risk in set — precautionary escalation"
            elif classes_in_set == {0, 1}:
                triage = "SCHEDULED_FOLLOWUP"
                reason = "Low-Mid ambiguity — scheduled follow-up"
            else:
                triage = "HUMAN_REVIEW"
                reason = f"Multi-class uncertainty — clinician review"

            decisions.append({
                "action": "ABSTAIN",
                "triage": triage,
                "reason": reason,
                "predicted": None,
                "confident": False
            })

    # ==========================================
    # Compute Selective Classification Metrics
    # ==========================================
    confident_mask = np.array([d["confident"] for d in decisions])
    abstain_mask = ~confident_mask

    n_predicted = confident_mask.sum()
    n_abstained = abstain_mask.sum()
    coverage = n_predicted / n_samples * 100

    # Selective accuracy: accuracy only on cases where model chose to predict
    if n_predicted > 0:
        confident_preds = np.array([d["predicted"] for d in decisions if d["confident"]])
        confident_true = y_test_np[confident_mask]
        selective_accuracy = accuracy_score(confident_true, confident_preds) * 100

        # Selective per-class metrics
        prec, rec, f1, sup = precision_recall_fscore_support(
            confident_true, confident_preds, labels=[0, 1, 2], zero_division=0
        )
        selective_hr_recall = rec[2] * 100 if sup[2] > 0 else None
    else:
        selective_accuracy = None
        selective_hr_recall = None
        prec, rec, f1, sup = None, None, None, None

    # ==========================================
    # Triage Breakdown
    # ==========================================
    triage_counts = {}
    for d in decisions:
        t = d["triage"]
        triage_counts[t] = triage_counts.get(t, 0) + 1

    # ==========================================
    # Safety Analysis: What happens to abstained cases?
    # ==========================================
    abstained_true = y_test_np[abstain_mask] if n_abstained > 0 else np.array([])
    high_risk_in_abstained = (abstained_true == 2).sum() if len(abstained_true) > 0 else 0

    # Of the high-risk patients that were abstained, how many got emergency escalation?
    hr_escalated = sum(
        1 for i, d in enumerate(decisions)
        if y_test_np[i] == 2 and d["action"] == "ABSTAIN" and d["triage"] == "EMERGENCY_ESCALATION"
    )

    # ==========================================
    # Print Summary
    # ==========================================
    print(f"\n  Selective Classification Summary:")
    print(f"  Total samples:        {n_samples}")
    print(f"  Predicted (accepted): {n_predicted} ({coverage:.1f}%)")
    print(f"  Abstained (deferred): {n_abstained} ({100-coverage:.1f}%)")
    print(f"  Selective Accuracy:   {selective_accuracy:.2f}%" if selective_accuracy else "  Selective Accuracy: N/A")
    if selective_hr_recall is not None:
        print(f"  Selective HR-Recall:  {selective_hr_recall:.2f}%")

    print(f"\n  Triage Breakdown:")
    for action, count in sorted(triage_counts.items()):
        print(f"    {action}: {count} ({count/n_samples*100:.1f}%)")

    print(f"\n  Safety Analysis (Abstained Cases):")
    print(f"    High-Risk patients in abstained set: {high_risk_in_abstained}")
    print(f"    Of those, escalated to emergency:    {hr_escalated}")

    return {
        "coverage": coverage,
        "selective_accuracy": selective_accuracy,
        "selective_hr_recall": selective_hr_recall,
        "n_predicted": int(n_predicted),
        "n_abstained": int(n_abstained),
        "triage_counts": triage_counts,
        "high_risk_in_abstained": int(high_risk_in_abstained),
        "hr_escalated": int(hr_escalated),
        "decisions": decisions,
        "per_class_selective": {
            "precision": prec.tolist() if prec is not None else None,
            "recall": rec.tolist() if rec is not None else None,
            "f1": f1.tolist() if f1 is not None else None,
            "support": sup.tolist() if sup is not None else None,
        }
    }


def _get_triage_action(predicted_class: int) -> str:
    """Map predicted class to clinical triage action."""
    if predicted_class == 2:
        return "EMERGENCY_REFERRAL"
    elif predicted_class == 1:
        return "SCHEDULED_FOLLOWUP"
    else:
        return "ROUTINE_MONITORING"


def generate_selective_report(
    selective_results: Dict,
    conformal_results: Dict,
    alpha: float = 0.10
) -> pd.DataFrame:
    """
    Generate a summary report comparing full vs selective classification.

    Returns
    -------
    pd.DataFrame
        Comparison table suitable for inclusion in the paper.
    """
    cp_data = conformal_results["per_alpha"][alpha]

    report = pd.DataFrame([
        {
            "Evaluation Mode": "Full Prediction (Standard)",
            "Coverage": "100%",
            "Accuracy": f"N/A (see main results)",
            "Avg Conformal Set Size": f"{cp_data['avg_set_size']:.2f}",
        },
        {
            "Evaluation Mode": "Selective (Reject Option)",
            "Coverage": f"{selective_results['coverage']:.1f}%",
            "Accuracy": f"{selective_results['selective_accuracy']:.2f}%" if selective_results['selective_accuracy'] else "N/A",
            "Avg Conformal Set Size": "1.00 (singletons only)",
        }
    ])

    return report
