# src/generate_enhanced_artifacts.py
# Generate publication-quality plots for the novelty upgrades

import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")

from src.data_loader import load_and_validate_data
from src.preprocessing import preprocess_pipeline
from src.voting_ensemble import soft_vote_predict_proba
from src.conformal_prediction import EnsembleWrapper, run_conformal_prediction
from src.selective_classification import classify_with_rejection
from src.utils import load_sklearn_model
from xgboost import XGBClassifier


# Publication-quality matplotlib settings
plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 12,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 9,
    "figure.dpi": 150,
})

FIGS_DIR = "../latex_papers/paper1/figs"


def ensure_figs_dir():
    os.makedirs(FIGS_DIR, exist_ok=True)


def plot_conformal_set_size_distribution(conformal_results, alpha=0.10):
    """Bar chart of conformal prediction set sizes."""
    ensure_figs_dir()

    set_sizes = conformal_results["per_alpha"][alpha]["set_sizes"]

    sizes, counts = np.unique(set_sizes, return_counts=True)
    pcts = counts / counts.sum() * 100

    fig, ax = plt.subplots(figsize=(7, 4.5))

    colors = ["#2ecc71", "#f39c12", "#e74c3c", "#95a5a6"]
    labels_map = {0: "Empty (∅)", 1: "Singleton", 2: "Doubleton", 3: "Full Set"}

    bars = ax.bar(
        [labels_map.get(s, str(s)) for s in sizes],
        pcts,
        color=[colors[min(s, 3)] for s in sizes],
        edgecolor="black",
        linewidth=0.5
    )

    # Add count labels on bars
    for bar, count, pct in zip(bars, counts, pcts):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 1,
            f"n={count}\n({pct:.1f}%)",
            ha="center", va="bottom", fontsize=10, fontweight="bold"
        )

    ax.set_ylabel("Percentage of Test Samples (%)")
    ax.set_xlabel("Conformal Prediction Set Size")
    ax.set_title(f"Distribution of Conformal Prediction Set Sizes (α={alpha})")
    ax.set_ylim(0, max(pcts) + 15)
    ax.grid(axis="y", linestyle="--", alpha=0.3)

    plt.tight_layout()
    save_path = os.path.join(FIGS_DIR, "conformal_set_sizes.pdf")
    plt.savefig(save_path, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path}")


def plot_coverage_vs_alpha(conformal_results):
    """Coverage and set size vs confidence level."""
    ensure_figs_dir()

    alphas = conformal_results["alpha_levels"]
    coverages = [conformal_results["per_alpha"][a]["coverage"] for a in alphas]
    set_sizes = [conformal_results["per_alpha"][a]["avg_set_size"] for a in alphas]
    hr_coverages = [conformal_results["per_alpha"][a]["hr_coverage"] for a in alphas]

    fig, ax1 = plt.subplots(figsize=(8, 5))

    color_cov = "#2980b9"
    color_hr = "#c0392b"
    color_set = "#27ae60"

    ax1.plot(alphas, coverages, "o-", color=color_cov, linewidth=2, markersize=8, label="Overall Coverage")
    ax1.plot(alphas, hr_coverages, "s--", color=color_hr, linewidth=2, markersize=8, label="High-Risk Coverage")

    # Add theoretical guarantee line (1-alpha)
    theoretical = [(1 - a) * 100 for a in alphas]
    ax1.plot(alphas, theoretical, "k:", linewidth=1.5, label="Theoretical Guarantee (1−α)")

    ax1.set_xlabel("Significance Level (α)")
    ax1.set_ylabel("Coverage (%)", color=color_cov)
    ax1.tick_params(axis="y", labelcolor=color_cov)
    ax1.set_ylim(70, 105)

    ax2 = ax1.twinx()
    ax2.plot(alphas, set_sizes, "D-", color=color_set, linewidth=2, markersize=7, label="Avg Set Size")
    ax2.set_ylabel("Average Set Size", color=color_set)
    ax2.tick_params(axis="y", labelcolor=color_set)
    ax2.set_ylim(0.8, 3.0)

    # Combine legends
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="center left", framealpha=0.9)

    ax1.set_title("Conformal Prediction: Coverage and Set Size vs Confidence Level")
    ax1.grid(True, linestyle="--", alpha=0.3)

    plt.tight_layout()
    save_path = os.path.join(FIGS_DIR, "conformal_coverage_vs_alpha.pdf")
    plt.savefig(save_path, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path}")


def plot_selective_accuracy_tradeoff(conformal_results, y_pred, y_test):
    """Selective accuracy vs coverage trade-off curve."""
    ensure_figs_dir()

    y_test_np = np.asarray(y_test).astype(int)

    alphas = conformal_results["alpha_levels"]
    coverages = []
    selective_accs = []

    for alpha in alphas:
        pred_sets = conformal_results["per_alpha"][alpha]["pred_sets"]
        set_sizes = pred_sets.sum(axis=1)

        # Singleton = confident prediction
        singleton_mask = (set_sizes == 1)
        if singleton_mask.sum() > 0:
            confident_preds = np.argmax(pred_sets[singleton_mask], axis=1)
            confident_true = y_test_np[singleton_mask]
            sel_acc = (confident_preds == confident_true).mean() * 100
            coverage = singleton_mask.mean() * 100
        else:
            sel_acc = 0
            coverage = 0

        coverages.append(coverage)
        selective_accs.append(sel_acc)

    fig, ax = plt.subplots(figsize=(7, 5))

    ax.plot(coverages, selective_accs, "o-", color="#8e44ad", linewidth=2.5, markersize=10, zorder=5)

    # Annotate each point with its alpha
    for i, alpha in enumerate(alphas):
        ax.annotate(
            f"α={alpha}",
            (coverages[i], selective_accs[i]),
            textcoords="offset points",
            xytext=(10, -5),
            fontsize=9,
            color="#8e44ad"
        )

    # Reference line: original full accuracy
    full_acc = (y_pred == y_test_np).mean() * 100
    ax.axhline(y=full_acc, color="gray", linestyle="--", linewidth=1, label=f"Full Accuracy ({full_acc:.1f}%)")
    ax.axvline(x=100, color="gray", linestyle=":", linewidth=1, alpha=0.5)

    ax.set_xlabel("Coverage (% of samples where model predicts)")
    ax.set_ylabel("Selective Accuracy (%)")
    ax.set_title("Accuracy-Coverage Trade-off (Selective Classification)")
    ax.legend(loc="lower left")
    ax.grid(True, linestyle="--", alpha=0.3)

    # Shade the "improvement zone"
    ax.fill_between(
        coverages, full_acc, selective_accs,
        alpha=0.15, color="#8e44ad",
        label="Accuracy gain from abstention"
    )

    plt.tight_layout()
    save_path = os.path.join(FIGS_DIR, "selective_accuracy_tradeoff.pdf")
    plt.savefig(save_path, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path}")


def plot_cost_sensitive_comparison(standard_metrics, cs_metrics):
    """Side-by-side comparison of standard vs cost-sensitive XGBoost."""
    ensure_figs_dir()

    classes = ["Low Risk", "Mid Risk", "High Risk"]
    metrics = ["Precision", "Recall", "F1"]

    std_vals = {
        "Precision": standard_metrics["precision_per_class"],
        "Recall": standard_metrics["recall_per_class"],
        "F1": standard_metrics["f1_per_class"],
    }
    cs_vals = {
        "Precision": cs_metrics["precision_per_class"],
        "Recall": cs_metrics["recall_per_class"],
        "F1": cs_metrics["f1_per_class"],
    }

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), sharey=True)

    x = np.arange(len(classes))
    width = 0.35

    for idx, metric in enumerate(metrics):
        ax = axes[idx]
        bars1 = ax.bar(x - width/2, std_vals[metric], width, label="Standard XGB", color="#3498db", edgecolor="black", linewidth=0.5)
        bars2 = ax.bar(x + width/2, cs_vals[metric], width, label="Cost-Sensitive XGB", color="#e74c3c", edgecolor="black", linewidth=0.5)

        ax.set_xlabel("Risk Class")
        ax.set_ylabel(metric)
        ax.set_title(f"Per-Class {metric}")
        ax.set_xticks(x)
        ax.set_xticklabels(classes, rotation=15)
        ax.set_ylim(0, 1.1)
        ax.legend(fontsize=8)
        ax.grid(axis="y", linestyle="--", alpha=0.3)

        # Add value labels
        for bar in bars1:
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                    f"{bar.get_height():.2f}", ha="center", va="bottom", fontsize=8)
        for bar in bars2:
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                    f"{bar.get_height():.2f}", ha="center", va="bottom", fontsize=8)

    fig.suptitle("Standard vs Cost-Sensitive XGBoost: Per-Class Comparison", fontsize=14, y=1.02)
    plt.tight_layout()
    save_path = os.path.join(FIGS_DIR, "cost_sensitive_comparison.pdf")
    plt.savefig(save_path, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path}")


def run_artifact_generation():
    """
    Generate all enhanced artifacts by reloading saved models and data.
    Should be run after the enhanced_train_pipeline completes.
    """
    print("\n" + "=" * 60)
    print("GENERATING ENHANCED PUBLICATION ARTIFACTS")
    print("=" * 60)

    # Load data
    df = load_and_validate_data()
    X_train, X_test, y_train, y_test, _, _ = preprocess_pipeline(df)
    y_train_np = np.asarray(y_train).astype(int)
    y_test_np = np.asarray(y_test).astype(int)

    # Load models
    rf = load_sklearn_model("results/models/random_forest.joblib")
    et = load_sklearn_model("results/models/extra_trees.joblib")

    # Load cost-sensitive XGBoost
    cs_xgb = XGBClassifier()
    cs_xgb.load_model("results/models/cost_sensitive_xgboost.json")

    # Load standard XGBoost
    std_xgb = XGBClassifier()
    std_xgb.load_model("results/models/xgboost.json")

    # Load weights
    enhanced_weights = np.load("results/models/enhanced_voting_weights.npy")
    enhanced_models = [rf, et, cs_xgb]
    is_nn = [False, False, False]

    # Create ensemble wrapper
    wrapper = EnsembleWrapper(enhanced_models, enhanced_weights, is_nn)
    y_pred = wrapper.predict(X_test)

    # Run conformal prediction
    conformal_results = run_conformal_prediction(
        wrapper, X_train, y_train_np, X_test, y_test_np,
        alpha_levels=[0.05, 0.10, 0.15, 0.20]
    )

    # Load metrics for comparison
    with open("results/metrics/xgboost_standard.json", "r") as f:
        std_xgb_metrics = json.load(f)
    with open("results/metrics/cost_sensitive_xgboost.json", "r") as f:
        cs_xgb_metrics = json.load(f)

    # Generate all plots
    print("\n  Generating plots...")

    plot_conformal_set_size_distribution(conformal_results, alpha=0.10)
    plot_coverage_vs_alpha(conformal_results)
    plot_selective_accuracy_tradeoff(conformal_results, y_pred, y_test_np)
    plot_cost_sensitive_comparison(std_xgb_metrics, cs_xgb_metrics)

    print("\n  All enhanced artifacts generated successfully!")


if __name__ == "__main__":
    run_artifact_generation()
