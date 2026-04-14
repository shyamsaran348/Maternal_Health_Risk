import pandas as pd
import numpy as np
import time

from collections import Counter
import os
from tqdm import tqdm

from src.data_loader import load_and_validate_data
from src.preprocessing import preprocess_pipeline, compute_class_weights
from src.baseline_models import train_all_baselines
from src.tree_models import train_random_forest
from src.boosting_models import train_xgboost
from src.mlp_model import train_mlp
from src.additional_models import (
    train_extra_trees, train_gradient_boosting, train_svm,
    train_hist_gradient_boosting, train_lightgbm,
)
from src.stacking_ensemble import train_stacking_ensemble
from src.voting_ensemble import soft_vote_evaluate, optimize_voting_weights
from src.hierarchical_classifier import train_hierarchical_classifier
from src.threshold_optimization import tune_high_risk_threshold
from src.synthetic_generator import generate_synthetic_dataset
from src.utils import save_metrics, save_sklearn_model

from src.config import FEATURE_COLUMNS, TARGET_COLUMN, CLASS_MAPPING


def _train_and_save(X_train_used, y_train_used, X_test, y_test, class_weights, result_dir, exp_label=""):
    """
    Core training loop: 8 individual models + stacking + voting + hierarchical.
    Shows a tqdm progress bar for each training step.
    """
    os.makedirs(f"{result_dir}/metrics", exist_ok=True)
    os.makedirs(f"{result_dir}/models", exist_ok=True)

    total_steps = 12  # 8 models + hierarchical + stacking + soft_vote + weighted_vote
    pbar = tqdm(total=total_steps, desc=f"  {exp_label}", unit="model",
                bar_format="{l_bar}{bar:30}{r_bar}", ncols=100)

    # ============================
    # Phase 3: Baseline models
    # ============================
    baseline_results = train_all_baselines(
        X_train_used, y_train_used, X_test, y_test
    )

    # ============================
    # Phase 4: Strong ML models (8 individual models)
    # ============================
    t0 = time.time()
    pbar.set_postfix_str("Random Forest")
    rf_results = train_random_forest(
        X_train_used, y_train_used, X_test, y_test
    )
    pbar.update(1)
    pbar.set_postfix_str(f"RF={rf_results['metrics']['accuracy']:.3f}")

    pbar.set_postfix_str("Extra Trees")
    et_results = train_extra_trees(
        X_train_used, y_train_used, X_test, y_test
    )
    pbar.update(1)
    pbar.set_postfix_str(f"ET={et_results['metrics']['accuracy']:.3f}")

    pbar.set_postfix_str("XGBoost")
    xgb_results = train_xgboost(
        X_train_used, y_train_used, X_test, y_test
    )
    pbar.update(1)
    pbar.set_postfix_str(f"XGB={xgb_results['metrics']['accuracy']:.3f}")

    pbar.set_postfix_str("Gradient Boosting")
    gbc_results = train_gradient_boosting(
        X_train_used, y_train_used, X_test, y_test
    )
    pbar.update(1)
    pbar.set_postfix_str(f"GBC={gbc_results['metrics']['accuracy']:.3f}")

    pbar.set_postfix_str("HistGradientBoosting")
    hgb_results = train_hist_gradient_boosting(
        X_train_used, y_train_used, X_test, y_test
    )
    pbar.update(1)
    pbar.set_postfix_str(f"HGB={hgb_results['metrics']['accuracy']:.3f}")

    pbar.set_postfix_str("LightGBM")
    lgbm_results = train_lightgbm(
        X_train_used, y_train_used, X_test, y_test
    )
    pbar.update(1)
    pbar.set_postfix_str(f"LGBM={lgbm_results['metrics']['accuracy']:.3f}")

    pbar.set_postfix_str("SVM (Calibrated)")
    svm_results = train_svm(
        X_train_used, y_train_used, X_test, y_test
    )
    pbar.update(1)
    pbar.set_postfix_str(f"SVM={svm_results['metrics']['accuracy']:.3f}")

    pbar.set_postfix_str("MLP Neural Net")
    mlp_results = train_mlp(
        X_train_used, y_train_used, X_test, y_test, class_weights
    )
    pbar.update(1)
    pbar.set_postfix_str(f"MLP={mlp_results['metrics']['accuracy']:.3f}")

    # ============================
    # Phase 6: Hierarchical Cascade Classifier
    # ============================
    pbar.set_postfix_str("Hierarchical Cascade")
    hier_results = train_hierarchical_classifier(
        X_train_used, y_train_used, X_test, y_test
    )
    pbar.update(1)
    pbar.set_postfix_str(f"Hier={hier_results['metrics']['accuracy']:.3f}")

    # ============================
    # Phase 7: Stacking Ensemble (6 tree-based models)
    # ============================
    pbar.set_postfix_str("Stacking Ensemble")
    tree_models = [
        rf_results["model"],
        et_results["model"],
        xgb_results["model"],
        gbc_results["model"],
        hgb_results["model"],
        lgbm_results["model"],
    ]
    tree_nn_flags = [False, False, False, False, False, False]

    stacking_results = train_stacking_ensemble(
        base_models=tree_models,
        X_train=X_train_used,
        y_train=y_train_used,
        X_test=X_test,
        y_test=y_test,
        is_neural_net=tree_nn_flags
    )
    pbar.update(1)
    pbar.set_postfix_str(f"Stack={stacking_results['metrics']['accuracy']:.3f}")

    # ============================
    # Phase 8: Soft Voting Ensemble (equal weights)
    # ============================
    pbar.set_postfix_str("Soft Voting")
    soft_vote_metrics = soft_vote_evaluate(
        models=tree_models,
        X_test=X_test,
        y_test=y_test,
        is_neural_net=tree_nn_flags,
        weights=None,
        model_name="Soft Voting (Equal)",
    )
    pbar.update(1)
    pbar.set_postfix_str(f"SoftV={soft_vote_metrics['accuracy']:.3f}")

    # ============================
    # Phase 9: Weighted Voting (optimized weights)
    # ============================
    pbar.set_postfix_str("Weighted Voting")
    best_weights, best_cv = optimize_voting_weights(
        models=tree_models,
        X_train=X_train_used,
        y_train=y_train_used,
        is_neural_net=tree_nn_flags,
        n_splits=5,
        weight_steps=3,
    )
    weighted_vote_metrics = soft_vote_evaluate(
        models=tree_models,
        X_test=X_test,
        y_test=y_test,
        is_neural_net=tree_nn_flags,
        weights=best_weights,
        model_name="Weighted Voting",
    )
    pbar.update(1)
    elapsed = time.time() - t0
    pbar.set_postfix_str(f"Done in {elapsed:.0f}s")
    pbar.close()

    # ============================
    # Phase 10: Threshold Optimization (on XGBoost)
    # ============================
    print("\n=== THRESHOLD OPTIMIZATION (XGBoost) ===")
    xgb_probs = xgb_results["model"].predict_proba(X_test)
    threshold_results = tune_high_risk_threshold(
        probs=xgb_probs,
        y_true=y_test,
        thresholds=np.arange(0.25, 0.55, 0.05)
    )
    pd.DataFrame(threshold_results).to_csv(
        f"{result_dir}/metrics/xgboost_thresholds.csv", index=False
    )

    # ============================
    # Save metrics
    # ============================
    all_model_results = {
        "random_forest": rf_results,
        "extra_trees": et_results,
        "xgboost": xgb_results,
        "gradient_boosting": gbc_results,
        "hist_gradient_boosting": hgb_results,
        "lightgbm": lgbm_results,
        "svm": svm_results,
        "mlp": mlp_results,
        "hierarchical": hier_results,
        "stacking": stacking_results,
        "soft_voting": {"metrics": soft_vote_metrics},
        "weighted_voting": {"metrics": weighted_vote_metrics},
    }

    for name, res in all_model_results.items():
        save_metrics(res["metrics"], f"{result_dir}/metrics/{name}.json")

    # ============================
    # Save summary CSV
    # ============================
    summary = []
    for name, res in all_model_results.items():
        summary.append({"model": res["metrics"]["model"], **res["metrics"]})
    pd.DataFrame(summary).to_csv(f"{result_dir}/metrics/summary.csv", index=False)

    # ============================
    # Save trained models
    # ============================
    save_sklearn_model(rf_results["model"], f"{result_dir}/models/random_forest.joblib")
    save_sklearn_model(et_results["model"], f"{result_dir}/models/extra_trees.joblib")
    xgb_results["model"].save_model(f"{result_dir}/models/xgboost.json")
    save_sklearn_model(gbc_results["model"], f"{result_dir}/models/gradient_boosting.joblib")
    save_sklearn_model(hgb_results["model"], f"{result_dir}/models/hist_gradient_boosting.joblib")
    save_sklearn_model(lgbm_results["model"], f"{result_dir}/models/lightgbm.joblib")
    save_sklearn_model(svm_results["model"], f"{result_dir}/models/svm.joblib")
    mlp_results["model"].save(f"{result_dir}/models/mlp.keras")
    save_sklearn_model(stacking_results["meta_model"], f"{result_dir}/models/stacking_meta.joblib")

    # ============================
    # Print summary table
    # ============================
    print("\n  +-----------------------------+----------+")
    print("  | Model                       | Accuracy |")
    print("  +-----------------------------+----------+")
    for name, res in all_model_results.items():
        m = res["metrics"]
        acc = m["accuracy"]
        mname = m["model"][:27].ljust(27)
        print(f"  | {mname} | {acc:.4f}   |")
    print("  +-----------------------------+----------+")

    # Find best
    best_name = max(all_model_results, key=lambda k: all_model_results[k]["metrics"]["accuracy"])
    best_acc = all_model_results[best_name]["metrics"]["accuracy"]
    print(f"\n  * Best model: {all_model_results[best_name]['metrics']['model']} -> {best_acc:.4f}")

    return all_model_results


def run_training_pipeline():
    """
    Run Experiment 1 (Real->Real), Experiment 2 (SMOTE->Real), Experiment 3 (CTGAN->Real).
    """

    # ============================
    # Phase 1: Load & validate real data
    # ============================
    df = load_and_validate_data()

    # ============================
    # Phase 2: Preprocessing
    # ============================
    X_train, X_test, y_train, y_test, scaler, class_weights = preprocess_pipeline(df)

    all_results = {}

    # ==============================================================
    # EXPERIMENT 1: Real -> Real (baseline)
    # ==============================================================
    print("\n" + "=" * 60)
    print("   EXPERIMENT 1: REAL DATA -> REAL TESTING (BASELINE)")
    print("=" * 60)
    print(f"  Train samples: {X_train.shape[0]}  |  Test samples: {X_test.shape[0]}")

    exp1_results = _train_and_save(
        X_train, y_train, X_test, y_test,
        class_weights, "results/experiment_1",
        exp_label="Exp1 Real->Real"
    )
    all_results["experiment_1"] = exp1_results

    # ==============================================================
    # EXPERIMENT 2: SMOTE Synthetic -> Real
    # ==============================================================
    print("\n" + "=" * 60)
    print("   EXPERIMENT 2: SMOTE SYNTHETIC -> REAL TESTING")
    print("=" * 60)

    X_synth, y_synth = generate_synthetic_dataset(
        X_train, y_train,
        target_per_class=1500,
        random_state=42
    )

    # Save the generated synthetic data as CSV
    synth_save_dir = "data"
    os.makedirs(synth_save_dir, exist_ok=True)
    inv_class_map = {v: k for k, v in CLASS_MAPPING.items()}
    synth_df = pd.DataFrame(X_synth, columns=FEATURE_COLUMNS)
    synth_df[TARGET_COLUMN] = [inv_class_map[int(c)] for c in y_synth]
    synth_df.to_csv(f"{synth_save_dir}/maternal_health_synthetic_smote.csv", index=False)
    print(f"  Synthetic CSV saved -> {synth_save_dir}/maternal_health_synthetic_smote.csv")

    synth_class_weights = compute_class_weights(pd.Series(y_synth))

    print(f"  Real test samples: {X_test.shape[0]}")
    print(f"  SMOTE training samples: {X_synth.shape[0]}")
    print(f"  SMOTE class distribution: {dict(Counter(y_synth))}")

    exp2_results = _train_and_save(
        X_synth, y_synth, X_test, y_test,
        synth_class_weights, "results/experiment_2",
        exp_label="Exp2 SMOTE->Real"
    )
    all_results["experiment_2"] = exp2_results

    # ==============================================================
    # EXPERIMENT 3: CTGAN Synthetic -> Real
    # ==============================================================
    print("\n" + "=" * 60)
    print("   EXPERIMENT 3: CTGAN SYNTHETIC -> REAL TESTING")
    print("=" * 60)

    from src.ctgan_generator import CTGANSyntheticGenerator
    from src.config import CTGAN_EPOCHS, CTGAN_BATCH_SIZE, CTGAN_RANDOM_STATE

    ctgan_gen = CTGANSyntheticGenerator(
        epochs=CTGAN_EPOCHS,
        batch_size=CTGAN_BATCH_SIZE,
        random_state=CTGAN_RANDOM_STATE,
    )

    # Assign feature names so the generated DataFrame columns are correct
    ctgan_gen.feature_names = FEATURE_COLUMNS

    print("  Fitting CTGAN per-class synthesizers (this may take a few minutes)...")
    ctgan_gen.fit(X_train, y_train)

    # Generate 1500 per class to match SMOTE experiment
    samples_per_class = {cls: 1500 for cls in sorted(set(y_train))}
    X_ctgan, y_ctgan = ctgan_gen.generate(samples_per_class)

    # Save generated data
    inv_class_map = {v: k for k, v in CLASS_MAPPING.items()}
    ctgan_df = pd.DataFrame(X_ctgan, columns=FEATURE_COLUMNS)
    ctgan_df[TARGET_COLUMN] = [inv_class_map[int(c)] for c in y_ctgan]
    ctgan_df.to_csv("data/maternal_health_synthetic_ctgan.csv", index=False)
    print(f"  CTGAN CSV saved -> data/maternal_health_synthetic_ctgan.csv")

    ctgan_class_weights = compute_class_weights(pd.Series(y_ctgan))

    print(f"  Real test samples: {X_test.shape[0]}")
    print(f"  CTGAN training samples: {X_ctgan.shape[0]}")
    print(f"  CTGAN class distribution: {dict(Counter(y_ctgan))}")

    exp3_results = _train_and_save(
        X_ctgan, y_ctgan, X_test, y_test,
        ctgan_class_weights, "results/experiment_3",
        exp_label="Exp3 CTGAN->Real"
    )
    all_results["experiment_3"] = exp3_results

    return all_results
