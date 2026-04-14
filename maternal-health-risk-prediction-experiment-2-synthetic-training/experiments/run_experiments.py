# experiments/run_experiments.py

from src.train_pipeline import run_training_pipeline


if __name__ == "__main__":
    all_results = run_training_pipeline()

    print("\n" + "=" * 70)
    print("                  FINAL RESULTS COMPARISON")
    print("=" * 70)

    for exp_name, exp_results in all_results.items():
        print(f"\n--- {exp_name.upper().replace('_', ' ')} ---")
        print(f"  {'Model':<28s}  {'Accuracy':>8s}  {'HR Recall':>9s}  {'ROC-AUC':>7s}")
        print(f"  {'-'*28}  {'-'*8}  {'-'*9}  {'-'*7}")

        sorted_models = sorted(
            exp_results.items(),
            key=lambda x: x[1]["metrics"]["accuracy"],
            reverse=True,
        )
        for model_name, output in sorted_models:
            m = output["metrics"]
            acc = m["accuracy"]
            hr = m.get("high_risk_recall", 0.0)
            roc = m.get("roc_auc_ovr", 0.0)
            print(f"  {m['model']:<28s}  {acc:8.4f}  {hr:9.4f}  {roc:7.4f}")
        print()

    # Overall best
    overall_best_acc = 0
    overall_best_name = ""
    overall_best_exp = ""
    for exp_name, exp_results in all_results.items():
        for model_name, output in exp_results.items():
            acc = output["metrics"]["accuracy"]
            if acc > overall_best_acc:
                overall_best_acc = acc
                overall_best_name = output["metrics"]["model"]
                overall_best_exp = exp_name

    print("=" * 70)
    print(f"  OVERALL BEST: {overall_best_name} ({overall_best_exp}) → {overall_best_acc:.4f}")
    print("=" * 70)