# experiments/run_experiments.py

from src.train_pipeline import run_training_pipeline


if __name__ == "__main__":
    results = run_training_pipeline()

    print("\n=== FINAL RESULTS SUMMARY ===\n")

    for model_name, output in results.items():
        if "metrics" in output:
            print(f"{model_name.upper()}")
            print("Accuracy:", output["metrics"]["accuracy"])
            print("High Risk Recall:", output["metrics"]["high_risk_recall"])
            print("-" * 40)
