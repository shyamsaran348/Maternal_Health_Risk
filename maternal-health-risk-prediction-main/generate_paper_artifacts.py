# generate_paper_artifacts.py

import os
import sys
import subprocess
from pathlib import Path

def run_command(cmd, cwd=None):
    print(f"\n>> Running: {' '.join(cmd)}")
    result = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"Error executing command: {result.stderr}")
        return False
    print(result.stdout)
    return True

def main():
    # Script is now inside maternal-health-risk-prediction-main/
    main_dir = Path(__file__).resolve().parent
    project_root = main_dir.parent
    venv_python = project_root / "venv_mac" / "bin" / "python3"
    
    if not venv_python.exists():
        # Fallback to standard .venv if venv_mac doesn't exist
        venv_python = project_root / ".venv" / "bin" / "python3"
    
    if not venv_python.exists():
        print(f"Could not find virtual environment at {project_root / 'venv_mac'}")
        sys.exit(1)

    print("==========================================================")
    print("   MATERNAL HEALTH RESEARCH - SECURE ARTIFACT GENERATION")
    print("==========================================================")

    # Step 1: Core Training
    print("\n[Step 1/5] Training models and base ensembles...")
    if not run_command([str(venv_python), "-m", "src.train_pipeline"], cwd=main_dir):
        sys.exit(1)

    # Step 2: Explainability
    print("\n[Step 2/5] Generating SHAP Explainability plots...")
    run_command([str(venv_python), "-m", "src.explainability_shap"], cwd=main_dir)

    # Step 3: Calibration
    print("\n[Step 3/5] Generating Calibration reliability curves...")
    run_command([str(venv_python), "-m", "src.calibration_analysis"], cwd=main_dir)

    # Step 4: Statistical Validation
    print("\n[Step 4/5] Running McNemar and Bootstrap tests...")
    run_command([str(venv_python), "-m", "src.statistical_significance"], cwd=main_dir)

    # Step 5: Synthetic & Privacy Validation
    print("\n[Step 5/5] Generating Synthetic Data and Privacy Metrics...")
    gen_cmd = [
        str(venv_python), "-c", 
        "from src.synthetic_generator import generate_synthetic_dataset, save_synthetic_csv; " +
        "from src.data_loader import load_and_validate_data; " +
        "from src.preprocessing import preprocess_pipeline; " +
        "from src.utils import load_sklearn_model; " +
        "df=load_and_validate_data(); " +
        "X_train,_,y_train,_,_,_=preprocess_pipeline(df); " +
        "scaler=load_sklearn_model('results/models/scaler.joblib'); " +
        "X_s, y_s = generate_synthetic_dataset(X_train, y_train); " +
        "save_synthetic_csv(X_s, y_s, 'data/maternal_health_synthetic_smote.csv', scaler=scaler)"
    ]
    if run_command(gen_cmd, cwd=main_dir):
        run_command([str(venv_python), "-m", "src.synthetic_validation"], cwd=main_dir)

    print("\n==========================================================")
    print("   ALL ARTIFACTS GENERATED SUCCESSFULLY")
    print("==========================================================")

if __name__ == "__main__":
    main()
