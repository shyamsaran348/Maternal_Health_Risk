# src/config.py

from pathlib import Path

# =========================
# Project paths
# =========================
PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = PROJECT_ROOT / "data" / "maternal_health.csv"
SYNTHETIC_DATA_PATH = PROJECT_ROOT / "data" / "maternal_health_synthetic_statistical_10k.csv"

# =========================
# Dataset schema (LOCKED)
# =========================
FEATURE_COLUMNS = [
    "Age",
    "SystolicBP",
    "DiastolicBP",
    "BS",
    "BodyTemp",
    "HeartRate",
    "PulsePressure",
    "MAP",
    "FeverFlag",
    "TachycardiaFlag",
    "BP_Ratio",
    "HighBP_Flag",
    "Age_BS_Interaction",
    "Age_Squared",
    "BS_Squared",
    "SystolicBP_Squared",
    "HeartRate_BP_Ratio",
    "Age_Group",
    "BS_Group",
    "BP_Category"
]


RAW_FEATURE_COLUMNS = [
    "Age",
    "SystolicBP",
    "DiastolicBP",
    "BS",
    "BodyTemp",
    "HeartRate"
]



TARGET_COLUMN = "RiskLevel"

# =========================
# Label encoding (LOCKED)
# =========================
CLASS_MAPPING = {
    "Low Risk": 0,
    "Mid Risk": 1,
    "High Risk": 2
}

# =========================
# Train-test split
# =========================
TEST_SIZE = 0.2
RANDOM_STATE = 188

USE_CTGAN = True      # Enable Experiment-3
USE_SYNTHETIC = False

CTGAN_EPOCHS = 300
CTGAN_BATCH_SIZE = 500
CTGAN_RANDOM_STATE = 42

