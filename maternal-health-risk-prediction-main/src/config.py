# src/config.py

from pathlib import Path

# =========================
# Project paths
# =========================
PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = PROJECT_ROOT / "data" / "maternal_health.csv"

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
    "RiskIndex",
    "Severe_BP",
    "Critical_Glucose",
    "BS_Squared",
    "BS_Log",
    "Metabolic_Interact"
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
RANDOM_STATE = 42
