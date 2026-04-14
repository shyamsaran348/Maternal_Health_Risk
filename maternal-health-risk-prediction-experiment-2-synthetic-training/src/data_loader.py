# src/data_loader.py

import pandas as pd
from pathlib import Path

from src.config import (
    DATA_PATH,
    TARGET_COLUMN,
    RAW_FEATURE_COLUMNS,
    CLASS_MAPPING
)


class DataValidationError(Exception):
    """Custom exception for dataset validation errors."""
    pass


def load_dataset() -> pd.DataFrame:
    """Load the Maternal Health Risk dataset from CSV."""
    data_path = Path(DATA_PATH)

    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found at path: {data_path}")

    df = pd.read_csv(data_path)

    # 🔒 Explicit label normalization
    df[TARGET_COLUMN] = df[TARGET_COLUMN].str.strip().str.title()

    return df


def validate_schema(df: pd.DataFrame) -> None:
    """Validate RAW dataset schema only."""
    expected_columns = RAW_FEATURE_COLUMNS + [TARGET_COLUMN]
    actual_columns = df.columns.tolist()

    if actual_columns != expected_columns:
        raise DataValidationError(
            f"Schema mismatch.\n"
            f"Expected columns: {expected_columns}\n"
            f"Found columns: {actual_columns}"
        )


def validate_dtypes(df: pd.DataFrame) -> None:
    """Validate RAW feature dtypes."""
    for col in RAW_FEATURE_COLUMNS:
        if not pd.api.types.is_numeric_dtype(df[col]):
            raise DataValidationError(
                f"Invalid dtype for feature '{col}'. Expected numeric."
            )

    if not (pd.api.types.is_object_dtype(df[TARGET_COLUMN]) or pd.api.types.is_string_dtype(df[TARGET_COLUMN])):
        raise DataValidationError(
            f"Invalid dtype for target '{TARGET_COLUMN}'. Expected object/string."
        )


def validate_target_labels(df: pd.DataFrame) -> None:
    allowed_labels = set(CLASS_MAPPING.keys())
    observed_labels = set(df[TARGET_COLUMN].unique())

    if not observed_labels.issubset(allowed_labels):
        raise DataValidationError(
            f"Invalid class labels detected.\n"
            f"Allowed labels: {allowed_labels}\n"
            f"Observed labels: {observed_labels}"
        )


def validate_missing_values(df: pd.DataFrame) -> None:
    if df.isnull().any().any():
        raise DataValidationError("Missing values detected in dataset.")


def load_and_validate_data() -> pd.DataFrame:
    df = load_dataset()
    validate_schema(df)
    validate_dtypes(df)
    validate_target_labels(df)
    validate_missing_values(df)
    return df
