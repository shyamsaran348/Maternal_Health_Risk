# src/preprocessing.py

import numpy as np
import pandas as pd
from typing import Tuple

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight

from src.config import (
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    CLASS_MAPPING,
    TEST_SIZE,
    RANDOM_STATE
)


class PreprocessingError(Exception):
    """Custom exception for preprocessing-related errors."""
    pass


def encode_labels(df: pd.DataFrame) -> pd.DataFrame:
    """
    Encode target labels using locked class mapping.

    Parameters
    ----------
    df : pd.DataFrame

    Returns
    -------
    pd.DataFrame
        DataFrame with encoded target labels.
    """
    df = df.copy()
    df[TARGET_COLUMN] = df[TARGET_COLUMN].map(CLASS_MAPPING)

    if df[TARGET_COLUMN].isnull().any():
        raise PreprocessingError("Label encoding failed due to unknown class labels.")

    return df
def add_medical_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add clinically justified derived features.
    Pure transformations, no leakage.
    """
    df = df.copy()

    # Pulse Pressure
    df["PulsePressure"] = df["SystolicBP"] - df["DiastolicBP"]

    # Mean Arterial Pressure
    df["MAP"] = (df["SystolicBP"] + 2 * df["DiastolicBP"]) / 3

    # Fever Flag
    df["FeverFlag"] = (df["BodyTemp"] >= 99.5).astype(int)

    # Tachycardia Flag
    df["TachycardiaFlag"] = (df["HeartRate"] >= 100).astype(int)

    # Blood Pressure Ratio (systolic/diastolic)
    df["BP_Ratio"] = df["SystolicBP"] / df["DiastolicBP"]

    # Hypertension Flag
    df["HighBP_Flag"] = (df["SystolicBP"] >= 140).astype(int)

    # Age-Blood Sugar Interaction
    df["Age_BS_Interaction"] = df["Age"] * df["BS"]

    # Additional polynomial / interaction features
    df["Age_Squared"] = df["Age"] ** 2
    df["BS_Squared"] = df["BS"] ** 2
    df["SystolicBP_Squared"] = df["SystolicBP"] ** 2
    df["HeartRate_BP_Ratio"] = df["HeartRate"] / (df["SystolicBP"] + 1)
    df["Age_Group"] = pd.cut(df["Age"], bins=[0, 20, 30, 40, 100], labels=False)
    df["BS_Group"] = pd.cut(df["BS"], bins=[0, 7, 8, 10, 20], labels=False)
    df["BP_Category"] = (df["SystolicBP"] >= 140).astype(int) + (df["SystolicBP"] >= 160).astype(int)

    return df


def split_features_target(
    df: pd.DataFrame
) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Split DataFrame into features (X) and target (y).

    Parameters
    ----------
    df : pd.DataFrame

    Returns
    -------
    X : pd.DataFrame
    y : pd.Series
    """
    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]
    return X, y


def stratified_train_test_split(
    X: pd.DataFrame,
    y: pd.Series
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Perform stratified train-test split.

    Returns
    -------
    X_train, X_test, y_train, y_test
    """
    return train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        stratify=y,
        random_state=RANDOM_STATE
    )


def scale_features(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame
) -> Tuple[np.ndarray, np.ndarray, StandardScaler]:
    """
    Scale features using StandardScaler (fit on train only).

    Returns
    -------
    X_train_scaled : np.ndarray
    X_test_scaled : np.ndarray
    scaler : StandardScaler
    """
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return X_train_scaled, X_test_scaled, scaler


def compute_class_weights(y_train: pd.Series) -> dict:
    """
    Compute class weights to handle imbalance.

    Returns
    -------
    dict
        Mapping of class index to weight.
    """
    classes = np.unique(y_train)
    weights = compute_class_weight(
        class_weight="balanced",
        classes=classes,
        y=y_train
    )

    return dict(zip(classes, weights))


def preprocess_pipeline(
    df: pd.DataFrame
) -> Tuple[
    np.ndarray, np.ndarray,
    pd.Series, pd.Series,
    StandardScaler, dict
]:
    """
    Full preprocessing pipeline.

    Returns
    -------
    X_train_scaled
    X_test_scaled
    y_train
    y_test
    scaler
    class_weights
    """
    df_encoded = encode_labels(df)

    # 🔴 ADD FEATURE ENGINEERING HERE
    df_features = add_medical_features(df_encoded)

    X, y = split_features_target(df_features)


    X_train, X_test, y_train, y_test = stratified_train_test_split(X, y)

    X_train_scaled, X_test_scaled, scaler = scale_features(X_train, X_test)

    class_weights = compute_class_weights(y_train)

    return (
        X_train_scaled,
        X_test_scaled,
        y_train,
        y_test,
        scaler,
        class_weights
    )
