# src/mlp_model.py

import numpy as np
from typing import Dict

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam

from src.metrics import evaluate_model


def build_mlp(input_dim: int) -> tf.keras.Model:
    """
    Build the locked MLP architecture.

    Parameters
    ----------
    input_dim : int
        Number of input features.

    Returns
    -------
    tf.keras.Model
        Compiled MLP model.
    """
    model = Sequential([
        Dense(128, activation="relu", input_shape=(input_dim,)),
        BatchNormalization(),
        Dropout(0.3),

        Dense(64, activation="relu"),
        BatchNormalization(),
        Dropout(0.3),

        Dense(32, activation="relu"),
        Dropout(0.2),

        Dense(3, activation="softmax")
    ])

    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model


def train_mlp(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    class_weights: dict
) -> Dict:
    """
    Train and evaluate MLP model.

    Returns
    -------
    dict
        Trained model and evaluation metrics.
    """
    tf.random.set_seed(42)
    np.random.seed(42)

    model = build_mlp(input_dim=X_train.shape[1])

    early_stopping = EarlyStopping(
        monitor="val_loss",
        patience=20,
        restore_best_weights=True
    )

    reduce_lr = ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=7,
        min_lr=1e-6,
        verbose=0
    )

    model.fit(
        X_train,
        y_train,
        epochs=200,
        batch_size=64,
        validation_split=0.2,
        callbacks=[early_stopping, reduce_lr],
        class_weight=class_weights,
        verbose=0
    )

    metrics = evaluate_model(
        model=model,
        X_test=X_test,
        y_test=y_test,
        model_name="MLP",
        is_neural_net=True
    )

    return {
        "model": model,
        "metrics": metrics
    }
