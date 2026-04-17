import numpy as np
import optuna
from typing import Dict
from xgboost import XGBClassifier
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from src.metrics import evaluate_model
from src.config import RANDOM_STATE

def train_xgboost(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray, y_test: np.ndarray) -> Dict:
    """Train XGBoost with Optuna tuning."""
    def objective(trial):
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 50, 300),
            "max_depth": trial.suggest_int("max_depth", 3, 7),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "random_state": RANDOM_STATE,
            "use_label_encoder": False,
            "eval_metric": "mlogloss"
        }
        clf = XGBClassifier(**params)
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
        return cross_val_score(clf, X_train, y_train, cv=cv, scoring='accuracy').mean()

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=20)
    
    best_clf = XGBClassifier(**study.best_params, random_state=RANDOM_STATE, use_label_encoder=False, eval_metric="mlogloss")
    best_clf.fit(X_train, y_train)
    
    metrics = evaluate_model(best_clf, X_test, y_test, model_name="XGBoost (Optuna)")
    return {"model": best_clf, "best_params": study.best_params, "metrics": metrics}

def train_lightgbm(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray, y_test: np.ndarray) -> Dict:
    """Train LightGBM with Optuna tuning."""
    def objective(trial):
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 50, 300),
            "max_depth": trial.suggest_int("max_depth", 3, 10),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 2, 64),
            "random_state": RANDOM_STATE,
            "verbosity": -1
        }
        clf = LGBMClassifier(**params)
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
        return cross_val_score(clf, X_train, y_train, cv=cv, scoring='accuracy').mean()

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=20)
    
    best_clf = LGBMClassifier(**study.best_params, random_state=RANDOM_STATE, verbosity=-1)
    best_clf.fit(X_train, y_train)
    
    metrics = evaluate_model(best_clf, X_test, y_test, model_name="LightGBM")
    return {"model": best_clf, "best_params": study.best_params, "metrics": metrics}

def train_catboost(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray, y_test: np.ndarray) -> Dict:
    """Train CatBoost with Optuna tuning."""
    def objective(trial):
        params = {
            "iterations": trial.suggest_int("iterations", 50, 300),
            "depth": trial.suggest_int("depth", 3, 8),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "random_seed": RANDOM_STATE,
            "verbose": False,
            "allow_writing_files": False
        }
        clf = CatBoostClassifier(**params)
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
        return cross_val_score(clf, X_train, y_train, cv=cv, scoring='accuracy').mean()

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=20)
    
    best_clf = CatBoostClassifier(**study.best_params, random_seed=RANDOM_STATE, verbose=False, allow_writing_files=False)
    best_clf.fit(X_train, y_train)
    
    metrics = evaluate_model(best_clf, X_test, y_test, model_name="CatBoost")
    return {"model": best_clf, "best_params": study.best_params, "metrics": metrics}
