import numpy as np
from typing import List, Dict
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import StratifiedKFold
from src.metrics import evaluate_model
from src.config import RANDOM_STATE

class CalibratedStackedEnsemble(BaseEstimator, ClassifierMixin):
    """
    Model 2.0 Stacking Architecture:
    1. Calibrates base learners using Platt Scaling (Sigmoid).
    2. Uses a Meta-learner (Logistic Regression) to aggregate calibrated probabilities.
    """
    def __init__(self, base_models=None, is_neural_net=None, meta_learner=None):
        self.base_models = base_models
        self.is_neural_net = is_neural_net
        self.meta_learner = meta_learner
        self.calibrated_models_ = []
        self.meta_learner_ = None
        self.classes_ = None

    def fit(self, X, y):
        """Fit each base model and apply calibration, then train meta-learner."""
        self.classes_ = np.unique(y)
        self.calibrated_models_ = []
        
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
        
        # 1. Fit & Calibrate Base Models
        for i, model in enumerate(self.base_models):
            if self.is_neural_net[i]:
                # Keras models cannot be cloned via sklearn.base.clone
                # We use them directly (assume they are ready to fit or already handled)
                m = model 
                m.fit(X, y)
                self.calibrated_models_.append(m)
            else:
                calibrated = CalibratedClassifierCV(clone(model), method='sigmoid', cv=cv)
                calibrated.fit(X, y)
                self.calibrated_models_.append(calibrated)

        # 2. Train Meta-learner
        self.meta_learner_ = self.meta_learner or LogisticRegression(random_state=RANDOM_STATE, max_iter=1000)
        meta_X = self._get_meta_features(X)
        self.meta_learner_.fit(meta_X, y)
        
        return self

    def _get_meta_features(self, X):
        """Generate probabilities from base models as features for meta-learner."""
        meta_features = []
        for i, model in enumerate(self.calibrated_models_):
            if self.is_neural_net[i]:
                probs = model.predict(X, verbose=0) if hasattr(model, 'predict') else model(X)
            else:
                probs = model.predict_proba(X)
            meta_features.append(probs)
        return np.hstack(meta_features)

    def predict_proba(self, X):
        """Full stacking prediction (Probability)."""
        meta_X = self._get_meta_features(X)
        return self.meta_learner_.predict_proba(meta_X)

    def predict(self, X):
        probs = self.predict_proba(X)
        return np.argmax(probs, axis=1)

def train_calibrated_stack(
    base_results: List[Dict],
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray
) -> Dict:
    """
    Helper to initialize and train the calibrated stack.
    """
    models = [res["model"] for res in base_results]
    is_nn = [res.get("is_nn", False) for res in base_results]
    
    stack = CalibratedStackedEnsemble(base_models=models, is_neural_net=is_nn)
    stack.fit(X_train, y_train)
    
    metrics = evaluate_model(stack, X_test, y_test, model_name="Calibrated Stacked Ensemble")
    
    return {
        "model": stack,
        "metrics": metrics
    }
