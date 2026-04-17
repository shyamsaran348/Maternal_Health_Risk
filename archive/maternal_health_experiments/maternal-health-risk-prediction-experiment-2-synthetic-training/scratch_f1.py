import sys
from pathlib import Path
import numpy as np
from sklearn.metrics import f1_score
sys.path.append('.')
from src.data_loader import load_dataset
from src.preprocessing import encode_labels, add_medical_features, split_features_target, stratified_train_test_split
from xgboost import XGBClassifier
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, VotingClassifier

df = add_medical_features(encode_labels(load_dataset()))
X, y = split_features_target(df)
X_train, X_test, y_train, y_test = stratified_train_test_split(X, y)

xgb = XGBClassifier(eval_metric='mlogloss', random_state=42)
rf = RandomForestClassifier(n_estimators=100, random_state=42)
et = ExtraTreesClassifier(n_estimators=100, random_state=42)
ensemble = VotingClassifier(estimators=[('x',xgb), ('r',rf), ('e',et)], voting='soft')
ensemble.fit(X_train.values, y_train.values)

y_pred = ensemble.predict(X_test.values)
f1 = f1_score(y_test, y_pred, average='macro')
print(f"EXACT MACRO F1: {f1:.4f}")
