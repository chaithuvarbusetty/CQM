import pandas as pd
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
import joblib
import os

# Create mock data
X, y = make_classification(n_samples=5000, n_features=30, n_classes=2, weights=[0.95, 0.05], random_state=42)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

os.makedirs("../backend/models", exist_ok=True)

# Train Logistic
clf_lr = LogisticRegression(class_weight="balanced")
clf_lr.fit(X_train, y_train)
joblib.dump(clf_lr, "../backend/models/logistic.pkl")

# Train Random Forest
clf_rf = RandomForestClassifier(class_weight="balanced", random_state=42)
clf_rf.fit(X_train, y_train)
joblib.dump(clf_rf, "../backend/models/random_forest.pkl")

# Train XGBoost
clf_xgb = XGBClassifier(scale_pos_weight=95/5, random_state=42)
clf_xgb.fit(X_train, y_train)
joblib.dump(clf_xgb, "../backend/models/xgboost.pkl")

print("Classical models trained and saved.")
