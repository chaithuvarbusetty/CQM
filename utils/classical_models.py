"""
Classical ML Models Module
Supports training and prediction with:
- Random Forest (Classification)
- SVM (Classification)
- Logistic Regression (Classification)
- Linear Regression (Regression)
"""

import os
import time
import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    mean_squared_error,
    r2_score,
    classification_report,
)
from sklearn.preprocessing import StandardScaler

MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models")


CLASSICAL_ALGORITHMS = {
    "random_forest": {
        "name": "Random Forest",
        "type": "classification",
        "description": "Ensemble method using multiple decision trees for robust classification.",
    },
    "svm": {
        "name": "Support Vector Machine (SVM)",
        "type": "classification",
        "description": "Finds optimal hyperplane to separate classes with maximum margin.",
    },
    "logistic_regression": {
        "name": "Logistic Regression",
        "type": "classification",
        "description": "Linear model for binary/multi-class classification using logistic function.",
    },
    "linear_regression": {
        "name": "Linear Regression",
        "type": "regression",
        "description": "Fits a linear relationship between features and continuous target.",
    },
}


def _get_model_instance(algorithm):
    """Return a fresh model instance for the given algorithm."""
    if algorithm == "random_forest":
        return RandomForestClassifier(
            n_estimators=100, max_depth=10, random_state=42, n_jobs=-1
        )
    elif algorithm == "svm":
        return SVC(kernel="rbf", C=1.0, gamma="scale", probability=True, random_state=42)
    elif algorithm == "logistic_regression":
        return LogisticRegression(max_iter=1000, random_state=42, multi_class="auto")
    elif algorithm == "linear_regression":
        return LinearRegression()
    else:
        raise ValueError(f"Unknown algorithm: {algorithm}")


def train_classical_model(X, y, algorithm, test_size=0.2):
    """
    Train a classical ML model and return results + metrics.

    Args:
        X (np.ndarray or pd.DataFrame): Feature matrix
        y (np.ndarray or pd.Series): Target values
        algorithm (str): Algorithm key from CLASSICAL_ALGORITHMS
        test_size (float): Fraction of data for testing

    Returns:
        dict: Training results with model, metrics, and metadata
    """
    if algorithm not in CLASSICAL_ALGORITHMS:
        raise ValueError(f"Unknown algorithm '{algorithm}'. Choose from: {list(CLASSICAL_ALGORITHMS.keys())}")

    model_info = CLASSICAL_ALGORITHMS[algorithm]
    is_classification = model_info["type"] == "classification"

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42
    )

    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Train model
    model = _get_model_instance(algorithm)
    start_time = time.time()
    model.fit(X_train_scaled, y_train)
    training_time = time.time() - start_time

    # Predict
    y_pred = model.predict(X_test_scaled)

    # Compute metrics
    if is_classification:
        metrics = {
            "accuracy": round(accuracy_score(y_test, y_pred), 4),
            "precision": round(precision_score(y_test, y_pred, average="weighted", zero_division=0), 4),
            "recall": round(recall_score(y_test, y_pred, average="weighted", zero_division=0), 4),
            "f1_score": round(f1_score(y_test, y_pred, average="weighted", zero_division=0), 4),
        }
    else:
        metrics = {
            "mse": round(mean_squared_error(y_test, y_pred), 4),
            "rmse": round(np.sqrt(mean_squared_error(y_test, y_pred)), 4),
            "r2_score": round(r2_score(y_test, y_pred), 4),
        }

    result = {
        "model": model,
        "scaler": scaler,
        "algorithm": algorithm,
        "model_type": "classical",
        "task_type": model_info["type"],
        "model_name": model_info["name"],
        "metrics": metrics,
        "training_time": round(training_time, 4),
        "n_train_samples": len(X_train),
        "n_test_samples": len(X_test),
        "n_features": X_train.shape[1],
    }

    return result


def save_model(result, filename=None):
    """
    Save a trained model and its metadata as a .pkl file.

    Args:
        result (dict): Training result from train_classical_model
        filename (str): Optional custom filename (without extension)

    Returns:
        str: Path to the saved .pkl file
    """
    os.makedirs(MODELS_DIR, exist_ok=True)

    if filename is None:
        timestamp = int(time.time())
        filename = f"classical_{result['algorithm']}_{timestamp}"

    filepath = os.path.join(MODELS_DIR, f"{filename}.pkl")

    save_data = {
        "model": result["model"],
        "scaler": result["scaler"],
        "algorithm": result["algorithm"],
        "model_type": result["model_type"],
        "task_type": result["task_type"],
        "model_name": result["model_name"],
        "metrics": result["metrics"],
        "training_time": result["training_time"],
        "n_train_samples": result["n_train_samples"],
        "n_test_samples": result["n_test_samples"],
        "n_features": result["n_features"],
    }

    joblib.dump(save_data, filepath)
    return filepath


def load_model(filepath):
    """Load a saved model from a .pkl file."""
    return joblib.load(filepath)


def predict(model_data, X_input):
    """
    Make predictions using a loaded model.

    Args:
        model_data (dict): Loaded model data from .pkl file
        X_input (np.ndarray): Input features

    Returns:
        np.ndarray: Predictions
    """
    scaler = model_data["scaler"]
    model = model_data["model"]

    X_scaled = scaler.transform(X_input)
    predictions = model.predict(X_scaled)

    return predictions
