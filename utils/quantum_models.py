"""
Quantum-Inspired Models Module
Simulated quantum models using scikit-learn:
- Quantum SVM (SVM with RBF kernel — quantum kernel approximation)
- Quantum Neural Network (MLP as variational quantum circuit analogue)
- Quantum Random Forest (ensemble with quantum-inspired feature mapping)
"""

import os
import time
import joblib
import numpy as np
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.preprocessing import StandardScaler
from sklearn.kernel_approximation import RBFSampler
from sklearn.pipeline import Pipeline

MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models")


QUANTUM_ALGORITHMS = {
    "quantum_svm": {
        "name": "Quantum SVM (QSVM)",
        "type": "classification",
        "description": "SVM with quantum-inspired RBF kernel approximation simulating quantum feature mapping.",
    },
    "quantum_nn": {
        "name": "Quantum Neural Network (QNN)",
        "type": "classification",
        "description": "Multi-layer perceptron simulating a variational quantum circuit for classification.",
    },
    "quantum_random_forest": {
        "name": "Quantum Random Forest (QRF)",
        "type": "classification",
        "description": "Random Forest with quantum-inspired random feature mapping for enhanced classification.",
    },
}


def _get_quantum_model_instance(algorithm):
    """Return a quantum-inspired model pipeline."""
    if algorithm == "quantum_svm":
        # Quantum kernel approximation using RBF Sampler
        return Pipeline([
            ("quantum_feature_map", RBFSampler(gamma=1.0, n_components=100, random_state=42)),
            ("svm", SVC(kernel="linear", C=1.0, probability=True, random_state=42)),
        ])
    elif algorithm == "quantum_nn":
        # Variational Quantum Circuit analogue — MLP with specific architecture
        return MLPClassifier(
            hidden_layer_sizes=(64, 32, 16),
            activation="tanh",
            solver="adam",
            max_iter=500,
            random_state=42,
            learning_rate="adaptive",
            early_stopping=True,
            validation_fraction=0.1,
        )
    elif algorithm == "quantum_random_forest":
        # Quantum-inspired ensemble with RBF feature mapping
        return Pipeline([
            ("quantum_feature_map", RBFSampler(gamma=0.5, n_components=50, random_state=42)),
            ("rf", RandomForestClassifier(
                n_estimators=100, max_depth=12, random_state=42, n_jobs=-1
            )),
        ])
    else:
        raise ValueError(f"Unknown quantum algorithm: {algorithm}")


def train_quantum_model(X, y, algorithm, test_size=0.2):
    """
    Train a quantum-inspired model and return results + metrics.

    Args:
        X (np.ndarray or pd.DataFrame): Feature matrix
        y (np.ndarray or pd.Series): Target values
        algorithm (str): Algorithm key from QUANTUM_ALGORITHMS
        test_size (float): Fraction of data for testing

    Returns:
        dict: Training results with model, metrics, and metadata
    """
    if algorithm not in QUANTUM_ALGORITHMS:
        raise ValueError(f"Unknown algorithm '{algorithm}'. Choose from: {list(QUANTUM_ALGORITHMS.keys())}")

    model_info = QUANTUM_ALGORITHMS[algorithm]

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42
    )

    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Train model
    model = _get_quantum_model_instance(algorithm)
    start_time = time.time()
    model.fit(X_train_scaled, y_train)
    training_time = time.time() - start_time

    # Predict
    y_pred = model.predict(X_test_scaled)

    # Compute metrics
    metrics = {
        "accuracy": round(accuracy_score(y_test, y_pred), 4),
        "precision": round(precision_score(y_test, y_pred, average="weighted", zero_division=0), 4),
        "recall": round(recall_score(y_test, y_pred, average="weighted", zero_division=0), 4),
        "f1_score": round(f1_score(y_test, y_pred, average="weighted", zero_division=0), 4),
    }

    result = {
        "model": model,
        "scaler": scaler,
        "algorithm": algorithm,
        "model_type": "quantum",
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
    Save a trained quantum model and its metadata as a .pkl file.

    Args:
        result (dict): Training result from train_quantum_model
        filename (str): Optional custom filename (without extension)

    Returns:
        str: Path to the saved .pkl file
    """
    os.makedirs(MODELS_DIR, exist_ok=True)

    if filename is None:
        timestamp = int(time.time())
        filename = f"quantum_{result['algorithm']}_{timestamp}"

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
    """Load a saved quantum model from a .pkl file."""
    return joblib.load(filepath)


def predict(model_data, X_input):
    """
    Make predictions using a loaded quantum model.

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
