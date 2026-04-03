"""
Flask Backend — API for Classical & Quantum Model Training and Prediction
"""

import os
import json
import numpy as np
from flask import Flask, request, jsonify
from flask_cors import CORS

from utils.data_generator import generate_classification_data, generate_regression_data, get_data_summary
from utils.classical_models import (
    CLASSICAL_ALGORITHMS,
    train_classical_model,
    save_model as save_classical_model,
    load_model as load_classical_model,
    predict as classical_predict,
)
from utils.fraud_pipeline import (
    FRAUD_ALGORITHMS,
    train_fraud_model_from_csv,
    load_fraud_model,
    predict_fraud,
)
from utils.quantum_models import (
    QUANTUM_ALGORITHMS,
    train_quantum_model,
    save_model as save_quantum_model,
    load_model as load_quantum_model,
    predict as quantum_predict,
)
import joblib
try:
    from qiskit_machine_learning.algorithms.classifiers import VQC
except ImportError:
    VQC = None

app = Flask(__name__)
CORS(app)

MODELS_DIR = os.path.join(os.path.dirname(__file__), "models")


def _to_bool(value, default=False):
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y", "on"}
    return bool(value)


@app.route("/", methods=["GET"])
def index():
    return jsonify({
        "message": "CQM Backend API — Classical & Quantum Models",
        "endpoints": {
            "/algorithms": "GET — List available algorithms",
            "/train": "POST — Train a model",
            "/predict": "POST — Make predictions",
            "/train-fraud": "POST — Train a fraud model from CSV dataset",
            "/predict-fraud": "POST — Predict fraud probabilities using a saved fraud model",
            "/models": "GET — List saved models",
            "/model-info/<filename>": "GET — Get model metadata",
            "/delete-model/<filename>": "DELETE — Delete a saved model",
            "/generate-data": "POST — Generate sample data preview",
        }
    })


@app.route("/algorithms", methods=["GET"])
def list_algorithms():
    """List all available classical and quantum algorithms."""
    return jsonify({
        "classical": CLASSICAL_ALGORITHMS,
        "quantum": QUANTUM_ALGORITHMS,
        "fraud_detection": {
            k: {
                "name": v["name"],
                "type": "classification",
                "description": "Imbalance-aware fraud detection model.",
            }
            for k, v in FRAUD_ALGORITHMS.items()
        },
    })


@app.route("/generate-data", methods=["POST"])
def generate_data():
    """Generate sample data and return a preview."""
    data = request.get_json()
    task_type = data.get("task_type", "classification")
    n_samples = int(data.get("n_samples", 1000))
    n_features = int(data.get("n_features", 10))

    if task_type == "classification":
        n_classes = int(data.get("n_classes", 2))
        X_df, y_series, feature_names = generate_classification_data(
            n_samples=n_samples, n_features=n_features, n_classes=n_classes
        )
    else:
        X_df, y_series, feature_names = generate_regression_data(
            n_samples=n_samples, n_features=n_features
        )

    summary = get_data_summary(X_df, y_series)
    preview = X_df.head(10).to_dict(orient="records")

    return jsonify({
        "summary": summary,
        "preview": preview,
        "target_preview": y_series.head(10).tolist(),
    })


@app.route("/train", methods=["POST"])
def train():
    """Train a model with generated data."""
    data = request.get_json()
    model_type = data.get("model_type", "classical")  # "classical" or "quantum"
    algorithm = data.get("algorithm", "random_forest")
    n_samples = int(data.get("n_samples", 1000))
    n_features = int(data.get("n_features", 10))
    n_classes = int(data.get("n_classes", 2))
    filename = data.get("filename", None)

    try:
        # Determine task type
        if model_type == "classical":
            algo_info = CLASSICAL_ALGORITHMS.get(algorithm)
        else:
            algo_info = QUANTUM_ALGORITHMS.get(algorithm)

        if algo_info is None:
            return jsonify({"error": f"Unknown algorithm: {algorithm}"}), 400

        task_type = algo_info["type"]

        # Generate data
        if task_type == "classification":
            X_df, y_series, feature_names = generate_classification_data(
                n_samples=n_samples, n_features=n_features, n_classes=n_classes
            )
        else:
            X_df, y_series, feature_names = generate_regression_data(
                n_samples=n_samples, n_features=n_features
            )

        X = X_df.values
        y = y_series.values

        # Train model
        if model_type == "classical":
            result = train_classical_model(X, y, algorithm)
            filepath = save_classical_model(result, filename)
        else:
            result = train_quantum_model(X, y, algorithm)
            filepath = save_quantum_model(result, filename)

        return jsonify({
            "success": True,
            "message": f"Model trained and saved successfully!",
            "model_file": os.path.basename(filepath),
            "model_name": result["model_name"],
            "model_type": result["model_type"],
            "task_type": result["task_type"],
            "metrics": result["metrics"],
            "training_time": result["training_time"],
            "n_train_samples": result["n_train_samples"],
            "n_test_samples": result["n_test_samples"],
            "n_features": result["n_features"],
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/predict", methods=["POST"])
def predict_endpoint():
    """Make predictions using a saved model."""
    data = request.get_json()
    model_file = data.get("model_file")
    input_data = data.get("input_data")  # List of lists (2D)

    if not model_file or input_data is None:
        return jsonify({"error": "model_file and input_data are required"}), 400

    try:
        filepath = os.path.join(MODELS_DIR, model_file)
        if not os.path.exists(filepath):
            return jsonify({"error": f"Model file '{model_file}' not found"}), 404

        X_input = np.array(input_data)
        if X_input.ndim == 1:
            X_input = X_input.reshape(1, -1)

        # Handle Standard Dictionary wrapped models
        try:
            model_data = load_classical_model(filepath)
            is_dict_model = isinstance(model_data, dict) and "model" in model_data
            if is_dict_model:
                try:
                    if model_data["model_type"] == "classical":
                        predictions = classical_predict(model_data, X_input)
                    else:
                        predictions = quantum_predict(model_data, X_input)
                    
                    probabilities = None
                    if hasattr(model_data.get("model", None), "predict_proba"):
                        try:
                            probabilities = model_data["model"].predict_proba(model_data["scaler"].transform(X_input)).tolist()
                        except Exception:
                            pass # If predict_proba fails for any reason, default to None
                    
                    return jsonify({
                        "success": True,
                        "predictions": predictions.tolist(),
                        "probabilities": probabilities,
                        "model_name": model_data["model_name"],
                        "model_type": model_data["model_type"],
                    })
                except Exception as eval_err:
                    return jsonify({"error": f"Inference engine failed: {str(eval_err)}"}), 400
        except Exception:
            pass # Fall through to raw load only if loading as classical model failed

        # Handle Raw Joblib & Qiskit Models
        model_name_display = model_file.split(".")[0].replace("_", " ").title()
        model_type_display = "quantum" if "qiskit" not in model_file and ("qsvm" in model_file or "vqc" in model_file or "qrf" in model_file) else "classical"
        
        # Determine preprocessing
        is_qiskit_quantum = model_type_display == "quantum"
        
        scaler_path = "scaler.pkl"
        if os.path.exists(scaler_path):
            scaler = joblib.load(scaler_path)
            X_input = scaler.transform(X_input)
            
        if is_qiskit_quantum:
            pca_path = os.path.join(MODELS_DIR, "pca_transformer.pkl")
            if os.path.exists(pca_path):
                pca = joblib.load(pca_path)
                X_input = pca.transform(X_input)

        if str(filepath).endswith(".model") and VQC is not None:
            # Qiskit VQC model directory
            model = VQC.load(filepath)
            # VQC predict returns one-hot, get argmax
            pred_probs = model.predict(X_input)
            predictions = np.argmax(pred_probs, axis=1)
            probabilities = pred_probs.tolist()
        else:
            # Raw joblib file like rf_model.pkl
            model = joblib.load(filepath)
            predictions = model.predict(X_input)
            probabilities = None
            if hasattr(model, "predict_proba"):
                try:
                    probabilities = model.predict_proba(X_input).tolist()
                except Exception:
                    pass

        return jsonify({
            "success": True,
            "predictions": predictions.tolist(),
            "probabilities": probabilities,
            "model_name": model_name_display,
            "model_type": model_type_display,
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/train-fraud", methods=["POST"])
def train_fraud_endpoint():
    """Train fraud model from a real CSV dataset path."""
    data = request.get_json() or {}
    csv_path = data.get("csv_path")
    algorithm = data.get("algorithm", "random_forest")
    target_column = data.get("target_column", "Class")
    cv_folds = int(data.get("cv_folds", 5))
    run_comparison = _to_bool(data.get("run_comparison", True), default=True)
    auto_select_best = _to_bool(data.get("auto_select_best", False), default=False)
    filename = data.get("filename")

    if not csv_path:
        return jsonify({"error": "csv_path is required"}), 400

    # Accept absolute path or workspace-relative path.
    if not os.path.isabs(csv_path):
        csv_path = os.path.join(os.path.dirname(__file__), csv_path)

    try:
        result = train_fraud_model_from_csv(
            csv_path=csv_path,
            algorithm=algorithm,
            target_column=target_column,
            cv_folds=cv_folds,
            run_comparison=run_comparison,
            auto_select_best=auto_select_best,
            filename=filename,
        )
        artifact = result["artifact"]

        return jsonify({
            "success": True,
            "message": "Fraud model trained and saved successfully",
            "model_file": result["model_file"],
            "model_name": artifact["model_name"],
            "model_type": artifact["model_type"],
            "algorithm": artifact["algorithm"],
            "target_column": artifact["target_column"],
            "metrics": artifact["metrics"],
            "feature_importance": artifact.get("feature_importance", []),
            "comparison_report": artifact.get("comparison_report"),
            "training_time": artifact["training_time"],
            "n_train_samples": artifact["n_train_samples"],
            "n_validation_samples": artifact["n_validation_samples"],
            "n_test_samples": artifact["n_test_samples"],
            "n_features": artifact["n_features"],
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/predict-fraud", methods=["POST"])
def predict_fraud_endpoint():
    """Predict fraud labels and probabilities using a saved fraud artifact."""
    data = request.get_json() or {}
    model_file = data.get("model_file")
    records = data.get("records")
    input_data = data.get("input_data")

    if not model_file:
        return jsonify({"error": "model_file is required"}), 400

    filepath = os.path.join(MODELS_DIR, model_file)
    if not os.path.exists(filepath):
        return jsonify({"error": f"Model file '{model_file}' not found"}), 404

    try:
        model_data = load_fraud_model(filepath)
        prediction_output = predict_fraud(model_data=model_data, records=records, input_data=input_data)

        return jsonify({
            "success": True,
            "model_name": model_data.get("model_name", "Fraud Model"),
            "model_type": model_data.get("model_type", "fraud_detection"),
            "algorithm": model_data.get("algorithm", "unknown"),
            "predictions": prediction_output["predictions"],
            "probabilities": prediction_output["probabilities"],
            "threshold": prediction_output["threshold"],
            "top_risk_contributors": prediction_output.get("top_risk_contributors", []),
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/models", methods=["GET"])
def list_models():
    """List all saved model files (.pkl and .model directories)."""
    os.makedirs(MODELS_DIR, exist_ok=True)

    models = []
    for f in os.listdir(MODELS_DIR):
        if f.endswith(".pkl") or f.endswith(".model"):
            if "pca_transformer" in f:
                continue # Skip utility models

            filepath = os.path.join(MODELS_DIR, f)
            try:
                if f.endswith(".model"):
                    model_data = "raw_vqc"
                else:
                    model_data = load_classical_model(filepath)

                if isinstance(model_data, dict) and "model" in model_data:
                    models.append({
                        "filename": f,
                        "model_name": model_data.get("model_name", "Unknown"),
                        "model_type": model_data.get("model_type", "Unknown"),
                        "algorithm": model_data.get("algorithm", "Unknown"),
                        "task_type": model_data.get("task_type", "Unknown"),
                        "metrics": model_data.get("metrics", {}),
                        "training_time": model_data.get("training_time", 0),
                        "n_train_samples": model_data.get("n_train_samples", 0),
                        "n_features": model_data.get("n_features", 0),
                        "file_size_kb": round(os.path.getsize(filepath) / 1024, 2) if os.path.isfile(filepath) else 0.0,
                    })
                else:
                    # Handle raw downloaded/trained Joblib dumps
                    model_type = "quantum" if "qiskit" not in f and ("qsvm" in f or "vqc" in f or "qrf" in f) else "classical"
                    models.append({
                        "filename": f,
                        "model_name": f.split(".")[0].replace("_", " ").title(),
                        "model_type": model_type,
                        "algorithm": f.split(".")[0],
                        "task_type": "classification",
                        "metrics": {"source": "External Script"},
                        "training_time": "N/A",
                        "n_train_samples": 200,
                        "n_features": 30, # Defaulting to 30 for the script
                        "file_size_kb": round(os.path.getsize(filepath) / 1024, 2) if os.path.isfile(filepath) else 0.0,
                    })
            except Exception as e:
                models.append({"filename": f, "error": f"Could not load metadata: {str(e)}"})

    return jsonify({"models": models, "total": len(models)})


@app.route("/model-info/<filename>", methods=["GET"])
def model_info(filename):
    """Get detailed info about a saved model."""
    filepath = os.path.join(MODELS_DIR, filename)
    if not os.path.exists(filepath):
        return jsonify({"error": f"Model '{filename}' not found"}), 404

    try:
        model_data = load_classical_model(filepath)
        return jsonify({
            "filename": filename,
            "model_name": model_data.get("model_name"),
            "model_type": model_data.get("model_type"),
            "algorithm": model_data.get("algorithm"),
            "task_type": model_data.get("task_type"),
            "metrics": model_data.get("metrics"),
            "feature_order": model_data.get("feature_order", []),
            "feature_importance": model_data.get("feature_importance", []),
            "comparison_report": model_data.get("comparison_report"),
            "training_time": model_data.get("training_time"),
            "n_train_samples": model_data.get("n_train_samples"),
            "n_test_samples": model_data.get("n_test_samples"),
            "n_features": model_data.get("n_features"),
            "file_size_kb": round(os.path.getsize(filepath) / 1024, 2),
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/delete-model/<filename>", methods=["DELETE"])
def delete_model(filename):
    """Delete a saved model file or directory."""
    filepath = os.path.join(MODELS_DIR, filename)
    if not os.path.exists(filepath):
        return jsonify({"error": f"Model '{filename}' not found"}), 404

    try:
        import shutil
        if os.path.isdir(filepath):
            shutil.rmtree(filepath)
        else:
            os.remove(filepath)
        return jsonify({"success": True, "message": f"Model '{filename}' deleted."})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    os.makedirs(MODELS_DIR, exist_ok=True)
    app.run(debug=True, host="0.0.0.0", port=5002)
