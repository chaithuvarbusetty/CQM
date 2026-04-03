import joblib
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
import numpy as np

app = FastAPI(title="Credit Card Fraud Detection API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

MODELS = {}

@app.on_event("startup")
def load_models():
    try:
        MODELS["logistic_regression"] = joblib.load("backend/models/logistic.pkl")
        MODELS["random_forest"] = joblib.load("backend/models/random_forest.pkl")
        MODELS["xgboost"] = joblib.load("backend/models/xgboost.pkl")
        # Load quantum models if pre-trained and serialized
        # MODELS["vqc"] = joblib.load("backend/models/vqc.pkl")
    except Exception as e:
        print(f"Warning: Models not found or failed to load. {e}")

class Transaction(BaseModel):
    features: list[float]
    model_name: str = "random_forest"

@app.post("/predict")
def predict_fraud(transaction: Transaction):
    model = MODELS.get(transaction.model_name)
    if not model:
        raise HTTPException(status_code=400, detail="Model not supported or not loaded.")

    # Process features
    X = np.array([transaction.features])

    # Prediction
    prob = model.predict_proba(X)[0][1] if hasattr(model, "predict_proba") else 0.0
    pred = int(model.predict(X)[0])

    return {
        "fraud_probability": round(prob, 4),
        "prediction": "Fraud" if pred == 1 else "Not Fraud",
        "risk_level": "High" if prob > 0.7 else "Medium" if prob > 0.3 else "Low",
        "model_used": transaction.model_name
    }

@app.post("/predict-quantum")
def predict_quantum(transaction: Transaction):
    # Simulated quantum endpoint - replace with actual qiskit evaluation logic
    X = np.array([transaction.features])
    model = MODELS.get("vqc")

    if model:
        prob = model.predict(X)[0]
    else:
        # Fallback simulated response
        prob = float(np.random.uniform(0.1, 0.9))

    pred = 1 if prob > 0.5 else 0
    return {
        "fraud_probability": round(prob, 4),
        "prediction": "Fraud" if pred == 1 else "Not Fraud",
        "risk_level": "High" if prob > 0.7 else "Medium" if prob > 0.3 else "Low",
        "model_used": "vqc"
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

