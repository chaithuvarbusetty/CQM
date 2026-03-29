"""
train_and_save_models.py
Generates synthetic 30-feature fraud data, trains ALL classical and quantum models, 
and exports them to disk for the Flask API to load.
"""

import numpy as np
import joblib
from sklearn.datasets import make_classification
from sklearn.preprocessing import MinMaxScaler
from sklearn.decomposition import PCA

# Classical Models
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
try:
    from xgboost import XGBClassifier
except ImportError:
    print("⚠ XGBoost not installed. Run 'pip install xgboost'")

# Quantum Models
from qiskit.circuit.library import ZZFeatureMap, RealAmplitudes
from qiskit_algorithms.optimizers import COBYLA
from qiskit_machine_learning.algorithms.classifiers import VQC, QSVC
from qiskit_machine_learning.kernels import FidelityQuantumKernel
from qiskit.primitives import StatevectorSampler as Sampler

def generate_and_save_models():
    print("============================================================")
    print("⚙️ GENERATING ALL PRODUCTION MODELS (CLASSICAL & QUANTUM)")
    print("============================================================")

    # 1. Create a synthetic 30-feature dataset (matching your credit card data)
    print("\n[1/4] Generating & Scaling mock transaction data...")
    X, y = make_classification(n_samples=200, n_features=30, n_informative=5, weights=[0.8, 0.2], random_state=42)
    
    scaler = MinMaxScaler(feature_range=(-1, 1))
    X_scaled = scaler.fit_transform(X)
    joblib.dump(scaler, 'scaler.pkl')
    print("  ✅ Saved 'scaler.pkl'")

    # ==========================================
    # 2. TRAIN CLASSICAL MODELS
    # ==========================================
    print("\n[2/4] Training Classical Models...")
    
    # Random Forest
    rf_model = RandomForestClassifier(n_estimators=50, random_state=42)
    rf_model.fit(X_scaled, y)
    joblib.dump(rf_model, 'models/qiskit_rf_model.pkl')
    print("  ✅ Saved 'models/qiskit_rf_model.pkl'")

    # Logistic Regression
    lr_model = LogisticRegression(random_state=42, max_iter=1000)
    lr_model.fit(X_scaled, y)
    joblib.dump(lr_model, 'models/qiskit_lr_model.pkl')
    print("  ✅ Saved 'models/qiskit_lr_model.pkl'")

    # XGBoost
    try:
        xgb_model = XGBClassifier(n_estimators=50, random_state=42, use_label_encoder=False, eval_metric='logloss')
        xgb_model.fit(X_scaled, y)
        joblib.dump(xgb_model, 'models/qiskit_xgb_model.pkl')
        print("  ✅ Saved 'models/qiskit_xgb_model.pkl'")
    except NameError:
        print("  ❌ Skipped XGBoost (Not installed)")

    # ==========================================
    # 3. QUANTUM DATA PREPARATION
    # ==========================================
    print("\n[3/4] Preparing Quantum Dimensionality Reduction...")
    pca = PCA(n_components=2)
    X_quantum = pca.fit_transform(X_scaled)
    joblib.dump(pca, 'models/pca_transformer.pkl')
    print("  ✅ Saved 'models/pca_transformer.pkl'")

    # ==========================================
    # 4. TRAIN QUANTUM MODELS
    # ==========================================
    print("\n[4/4] Training Quantum Models (This will take ~30-60 seconds)...")
    
    feature_map = ZZFeatureMap(feature_dimension=2, reps=1)
    ansatz = RealAmplitudes(num_qubits=2, reps=1)
    
    # --- Model A: VQC ---
    print("  ⏳ Training VQC...")
    y_one_hot = np.eye(2)[y.astype(int)]
    sampler = Sampler() 
    
    vqc = VQC(
        sampler=sampler,
        feature_map=feature_map,
        ansatz=ansatz,
        optimizer=COBYLA(maxiter=15) # Kept low for setup speed
    )
    vqc.fit(X_quantum, y_one_hot)
    vqc.save('models/vqc_model.model')
    print("  ✅ Saved 'models/vqc_model.model'")

    # --- Model B: QSVM (Quantum Support Vector Classifier) ---
    print("  ⏳ Training QSVM...")
    # Initialize the Quantum Kernel
    q_kernel = FidelityQuantumKernel(feature_map=feature_map)
    qsvc = QSVC(quantum_kernel=q_kernel)
    qsvc.fit(X_quantum, y)
    joblib.dump(qsvc, 'models/qsvm_model.pkl')
    print("  ✅ Saved 'models/qsvm_model.pkl'")

    # --- Model C: HQRF (Hybrid Quantum Random Forest) ---
    print("  ⏳ Training Quantum Random Forest...")
    # Calculate the Quantum similarity matrix
    matrix_train = q_kernel.evaluate(x_vec=X_quantum)
    # Train a classical RF on the quantum matrix
    qrf = RandomForestClassifier(n_estimators=30, random_state=42)
    qrf.fit(matrix_train, y)
    joblib.dump(qrf, 'models/qrf_model.pkl')
    print("  ✅ Saved 'models/qrf_model.pkl'")

    print("\n============================================================")
    print("🎉 ALL 6 MODELS SUCCESSFULLY TRAINED AND EXPORTED!")
    print("============================================================")

if __name__ == "__main__":
    generate_and_save_models()
