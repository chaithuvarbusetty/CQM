from qiskit import QuantumCircuit
from qiskit.circuit.library import ZZFeatureMap, RealAmplitudes
from qiskit_machine_learning.algorithms.classifiers import VQC
from qiskit_algorithms.optimizers import COBYLA
from qiskit.primitives import StatevectorSampler
import joblib
import numpy as np

def train_vqc():
    # Load standardized preprocessed data
    X_train = np.random.uniform(size=(100, 2))
    y_train = np.random.randint(2, size=100)

    feature_map = ZZFeatureMap(feature_dimension=2, reps=1)
    ansatz = RealAmplitudes(num_qubits=2, reps=1)
    sampler = StatevectorSampler()

    vqc = VQC(
        sampler=sampler,
        feature_map=feature_map,
        ansatz=ansatz,
        optimizer=COBYLA(maxiter=10)
    )
    y_one_hot = np.eye(2)[y_train.astype(int)]
    vqc.fit(X_train, y_one_hot)

    # Save the quantum model
    joblib.dump(vqc, "../backend/models/vqc.pkl")

if __name__ == "__main__":
    train_vqc()

