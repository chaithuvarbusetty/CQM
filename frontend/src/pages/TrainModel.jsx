import React, { useState } from 'react';
import { Network, Cpu } from 'lucide-react';

const FLASK_API = "http://localhost:5002";

export default function TrainModel() {
  const [modelType, setModelType] = useState('classical');
  const [algorithm, setAlgorithm] = useState('random_forest');
  const [samples, setSamples] = useState(1500);
  const [features, setFeatures] = useState(10);
  const [training, setTraining] = useState(false);
  const [result, setResult] = useState(null);

  const handleTrain = async (e) => {
    e.preventDefault();
    setTraining(true);
    setResult(null);

    try {
      const res = await fetch(`${FLASK_API}/train`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          model_type: modelType,
          algorithm: algorithm,
          n_samples: samples,
          n_features: features,
          n_classes: 2
        })
      });
      
      const data = await res.json();
      setResult(data);
    } catch (err) {
      setResult({ error: "Failed to connect to backend server." });
    } finally {
      setTraining(false);
    }
  };

  return (
    <div style={{ maxWidth: '800px', margin: '0 auto' }}>
      <header style={{ marginBottom: '2.5rem', textAlign: 'center' }}>
        <h1 style={{ fontSize: '2rem', marginBottom: '0.5rem' }}>Train New Model</h1>
        <p style={{ color: 'var(--text-secondary)' }}>Instantiate and train sophisticated algorithms on synthetic data arrays.</p>
      </header>

      <div className="glass-panel" style={{ padding: '2rem' }}>
        <form onSubmit={handleTrain} style={{ display: 'flex', flexDirection: 'column', gap: '2rem' }}>
          
          <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '1.5rem' }}>
            {/* Model Type Selector */}
            <div className="form-group" style={{ margin: 0 }}>
              <label className="form-label">Architecture Core</label>
              <div style={{ display: 'flex', gap: '1rem' }}>
                <div 
                  onClick={() => { setModelType('classical'); setAlgorithm('random_forest'); }}
                  style={{
                    flex: 1, padding: '1rem', borderRadius: '12px', border: '1px solid',
                    borderColor: modelType === 'classical' ? 'var(--accent-blue)' : 'var(--glass-border)',
                    background: modelType === 'classical' ? 'rgba(102, 126, 234, 0.1)' : 'rgba(10, 10, 26, 0.4)',
                    cursor: 'pointer', display: 'flex', flexDirection: 'column', alignItems: 'center', gap: '0.5rem',
                    transition: 'all 0.2s',
                  }}
                >
                  <Cpu color={modelType === 'classical' ? 'var(--accent-blue)' : 'var(--text-secondary)'} size={32} />
                  <span style={{ fontWeight: 600, color: modelType === 'classical' ? 'white' : 'var(--text-secondary)' }}>Classical</span>
                </div>

                <div 
                  onClick={() => { setModelType('quantum'); setAlgorithm('quantum_svm'); }}
                  style={{
                    flex: 1, padding: '1rem', borderRadius: '12px', border: '1px solid',
                    borderColor: modelType === 'quantum' ? 'var(--accent-purple)' : 'var(--glass-border)',
                    background: modelType === 'quantum' ? 'rgba(118, 75, 162, 0.1)' : 'rgba(10, 10, 26, 0.4)',
                    cursor: 'pointer', display: 'flex', flexDirection: 'column', alignItems: 'center', gap: '0.5rem',
                    transition: 'all 0.2s',
                  }}
                >
                  <Network color={modelType === 'quantum' ? 'var(--accent-purple)' : 'var(--text-secondary)'} size={32} />
                  <span style={{ fontWeight: 600, color: modelType === 'quantum' ? 'white' : 'var(--text-secondary)' }}>Quantum</span>
                </div>
              </div>
            </div>

            {/* Algorithm Selector */}
            <div className="form-group" style={{ margin: 0 }}>
              <label className="form-label">Specific Algorithm</label>
              <select className="form-select" value={algorithm} onChange={e => setAlgorithm(e.target.value)} style={{ padding: '1.25rem' }}>
                {modelType === 'classical' ? (
                  <>
                    <option value="random_forest">Random Forest</option>
                    <option value="svm">Support Vector Machine (SVM)</option>
                    <option value="logistic_regression">Logistic Regression</option>
                  </>
                ) : (
                  <>
                    <option value="quantum_svm">QSVM (Quantum SVM)</option>
                    <option value="quantum_nn">QNN (Quantum Neural Net)</option>
                    <option value="quantum_random_forest">QRF (Quantum Random Forest)</option>
                  </>
                )}
              </select>
            </div>
          </div>

          <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '1.5rem' }}>
            <div className="form-group" style={{ margin: 0 }}>
              <label className="form-label">Sample Size: {samples}</label>
              <input type="range" min="500" max="5000" step="100" value={samples} onChange={e => setSamples(Number(e.target.value))} style={{ width: '100%', accentColor: 'var(--accent-teal)' }} />
            </div>
            
            <div className="form-group" style={{ margin: 0 }}>
              <label className="form-label">Feature Vector Dimension: {features}</label>
              <input type="range" min="2" max="50" step="1" value={features} onChange={e => setFeatures(Number(e.target.value))} style={{ width: '100%', accentColor: 'var(--accent-teal)' }} />
            </div>
          </div>

          <button type="submit" className="btn-primary" disabled={training} style={{ fontSize: '1.1rem', padding: '1rem', marginTop: '1rem' }}>
            {training ? (
              <><div style={{ animation: 'spinGradient 1s linear infinite', borderRadius: '50%', width: 20, height: 20, border: '2px solid rgba(255,255,255,0.2)', borderTopColor: 'white' }} /> Initializing Convergence...</>
            ) : (
              <>Deploy Training Sequence</>
            )}
          </button>
        </form>

        {result && (
          <div style={{ 
            marginTop: '2rem', padding: '1.5rem', borderRadius: '12px',
            background: result.success ? 'rgba(0, 184, 148, 0.1)' : 'rgba(231, 76, 60, 0.1)',
            border: `1px solid ${result.success ? 'var(--accent-green)' : 'var(--accent-danger)'}`,
            animation: 'fadeIn 0.4s ease-out forwards'
          }}>
            {result.success ? (
              <>
                <h3 style={{ color: 'var(--accent-green)', marginBottom: '0.5rem', display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
                  ✓ Model Deployed Successfully
                </h3>
                <p style={{ color: 'var(--text-secondary)', marginBottom: '1rem' }}>Identified as: <strong style={{ color: 'white' }}>{result.model_file}</strong></p>
                <div style={{ display: 'flex', gap: '2rem' }}>
                  <div>
                    <div style={{ fontSize: '0.8rem', color: 'var(--text-secondary)' }}>Accuracy</div>
                    <div style={{ fontSize: '1.5rem', fontWeight: 700 }}>{(result.metrics?.accuracy * 100).toFixed(1)}%</div>
                  </div>
                  <div>
                    <div style={{ fontSize: '0.8rem', color: 'var(--text-secondary)' }}>F1 Score</div>
                    <div style={{ fontSize: '1.5rem', fontWeight: 700 }}>{result.metrics?.f1_score?.toFixed(3)}</div>
                  </div>
                  <div>
                    <div style={{ fontSize: '0.8rem', color: 'var(--text-secondary)' }}>Compute Time</div>
                    <div style={{ fontSize: '1.5rem', fontWeight: 700 }}>{result.training_time}s</div>
                  </div>
                </div>
              </>
            ) : (
              <>
                <h3 style={{ color: 'var(--accent-danger)', marginBottom: '0.5rem' }}>Error Occurred</h3>
                <p>{result.error}</p>
              </>
            )}
          </div>
        )}
      </div>
    </div>
  );
}
