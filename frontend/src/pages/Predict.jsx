import React, { useEffect, useState } from 'react';
import { CreditCard, AlertTriangle, Search, Brain, Box, CheckCircle, XCircle, Activity } from 'lucide-react';
import { RadialBarChart, RadialBar, ResponsiveContainer, PolarAngleAxis } from 'recharts';
import '../index.css';

const FLASK_API = "http://localhost:5002";

export default function Predict() {
  const [models, setModels] = useState([]);
  const [selectedModel, setSelectedModel] = useState('');
  
  const [txMode, setTxMode] = useState('normal'); // 'normal' | 'fraud'
  const [timeVal, setTimeVal] = useState('-0.96');
  const [amountVal, setAmountVal] = useState('7512.59');
  const [hiddenFeatures, setHiddenFeatures] = useState(Array(28).fill(0));

  const [predicting, setPredicting] = useState(false);
  const [result, setResult] = useState(null);

  useEffect(() => {
    fetch(`${FLASK_API}/models`)
      .then(res => res.json())
      .then(data => {
        const validModels = data.models?.filter(m => !m.error) || [];
        
        // Deduplicate logic: grouping by model_name, choosing highest accuracy version
        const uniqueModelsMap = {};
        validModels.forEach(m => {
          const name = m.model_name || m.filename.replace('.pkl', '');
          if (!uniqueModelsMap[name]) {
              uniqueModelsMap[name] = m;
          } else {
              const currAcc = uniqueModelsMap[name].metrics?.accuracy || 0;
              const newAcc = m.metrics?.accuracy || 0;
              if (newAcc > currAcc) uniqueModelsMap[name] = m;
          }
        });
        const deduplicatedModels = Object.values(uniqueModelsMap);

        setModels(deduplicatedModels);
        if (deduplicatedModels.length > 0) {
          const vqc = deduplicatedModels.find(m => m.filename.includes('vqc') || m.model_name.includes('VQC'));
          setSelectedModel(vqc ? vqc.filename : deduplicatedModels[0].filename);
        }
      });
  }, []);

  const generateData = (type) => {
    setTxMode(type);
    if (type === 'normal') {
      setTimeVal((Math.random() * 2 - 1).toFixed(2)); // e.g. -0.96
      setAmountVal((Math.random() * 1000 + 10).toFixed(2)); 
      setHiddenFeatures(Array.from({length: 28}, () => (Math.random() * 2 - 1)));
    } else {
      setTimeVal((Math.random() * 5 + 1).toFixed(2)); // Anomalous time
      setAmountVal((Math.random() * 9000 + 1000).toFixed(2)); // High amount
      setHiddenFeatures(Array.from({length: 28}, () => (Math.random() * 4 - 2)));
    }
    setResult(null); // Clear previous result
  };

  const handleExecute = async () => {
    setPredicting(true);
    setResult(null);

    // Find the currently active model parameters
    const activeModel = models.find(m => m.filename === selectedModel);
    const expectedFeaturesCount = activeModel?.n_features || 30;

    // We combine UI visible features with hidden vector. 
    // We trim or pad it dynamically based on the exact features the specific model trained on.
    let baseVector = [
      parseFloat(timeVal) || 0,
      parseFloat(amountVal) || 0,
      ...hiddenFeatures
    ];
    
    // Scale vector to exactly the dimension expected by the AI to prevent shape mismatch exceptions
    const inputVector = baseVector.slice(0, expectedFeaturesCount).concat(
      Array.from({ length: Math.max(0, expectedFeaturesCount - baseVector.length) }).fill(0)
    );

    try {
      const res = await fetch(`${FLASK_API}/predict`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          model_file: selectedModel,
          input_data: [inputVector]
        })
      });
      const data = await res.json();
      setResult(data);
    } catch (err) {
      setResult({ success: false, error: "Connection to API failed." });
    } finally {
      setPredicting(false);
    }
  };

  return (
    <div style={{ display: 'flex', gap: '2.5rem', height: '100%', alignItems: 'flex-start' }}>
      
      {/* Sidebar Area */}
      <div style={{ display: 'flex', flexDirection: 'column', gap: '1.5rem', width: '260px' }}>
        
        {/* Engine Selection Panel */}
        <div className="glass-panel" style={{ 
          padding: '1.5rem', 
          background: '#111424', 
          border: '1px solid rgba(255,255,255,0.05)',
          boxShadow: '0 4px 20px rgba(0,0,0,0.5)'
        }}>
          <h3 style={{ fontSize: '1rem', fontWeight: 600, color: 'white', marginBottom: '1.5rem', letterSpacing: '0.5px' }}>
            Engine Selection
          </h3>
          
          <div style={{ marginBottom: '1rem' }}>
            <label style={{ fontSize: '0.75rem', color: '#8892b0', display: 'block', marginBottom: '0.5rem' }}>
              Active Inference Engine:
            </label>
            <div style={{ position: 'relative' }}>
              <select 
                className="form-select"
                value={selectedModel}
                onChange={(e) => { setSelectedModel(e.target.value); setResult(null); }}
                style={{
                  width: '100%',
                  appearance: 'none',
                  background: '#1a1f35',
                  border: '1px solid #2a314d',
                  color: 'white',
                  padding: '0.75rem 1rem',
                  borderRadius: '6px',
                  fontSize: '0.9rem',
                  fontWeight: 500,
                  cursor: 'pointer'
                }}
              >
                {models.length === 0 && <option value="">No models available...</option>}
                {models.map(m => (
                  <option key={m.filename} value={m.filename}>
                    {m.model_name || m.filename.replace('.pkl', '').replace('.model', '')}
                  </option>
                ))}
              </select>
              <div style={{ position: 'absolute', right: '1rem', top: '50%', transform: 'translateY(-50%)', pointerEvents: 'none' }}>
                <svg width="10" height="6" viewBox="0 0 10 6" fill="none" xmlns="http://www.w3.org/2000/svg">
                  <path d="M1 1L5 5L9 1" stroke="#8892b0" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round"/>
                </svg>
              </div>
            </div>
          </div>
        </div>

        {/* Pictorial Accuracy Gauge */}
        {(() => {
          const active = models.find(m => m.filename === selectedModel);
          const acc = active?.metrics?.accuracy;
          if (!acc) return null;
          
          const val = acc * 100;
          const color = val > 90 ? '#00b894' : val > 75 ? '#f39c12' : '#e74c3c';
          
          const gaugeData = [{ name: 'Accuracy', value: val, fill: color }];

          return (
            <div className="glass-panel" style={{ padding: '1.5rem', background: '#111424', border: '1px solid rgba(255,255,255,0.05)', display: 'flex', flexDirection: 'column', alignItems: 'center' }}>
                <div style={{ fontSize: '0.85rem', color: '#8892b0', textTransform: 'uppercase', letterSpacing: '1px', marginBottom: '-1rem', display: 'flex', alignItems: 'center', gap: '0.5rem', width: '100%', justifyContent: 'flex-start' }}>
                  <Activity size={16} color="#4facfe" /> Model Accuracy
                </div>
                <div style={{ height: '160px', width: '100%', position: 'relative' }}>
                  <ResponsiveContainer width="100%" height="100%">
                    <RadialBarChart cx="50%" cy="65%" innerRadius="70%" outerRadius="100%" barSize={12} data={gaugeData} startAngle={180} endAngle={0}>
                      <PolarAngleAxis type="number" domain={[0, 100]} angleAxisId={0} tick={false} />
                      <RadialBar minAngle={15} background={{ fill: '#1a1f35' }} clockWise dataKey="value" cornerRadius={10} />
                    </RadialBarChart>
                  </ResponsiveContainer>
                  <div style={{ position: 'absolute', top: '65%', left: '50%', transform: 'translate(-50%, -50%)', color: 'white', fontSize: '1.5rem', fontWeight: 'bold' }}>
                    {val.toFixed(1)}%
                  </div>
                </div>
            </div>
          );
        })()}

      </div>

      {/* Main Content Area */}
      <div style={{ flex: 1, display: 'flex', flexDirection: 'column' }}>
        
        {/* Header */}
        <div style={{ display: 'flex', alignItems: 'center', gap: '1rem', marginBottom: '3rem' }}>
          <div style={{ 
            fontSize: '2rem', 
            background: 'linear-gradient(135deg, #4facfe 0%, #00f2fe 100%)', 
            WebkitBackgroundClip: 'text',
            WebkitTextFillColor: 'transparent',
            display: 'inline-block' 
          }}>
            🌌
          </div>
          <h1 style={{ fontSize: '2.2rem', fontWeight: 700, margin: 0, color: 'white' }}>
            11-Engine Hybrid Fraud AI
          </h1>
        </div>

        {/* Dual Column Layout */}
        <div style={{ display: 'grid', gridTemplateColumns: 'minmax(400px, 1fr) 1.2fr', gap: '3rem' }}>
          
          {/* Live Transaction Column */}
          <div style={{ display: 'flex', flexDirection: 'column', gap: '1.5rem' }}>
            <h2 style={{ fontSize: '1.25rem', display: 'flex', alignItems: 'center', gap: '0.5rem', color: 'white', fontWeight: 600 }}>
              <CreditCard size={20} color="#4facfe" /> Live Transaction
            </h2>
            
            {/* Toggle Preset Buttons */}
            <div style={{ display: 'flex', gap: '1rem' }}>
              <button 
                onClick={() => generateData('normal')}
                style={{
                  flex: 1,
                  padding: '0.75rem',
                  background: txMode === 'normal' ? 'rgba(255,255,255,0.05)' : 'transparent',
                  border: `1px solid ${txMode === 'normal' ? 'rgba(255,255,255,0.2)' : 'rgba(255,255,255,0.05)'}`,
                  color: 'white',
                  borderRadius: '8px',
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'center',
                  gap: '0.5rem',
                  cursor: 'pointer',
                  transition: 'all 0.2s',
                  fontSize: '0.9rem'
                }}
              >
                <Box size={16} color="#d1d5db" /> Normal Tx
              </button>
              
              <button 
                onClick={() => generateData('fraud')}
                style={{
                  flex: 1,
                  padding: '0.75rem',
                  background: txMode === 'fraud' ? 'rgba(255,255,255,0.05)' : 'transparent',
                  border: `1px solid ${txMode === 'fraud' ? 'rgba(255,255,255,0.2)' : 'rgba(255,255,255,0.05)'}`,
                  color: 'white',
                  borderRadius: '8px',
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'center',
                  gap: '0.5rem',
                  cursor: 'pointer',
                  transition: 'all 0.2s',
                  fontSize: '0.9rem'
                }}
              >
                <AlertTriangle size={16} color="#ef4444" /> Fraud Tx
              </button>
            </div>

            {/* Form Box */}
            <div style={{ 
              background: '#111424', 
              border: '1px solid rgba(255,255,255,0.05)', 
              borderRadius: '12px',
              padding: '1.5rem',
              display: 'flex',
              flexDirection: 'column',
              gap: '1.5rem'
            }}>
              
              {/* Feature: Time */}
              <div>
                <label style={{ fontSize: '0.85rem', color: '#8892b0', marginBottom: '0.5rem', display: 'block' }}>Time</label>
                <div style={{ position: 'relative', display: 'flex', alignItems: 'center' }}>
                  <input 
                    type="number" 
                    value={timeVal} 
                    onChange={e => setTimeVal(e.target.value)}
                    style={{
                      width: '100%',
                      background: '#1a1f35',
                      border: '1px solid rgba(255,255,255,0.05)',
                      color: 'white',
                      padding: '0.75rem 1rem',
                      borderRadius: '6px',
                      fontSize: '1rem',
                      outline: 'none'
                    }}
                  />
                  <div style={{ position: 'absolute', right: '1rem', display: 'flex', gap: '0.5rem', color: '#8892b0' }}>
                    <span style={{ cursor: 'pointer', userSelect: 'none' }} onClick={() => setTimeVal(prev => (parseFloat(prev) - 0.1).toFixed(2))}>-</span>
                    <span style={{ cursor: 'pointer', userSelect: 'none' }} onClick={() => setTimeVal(prev => (parseFloat(prev) + 0.1).toFixed(2))}>+</span>
                  </div>
                </div>
              </div>

              {/* Feature: Amount */}
              <div>
                <label style={{ fontSize: '0.85rem', color: '#8892b0', marginBottom: '0.5rem', display: 'block' }}>Amount ($)</label>
                <div style={{ position: 'relative', display: 'flex', alignItems: 'center' }}>
                  <input 
                    type="number" 
                    value={amountVal} 
                    onChange={e => setAmountVal(e.target.value)}
                    style={{
                      width: '100%',
                      background: '#1a1f35',
                      border: '1px solid rgba(255,255,255,0.05)',
                      color: 'white',
                      padding: '0.75rem 1rem',
                      borderRadius: '6px',
                      fontSize: '1rem',
                      outline: 'none'
                    }}
                  />
                  <div style={{ position: 'absolute', right: '1rem', display: 'flex', gap: '0.5rem', color: '#8892b0' }}>
                    <span style={{ cursor: 'pointer', userSelect: 'none' }} onClick={() => setAmountVal(prev => (parseFloat(prev) - 100).toFixed(2))}>-</span>
                    <span style={{ cursor: 'pointer', userSelect: 'none' }} onClick={() => setAmountVal(prev => (parseFloat(prev) + 100).toFixed(2))}>+</span>
                  </div>
                </div>
              </div>

              {/* Execute Button */}
              <button 
                onClick={handleExecute}
                disabled={predicting || !selectedModel}
                style={{
                  background: 'transparent',
                  border: '1px solid rgba(102, 126, 234, 0.4)',
                  color: '#667eea',
                  padding: '1rem',
                  borderRadius: '8px',
                  fontSize: '1rem',
                  fontWeight: 600,
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'center',
                  gap: '0.5rem',
                  cursor: (predicting || !selectedModel) ? 'not-allowed' : 'pointer',
                  transition: 'all 0.2s',
                  marginTop: '0.5rem',
                  boxShadow: '0 4px 15px rgba(102, 126, 234, 0.1)'
                }}
                onMouseOver={e => e.currentTarget.style.background = 'rgba(102, 126, 234, 0.1)'}
                onMouseOut={e => e.currentTarget.style.background = 'transparent'}
              >
                {predicting ? 'Processing Vector...' : (
                  <>
                    <Search size={18} color="#667eea" /> Execute Model
                  </>
                )}
              </button>

            </div>
          </div>

          {/* Inference Output Column */}
          <div style={{ display: 'flex', flexDirection: 'column', gap: '1.5rem' }}>
            <h2 style={{ fontSize: '1.25rem', display: 'flex', alignItems: 'center', gap: '0.5rem', color: 'white', fontWeight: 600 }}>
              <Brain size={20} color="#fd79a8" /> Inference Output
            </h2>
            
            <div style={{ 
              flex: 1, 
              background: '#111424', 
              border: '1px solid rgba(255,255,255,0.05)', 
              borderRadius: '12px',
              padding: '2rem',
              display: 'flex',
              flexDirection: 'column',
              alignItems: 'center',
              justifyContent: 'center',
              minHeight: '300px',
              position: 'relative',
              overflow: 'hidden'
            }}>
              {!result && !predicting && (
                <div style={{ color: '#4b5563', textAlign: 'center', display: 'flex', flexDirection: 'column', alignItems: 'center', gap: '1rem' }}>
                  <Brain size={48} opacity={0.2} />
                  <p>Awaiting Tensor Execution...</p>
                </div>
              )}

              {predicting && (
                <div style={{ color: '#667eea', textAlign: 'center', display: 'flex', flexDirection: 'column', alignItems: 'center', gap: '1rem' }}>
                  <div className="spinner" style={{ 
                    width: '40px', height: '40px', 
                    border: '3px solid rgba(102, 126, 234, 0.2)', 
                    borderTopColor: '#667eea', 
                    borderRadius: '50%', 
                    animation: 'spin 1s linear infinite' 
                  }} />
                  <p className="animate-pulse">Computing Quantum State...</p>
                  <style>{`@keyframes spin { 100% { transform: rotate(360deg); } }`}</style>
                </div>
              )}

              {result && (
                <div className="animate-fade-in" style={{ 
                  textAlign: 'center', 
                  width: '100%',
                  height: '100%',
                  display: 'flex',
                  flexDirection: 'column',
                  justifyContent: 'center',
                  alignItems: 'center',
                  gap: '1.5rem',
                  zIndex: 2
                }}>
                  {result.success ? (
                    <>
                      {/* Sub-bg Glow */}
                      <div style={{ 
                        position: 'absolute', 
                        top: '50%', left: '50%', transform: 'translate(-50%, -50%)',
                        width: '200px', height: '200px',
                        background: result.predictions[0] === 0 ? '#00b894' : '#ef4444',
                        filter: 'blur(100px)',
                        opacity: 0.2,
                        zIndex: 0
                      }}></div>

                      <div>
                        <div style={{ fontSize: '0.85rem', color: '#8892b0', textTransform: 'uppercase', letterSpacing: '2px', marginBottom: '0.5rem' }}>
                          Model Result ({result.model_type})
                        </div>
                        <h3 style={{ fontSize: '1.5rem', color: 'white', fontWeight: 600 }}>
                          {result.model_name}
                        </h3>
                      </div>

                      <div style={{ 
                        display: 'flex', alignItems: 'center', justifyContent: 'center', gap: '1rem',
                        background: result.predictions[0] === 0 ? 'rgba(0, 184, 148, 0.1)' : 'rgba(239, 68, 68, 0.1)',
                        border: `1px solid ${result.predictions[0] === 0 ? 'rgba(0, 184, 148, 0.3)' : 'rgba(239, 68, 68, 0.3)'}`,
                        padding: '1.5rem 2.5rem',
                        borderRadius: '16px'
                      }}>
                        {result.predictions[0] === 0 ? (
                          <>
                            <CheckCircle size={32} color="#00b894" />
                            <span style={{ fontSize: '2rem', fontWeight: 700, color: '#00b894' }}>LEGITIMATE</span>
                          </>
                        ) : (
                          <>
                            <AlertTriangle size={32} color="#ef4444" />
                            <span style={{ fontSize: '2rem', fontWeight: 700, color: '#ef4444' }}>FRAUD DETECTED</span>
                          </>
                        )}
                      </div>
                      
                      <div style={{ fontSize: '0.8rem', color: '#4b5563', marginTop: '1rem' }}>
                        Inference computation completed successfully.
                      </div>

                      {/* Mathematical Probability Rendering */}
                      {result.probabilities && result.probabilities[0] && result.probabilities[0].length >= 2 && (
                        <div style={{ width: '100%', marginTop: '1rem', display: 'flex', flexDirection: 'column', gap: '1rem', background: 'rgba(0,0,0,0.2)', padding: '1.5rem', borderRadius: '12px' }}>
                          <div style={{ fontSize: '0.85rem', color: '#8892b0', textAlign: 'left', fontWeight: 600 }}>MATHEMATICAL CONFIDENCE:</div>
                          
                          {/* Legit Bar */}
                          <div>
                            <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.75rem', marginBottom: '6px' }}>
                              <span style={{ color: '#00b894' }}>Class 0 (Legitimate)</span>
                              <span style={{ color: 'white' }}>{(result.probabilities[0][0] * 100).toFixed(2)}%</span>
                            </div>
                            <div style={{ height: '8px', width: '100%', background: '#1a1f35', borderRadius: '4px', overflow: 'hidden' }}>
                              <div style={{ height: '100%', width: `${result.probabilities[0][0] * 100}%`, background: '#00b894', transition: 'width 1.5s cubic-bezier(0.4, 0, 0.2, 1)' }}></div>
                            </div>
                          </div>
                          
                          {/* Fraud Bar */}
                          <div>
                            <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.75rem', marginBottom: '6px' }}>
                              <span style={{ color: '#ef4444' }}>Class 1 (Fraudulent)</span>
                              <span style={{ color: 'white' }}>{(result.probabilities[0][1] * 100).toFixed(2)}%</span>
                            </div>
                            <div style={{ height: '8px', width: '100%', background: '#1a1f35', borderRadius: '4px', overflow: 'hidden' }}>
                              <div style={{ height: '100%', width: `${result.probabilities[0][1] * 100}%`, background: '#ef4444', transition: 'width 1.5s cubic-bezier(0.4, 0, 0.2, 1)' }}></div>
                            </div>
                          </div>
                        </div>
                      )}
                    </>
                  ) : (
                    <div style={{ color: '#ef4444', textAlign: 'center' }}>
                      <XCircle size={48} style={{ marginBottom: '1rem', opacity: 0.8 }} />
                      <h3 style={{ fontSize: '1.5rem', marginBottom: '0.5rem' }}>Execution Error</h3>
                      <p style={{ color: '#8892b0' }}>{result.error}</p>
                    </div>
                  )}
                </div>
              )}
            </div>
          </div>

        </div>
      </div>
    </div>
  );
}
