import React, { useEffect, useState } from 'react';
import { Layers, Activity, Zap, Server, ArrowRight, ShieldCheck, Cpu, Database, Network, TrendingUp, CheckCircle, BrainCircuit } from 'lucide-react';
import { BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer, Cell } from 'recharts';
import '../index.css';

const FLASK_API = "http://localhost:5002";

const StatCard = ({ title, value, icon: Icon, color, delay }) => (
  <div 
    className="glass-card" 
    style={{ 
      animation: `fadeIn 0.5s ease-out forwards ${delay}s`,
      opacity: 0,
      display: 'flex',
      flexDirection: 'column',
      gap: '0.75rem',
      padding: '1.25rem'
    }}
  >
    <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
      <span style={{ color: 'var(--text-secondary)', fontSize: '0.85rem', fontWeight: 600, textTransform: 'uppercase', letterSpacing: '0.5px' }}>{title}</span>
      <div style={{ background: `${color}20`, padding: '6px', borderRadius: '8px' }}>
        <Icon color={color} size={18} />
      </div>
    </div>
    <div style={{ fontSize: '2rem', fontWeight: 700, color: 'white', lineHeight: 1 }}>
      {value}
    </div>
  </div>
);

export default function Dashboard() {
  const [models, setModels] = useState([]);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    fetch(`${FLASK_API}/models`)
      .then(res => res.json())
      .then(data => {
        setModels(data.models || []);
        setLoading(false);
      })
      .catch(err => {
        console.error("Error fetching models:", err);
        setLoading(false);
      });
  }, []);

  const totalModels = models.length;
  const quantumCount = models.filter(m => m.model_type === 'quantum').length;
  const classicalCount = models.filter(m => m.model_type === 'classical').length;
  
  const accuracies = models
    .filter(m => m.metrics && typeof m.metrics.accuracy === 'number')
    .map(m => m.metrics.accuracy);
  const bestAccuracy = accuracies.length > 0 ? (Math.max(...accuracies) * 100).toFixed(1) + '%' : 'N/A';

  // Data for chart
  const chartData = models
    .filter(m => m.metrics && typeof m.metrics.accuracy === 'number')
    .map(m => ({
      name: m.model_name || m.filename,
      accuracy: m.metrics.accuracy,
      type: m.model_type
    }))
    .sort((a, b) => b.accuracy - a.accuracy)
    .slice(0, 5);

  if (loading) {
    return (
      <div style={{ display: 'flex', justifyContent: 'center', alignItems: 'center', height: '100%' }}>
        <div style={{ animation: 'spinGradient 2s linear infinite', borderRadius: '50%', width: 50, height: 50, border: '4px solid rgba(102, 126, 234, 0.2)', borderTopColor: 'var(--accent-blue)' }} />
      </div>
    );
  }

  return (
    <div style={{ paddingBottom: '3rem', maxWidth: '1400px', margin: '0 auto' }}>
      <header style={{ marginBottom: '2.5rem', display: 'flex', alignItems: 'center', gap: '1rem' }}>
        <div style={{ 
          fontSize: '2rem', 
          background: 'linear-gradient(135deg, #4facfe 0%, #00f2fe 100%)', 
          WebkitBackgroundClip: 'text',
          WebkitTextFillColor: 'transparent',
          display: 'inline-block' 
        }}>
          📊
        </div>
        <div>
          <h1 style={{ fontSize: '2rem', marginBottom: '0.25rem', fontWeight: 700 }}>System Overview & Accuracy Dashboard</h1>
          <p style={{ color: 'var(--text-secondary)', fontSize: '0.95rem' }}>Real-world architecture and performance metrics for the Hybrid Fraud Detect AI.</p>
        </div>
      </header>

      {/* Main Split Layout */}
      <div style={{ display: 'grid', gridTemplateColumns: '1.4fr 1fr', gap: '2rem' }}>
        
        {/* Left Column: System Overview */}
        <div style={{ display: 'flex', flexDirection: 'column', gap: '2rem' }}>
          
          <div className="glass-panel" style={{ padding: '2rem' }}>
            <h2 style={{ fontSize: '1.25rem', color: '#4facfe', display: 'flex', alignItems: 'center', gap: '0.5rem', marginBottom: '1rem' }}>
              <ShieldCheck size={22} /> System Conceptual Overview
            </h2>
            <p style={{ color: 'rgba(255,255,255,0.85)', lineHeight: 1.6, fontSize: '0.95rem' }}>
              The proposed system integrates classical machine learning models with a Quantum Machine Learning model to enhance fraud detection accuracy, robustness, and the ability to learn complex transaction patterns.
            </p>
          </div>

          <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '1.5rem' }}>
            {/* Classical Components */}
            <div className="glass-panel" style={{ padding: '1.5rem', display: 'flex', flexDirection: 'column', gap: '1rem' }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', color: '#00cec9', fontWeight: 600 }}>
                <Server size={18} /> Classical ML Models
              </div>
              <ul style={{ listStyle: 'none', margin: 0, padding: 0, display: 'flex', flexDirection: 'column', gap: '0.75rem' }}>
                <li style={{ fontSize: '0.85rem' }}><strong style={{ color: 'white' }}>Logistic Regression</strong> <span style={{ color: 'var(--text-secondary)' }}>— Baseline linear classifier</span></li>
                <li style={{ fontSize: '0.85rem' }}><strong style={{ color: 'white' }}>MLP Classifier</strong> <span style={{ color: 'var(--text-secondary)' }}>— Learns complex non-linear patterns</span></li>
                <li style={{ fontSize: '0.85rem' }}><strong style={{ color: 'white' }}>Support Vector Classifier</strong> <span style={{ color: 'var(--text-secondary)' }}>— Maximizes class-separating boundaries</span></li>
                <li style={{ fontSize: '0.85rem' }}><strong style={{ color: 'white' }}>Random Forest Classifier</strong> <span style={{ color: 'var(--text-secondary)' }}>— Ensemble approach with high interpretability</span></li>
              </ul>
            </div>

            {/* Quantum Components */}
            <div className="glass-panel" style={{ padding: '1.5rem', display: 'flex', flexDirection: 'column', gap: '1rem' }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', color: '#fd79a8', fontWeight: 600 }}>
                <Zap size={18} /> Quantum Core: VQC
              </div>
              <p style={{ fontSize: '0.85rem', color: 'rgba(255,255,255,0.85)', lineHeight: 1.6 }}>
                <strong style={{ color: 'white' }}>Variational Quantum Classifier (VQC)</strong>: A hybrid quantum–classical model serving as the core of the proposed system.
              </p>
            </div>
          </div>

          {/* Workflow Diagram */}
          <div className="glass-panel" style={{ padding: '1.5rem' }}>
            <h2 style={{ fontSize: '1.1rem', color: 'white', display: 'flex', alignItems: 'center', gap: '0.5rem', marginBottom: '1.5rem' }}>
              <Network size={18} color="#667eea" /> System Workflow
            </h2>
            <div style={{ display: 'flex', flexDirection: 'column', gap: '0.5rem' }}>
              {[
                { title: 'Data Preprocessing', desc: 'Cleaning, scaling, balancing, & feature extraction', icon: Database },
                { title: 'Quantum Data Encoding', desc: 'Mapping classical features into quantum states', icon: ArrowRight },
                { title: 'Parameterized Quantum Circuit', desc: 'Circuit built with tunable parameters', icon: Cpu },
                { title: 'Hybrid Optimization', desc: 'Classical optimizer adjusts quantum circuit parameters', icon: TrendingUp },
                { title: 'Quantum Inference', desc: 'Trained VQC classifies transactions as fraud or non-fraud', icon: BrainCircuit }
              ].map((step, idx) => (
                <div key={idx} style={{ 
                  display: 'flex', alignItems: 'center', gap: '1rem', 
                  background: 'rgba(255,255,255,0.03)', padding: '0.75rem 1rem', borderRadius: '8px',
                  border: '1px solid rgba(255,255,255,0.05)'
                }}>
                  <div style={{ 
                    width: '30px', height: '30px', borderRadius: '50%', background: 'rgba(102, 126, 234, 0.2)', 
                    display: 'flex', alignItems: 'center', justifyContent: 'center', color: '#667eea', fontWeight: 'bold', fontSize: '0.8rem'
                  }}>
                    {idx + 1}
                  </div>
                  <div style={{ display: 'flex', flexDirection: 'column' }}>
                    <span style={{ color: 'white', fontWeight: 600, fontSize: '0.9rem' }}>{step.title}</span>
                    <span style={{ color: 'var(--text-secondary)', fontSize: '0.8rem' }}>{step.desc}</span>
                  </div>
                  {idx < 4 && <ArrowRight size={16} color="var(--text-secondary)" style={{ marginLeft: 'auto', opacity: 0.5 }} />}
                </div>
              ))}
            </div>
          </div>

          {/* Outcome highlight */}
          <div style={{ 
            background: 'linear-gradient(135deg, rgba(0, 184, 148, 0.15), rgba(0, 206, 201, 0.1))',
            border: '1px solid rgba(0, 184, 148, 0.3)',
            borderRadius: '12px',
            padding: '1.5rem',
            display: 'flex',
            alignItems: 'flex-start',
            gap: '1rem'
          }}>
            <CheckCircle color="#00b894" size={24} style={{ flexShrink: 0, marginTop: '2px' }} />
            <div>
              <h3 style={{ color: '#00b894', fontSize: '1rem', marginBottom: '0.5rem', fontWeight: 700 }}>Outcome</h3>
              <p style={{ color: 'rgba(255,255,255,0.9)', fontSize: '0.95rem', lineHeight: 1.6, margin: 0 }}>
                The VQC provides competitive performance with classical models while offering enhanced capability to capture complex patterns.
              </p>
            </div>
          </div>

        </div>

        {/* Right Column: Dashbaord of Accuracy */}
        <div style={{ display: 'flex', flexDirection: 'column', gap: '2rem' }}>
          
          <div className="glass-panel" style={{ padding: '1.5rem', display: 'flex', flexDirection: 'column', gap: '1.5rem' }}>
            <h2 style={{ fontSize: '1.25rem', color: 'white', display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
              <Activity size={20} color="#00cec9" /> Real-time Metrics
            </h2>
            <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '1rem' }}>
              <StatCard title="Total Models" value={totalModels} icon={Layers} color="#667eea" delay={0} />
              <StatCard title="Peak Accuracy" value={bestAccuracy} icon={Activity} color="#00b894" delay={0.1} />
              <StatCard title="Quantum Deployments" value={quantumCount} icon={Zap} color="#fd79a8" delay={0.2} />
              <StatCard title="Classical Deployments" value={classicalCount} icon={Server} color="#00cec9" delay={0.3} />
            </div>
          </div>

          <div className="glass-panel" style={{ padding: '1.5rem', flex: 1, display: 'flex', flexDirection: 'column', gap: '1rem' }}>
            <h2 style={{ fontSize: '1.25rem', color: 'white', display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
              <TrendingUp size={20} color="#fd79a8" /> Accuracy Dashboard
            </h2>
            <p style={{ color: 'var(--text-secondary)', fontSize: '0.85rem' }}>Comparative performance across classical and quantum architectures.</p>
            
            {chartData.length > 0 ? (
              <div style={{ flex: 1, minHeight: 350 }}>
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={chartData} layout="vertical" margin={{ top: 10, right: 30, left: 10, bottom: 0 }}>
                    <XAxis type="number" domain={[0, 1]} hide />
                    <YAxis dataKey="name" type="category" width={100} tick={{fill: '#8892b0', fontSize: 11, width: 80}} />
                    <Tooltip 
                      contentStyle={{ backgroundColor: 'rgba(10, 10, 26, 0.95)', borderColor: 'rgba(255,255,255,0.1)', borderRadius: '8px' }}
                      formatter={(val) => [(val * 100).toFixed(2) + '%', 'Accuracy']}
                    />
                    <Bar dataKey="accuracy" radius={[0, 4, 4, 0]} barSize={24}>
                      {chartData.map((entry, index) => (
                        <Cell key={`cell-${index}`} fill={entry.type === 'quantum' ? '#764ba2' : '#00cec9'} />
                      ))}
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
                
                {/* Legend */}
                <div style={{ display: 'flex', justifyContent: 'center', gap: '1.5rem', marginTop: '1rem' }}>
                  <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', fontSize: '0.8rem', color: 'var(--text-secondary)' }}>
                    <div style={{ width: 12, height: 12, borderRadius: 2, background: '#764ba2' }}></div> Quantum
                  </div>
                  <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', fontSize: '0.8rem', color: 'var(--text-secondary)' }}>
                    <div style={{ width: 12, height: 12, borderRadius: 2, background: '#00cec9' }}></div> Classical
                  </div>
                </div>
              </div>
            ) : (
               <div style={{ flex: 1, display: 'flex', alignItems: 'center', justifyContent: 'center', color: 'var(--text-secondary)', fontSize: '0.9rem' }}>
                  No accuracy metrics available to plot.
               </div>
            )}
          </div>
          
        </div>
      </div>
    </div>
  );
}
