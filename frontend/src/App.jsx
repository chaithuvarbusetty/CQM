import React from 'react';
import { BrowserRouter as Router, Routes, Route, Link, useLocation } from 'react-router-dom';
import { Home, BrainCircuit, Activity, Database, Zap, ShieldCheck } from 'lucide-react';
import './index.css';

// We will build these pages next
import Dashboard from './pages/Dashboard';
import Predict from './pages/Predict';
import TrainModel from './pages/TrainModel';

const Sidebar = () => {
  const location = useLocation();
  const [isApiConnected, setIsApiConnected] = React.useState(true);

  React.useEffect(() => {
    fetch('http://localhost:5002/')
      .then(res => res.json())
      .catch(() => setIsApiConnected(false));
  }, []);

  const navItems = [
    { name: 'Dashboard', path: '/', icon: Home },
    { name: 'Train Model', path: '/train', icon: Zap },
    { name: 'Predict', path: '/predict', icon: BrainCircuit },
  ];

  return (
    <aside className="glass-panel" style={{
      width: '280px',
      position: 'fixed',
      top: '1rem',
      bottom: '1rem',
      left: '1rem',
      display: 'flex',
      flexDirection: 'column',
      padding: '2rem 1.5rem',
      zIndex: 50
    }}>
      <div style={{ display: 'flex', alignItems: 'center', gap: '0.75rem', marginBottom: '3rem' }}>
        <div style={{ 
          background: 'linear-gradient(135deg, var(--accent-blue), var(--accent-purple))',
          padding: '0.5rem',
          borderRadius: '10px',
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'center'
        }}>
          <Activity color="white" size={24} />
        </div>
        <h1 style={{ fontSize: '1.25rem', fontWeight: 700, margin: 0, letterSpacing: '-0.5px' }}>
          CQM <span className="gradient-text">Studio</span>
        </h1>
      </div>

      <nav style={{ flex: 1, display: 'flex', flexDirection: 'column', gap: '0.5rem' }}>
        <div style={{ fontSize: '0.75rem', textTransform: 'uppercase', letterSpacing: '1px', color: 'var(--text-secondary)', marginBottom: '0.5rem', fontWeight: 600 }}>
          Navigation
        </div>
        
        {navItems.map((item) => {
          const isActive = location.pathname === item.path;
          return (
            <Link 
              key={item.path} 
              to={item.path}
              style={{
                display: 'flex',
                alignItems: 'center',
                gap: '1rem',
                padding: '0.85rem 1rem',
                borderRadius: '8px',
                color: isActive ? 'white' : 'var(--text-secondary)',
                background: isActive ? 'rgba(102, 126, 234, 0.15)' : 'transparent',
                borderLeft: isActive ? '3px solid var(--accent-blue)' : '3px solid transparent',
                textDecoration: 'none',
                fontWeight: isActive ? 600 : 500,
                transition: 'all 0.2s ease'
              }}
            >
              <item.icon size={20} color={isActive ? 'var(--accent-blue)' : 'var(--text-secondary)'} />
              {item.name}
            </Link>
          );
        })}
      </nav>

      <div style={{ marginTop: 'auto', padding: '1rem', background: 'rgba(0,0,0,0.2)', borderRadius: '12px' }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: '0.75rem' }}>
          <div style={{ position: 'relative', width: 12, height: 12 }}>
            <div style={{
              width: 12, height: 12, borderRadius: '50%', 
              backgroundColor: isApiConnected ? 'var(--accent-green)' : 'var(--accent-danger)',
              animation: isApiConnected ? 'pulseGlow 2s infinite' : 'none'
            }} />
          </div>
          <span style={{ fontSize: '0.85rem', fontWeight: 500, color: 'var(--text-secondary)' }}>
            Backend API
          </span>
        </div>
        <div style={{ fontSize: '0.75rem', color: 'var(--text-secondary)', marginTop: '0.5rem', fontFamily: 'monospace' }}>
          {isApiConnected ? '✓ Connected to :5002' : '✗ Offline'}
        </div>
      </div>
    </aside>
  );
};

function App() {
  return (
    <Router>
      <div className="app-container">
        <Sidebar />
        <main className="main-content animate-fade-in">
          <Routes>
            <Route path="/" element={<Dashboard />} />
            <Route path="/train" element={<TrainModel />} />
            <Route path="/predict" element={<Predict />} />
          </Routes>
        </main>
      </div>
    </Router>
  );
}

export default App;
