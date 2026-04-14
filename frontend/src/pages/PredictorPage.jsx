// src/pages/PredictorPage.jsx
import { useState } from 'react';
import RiskResultCard from '../components/RiskResultCard';

const API = 'http://localhost:8000';

const DEFAULTS = {
  age: 28,
  systolic_bp: 120,
  diastolic_bp: 80,
  blood_sugar: 7.5,
  body_temp: 98.6,
  heart_rate: 76,
};

const RANGES = {
  age:         { min: 10, max: 70, step: 1,    label: 'Age', unit: 'yrs' },
  systolic_bp: { min: 60, max: 200, step: 1,   label: 'Systolic BP', unit: 'mmHg' },
  diastolic_bp:{ min: 40, max: 140, step: 1,   label: 'Diastolic BP', unit: 'mmHg' },
  blood_sugar: { min: 4.0, max: 20.0, step: 0.1, label: 'Blood Glucose', unit: 'mmol/L' },
  body_temp:   { min: 95.0, max: 105.0, step: 0.1, label: 'Body Temp', unit: '°F' },
  heart_rate:  { min: 40, max: 160, step: 1,   label: 'Heart Rate', unit: 'bpm' },
};

function RangeInput({ field, value, onChange }) {
  const cfg = RANGES[field];
  const pct = ((value - cfg.min) / (cfg.max - cfg.min)) * 100;
  return (
    <div className="input-group">
      <label className="input-label">{cfg.label}</label>
      <div className="range-row">
        <input
          type="range"
          min={cfg.min}
          max={cfg.max}
          step={cfg.step}
          value={value}
          onChange={(e) => onChange(field, parseFloat(e.target.value))}
          style={{ '--range-pct': `${pct}%`, flex: 1 }}
        />
        <span className="range-value">{value}<span style={{ fontSize: '0.65rem', color: 'var(--text-muted)', marginLeft: 2 }}>{cfg.unit}</span></span>
      </div>
    </div>
  );
}

export default function PredictorPage() {
  const [form, setForm] = useState(DEFAULTS);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');

  const handleChange = (field, val) =>
    setForm((f) => ({ ...f, [field]: val }));

  // Live clinical flags
  const flags = {
    hypertension: form.systolic_bp >= 140,
    fever: form.body_temp >= 99.5,
    tachycardia: form.heart_rate >= 100,
    high_blood_sugar: form.blood_sugar >= 11.0,
  };
  const anyFlag = Object.values(flags).some(Boolean);

  const handlePreset = (preset) => {
    const presets = {
      normal:   { age: 25, systolic_bp: 118, diastolic_bp: 75, blood_sugar: 6.5, body_temp: 98.2, heart_rate: 72 },
      midRisk:  { age: 32, systolic_bp: 132, diastolic_bp: 88, blood_sugar: 9.5, body_temp: 99.0, heart_rate: 92 },
      highRisk: { age: 45, systolic_bp: 155, diastolic_bp: 100, blood_sugar: 14.0, body_temp: 100.2, heart_rate: 108 },
    };
    setForm(presets[preset]);
    setResult(null);
  };

  const handlePredict = async () => {
    setLoading(true);
    setError('');
    try {
      const res = await fetch(`${API}/predict`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(form),
      });
      if (!res.ok) {
        const err = await res.json();
        throw new Error(err.detail || 'Prediction failed');
      }
      const data = await res.json();
      setResult(data);
    } catch (e) {
      setError(e.message);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="page-content">
      {/* Hero */}
      <div className="hero-header fade-up">
        <div className="hero-eyebrow">🩺 Clinical Decision Support</div>
        <h1>Maternal Risk Predictor</h1>
        <p className="hero-subtitle">
          Enter patient vitals to receive an instant AI-powered risk assessment
          using our Soft Voting Ensemble with <strong>94.09% accuracy</strong>.
        </p>
      </div>

      {/* Quick presets */}
      <div style={{ display: 'flex', gap: 8, justifyContent: 'center', marginBottom: 28 }} className="fade-up fade-up-1">
        <span style={{ fontSize: '0.8rem', color: 'var(--text-muted)', alignSelf: 'center' }}>Quick presets:</span>
        {[
          { key: 'normal', label: '🟢 Normal Patient', },
          { key: 'midRisk', label: '🟡 Mid-Risk Patient' },
          { key: 'highRisk', label: '🔴 High-Risk Patient' },
        ].map((p) => (
          <button
            key={p.key}
            onClick={() => handlePreset(p.key)}
            style={{
              padding: '6px 14px',
              borderRadius: 'var(--radius-sm)',
              border: '1px solid var(--border)',
              background: 'var(--bg-card)',
              color: 'var(--text-secondary)',
              fontSize: '0.8rem',
              fontWeight: 600,
              cursor: 'pointer',
              fontFamily: 'inherit',
              transition: 'var(--transition)',
            }}
            onMouseEnter={(e) => e.target.style.borderColor = 'var(--accent)'}
            onMouseLeave={(e) => e.target.style.borderColor = 'var(--border)'}
          >
            {p.label}
          </button>
        ))}
      </div>

      {/* Main layout */}
      <div className="predictor-layout">
        {/* Form Card */}
        <div className="card fade-up fade-up-2">
          <div className="section-header" style={{ marginBottom: 24 }}>
            <div className="section-dot" />
            <h3>Patient Vitals</h3>
          </div>

          <div className="form-grid">
            {Object.keys(RANGES).map((field) => (
              <RangeInput
                key={field}
                field={field}
                value={form[field]}
                onChange={handleChange}
              />
            ))}
          </div>

          {/* Live flags */}
          {anyFlag && (
            <div className="flag-chips" style={{ marginTop: 20 }}>
              <span style={{ fontSize: '0.75rem', color: 'var(--text-muted)', alignSelf: 'center' }}>Live alerts:</span>
              {flags.hypertension && <span className="flag-chip">🔴 Hypertension (SBP ≥ 140)</span>}
              {flags.fever && <span className="flag-chip mild">🌡️ Fever (Temp ≥ 99.5°F)</span>}
              {flags.tachycardia && <span className="flag-chip mild">💓 Tachycardia (HR ≥ 100 bpm)</span>}
              {flags.high_blood_sugar && <span className="flag-chip">🍬 Hyperglycemia (BS ≥ 11.0)</span>}
            </div>
          )}

          {error && (
            <div style={{
              marginTop: 16,
              padding: '12px 16px',
              background: 'var(--high-risk-bg)',
              border: '1px solid rgba(239,68,68,0.3)',
              borderRadius: 'var(--radius-sm)',
              color: '#fca5a5',
              fontSize: '0.85rem',
            }}>
              ⚠️ {error} — Make sure the backend is running on port 8000.
            </div>
          )}

          <div style={{ marginTop: 28 }}>
            <button
              className="btn-primary full-width"
              onClick={handlePredict}
              disabled={loading}
            >
              {loading ? <><div className="spinner" style={{ width: 18, height: 18 }} /> Analyzing…</> : '🔍 Predict Maternal Risk'}
            </button>
          </div>
        </div>

        {/* Result Sidebar */}
        <div className="fade-up fade-up-3">
          <div className="section-header" style={{ marginBottom: 16 }}>
            <div className="section-dot" />
            <h3>Risk Assessment</h3>
          </div>
          <RiskResultCard result={result} />

          {result && (
            <div style={{ marginTop: 16, display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 12 }}>
              {[
                { label: 'Pulse Pressure', value: `${(form.systolic_bp - form.diastolic_bp).toFixed(0)} mmHg` },
                { label: 'MAP', value: `${((form.systolic_bp + 2 * form.diastolic_bp) / 3).toFixed(0)} mmHg` },
              ].map((stat) => (
                <div key={stat.label} className="stat-card card-sm" style={{ padding: '14px 16px' }}>
                  <div className="stat-label">{stat.label}</div>
                  <div style={{ fontSize: '1.4rem', fontWeight: 800, color: 'var(--accent)' }}>{stat.value}</div>
                </div>
              ))}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
