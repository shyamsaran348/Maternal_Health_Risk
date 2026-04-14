// src/pages/ResultsPage.jsx
import { useState, useEffect } from 'react';
import ModelComparisonTable from '../components/ModelComparisonTable';
import FeatureImportanceChart from '../components/FeatureImportanceChart';
import ConfusionMatrix from '../components/ConfusionMatrix';

const API = 'http://localhost:8000';

const KEY_STATS = [
  { label: 'Best Accuracy', value: '94.09%', sub: 'Soft Voting (Exp 1)', color: 'var(--accent)' },
  { label: 'High-Risk Recall', value: '98.18%', sub: 'SMOTE Trained (Exp 2)', color: 'var(--low-risk)' },
  { label: 'MLP Improvement', value: '+7.4%', sub: 'Synthetic vs Real Data', color: 'var(--mid-risk)' },
  { label: 'ROC-AUC', value: '0.9895', sub: 'Weighted Voting (Exp 1)', color: '#a855f7' },
];

export default function ResultsPage() {
  const [activeTab, setActiveTab] = useState('models');
  const [experiments, setExperiments] = useState([]);
  const [featureImportance, setFeatureImportance] = useState([]);
  const [cmData, setCmData] = useState({ 1: null, 2: null });
  const [cmExp, setCmExp] = useState(2);
  const [cmLoading, setCmLoading] = useState(false);

  useEffect(() => {
    // Load all data on mount
    fetch(`${API}/metrics/summary`)
      .then((r) => r.json())
      .then(setExperiments)
      .catch(() => {});

    fetch(`${API}/metrics/feature-importance`)
      .then((r) => r.json())
      .then(setFeatureImportance)
      .catch(() => {});

    // Load both CM data
    [1, 2].forEach((expNum) => {
      fetch(`${API}/metrics/confusion-matrix/${expNum}`)
        .then((r) => r.json())
        .then((d) => setCmData((prev) => ({ ...prev, [expNum]: d })))
        .catch(() => {});
    });
  }, []);

  return (
    <div className="page-content">
      {/* Hero */}
      <div className="hero-header fade-up">
        <div className="hero-eyebrow">📊 Research Dashboard</div>
        <h1>Experiment Results</h1>
        <p className="hero-subtitle">
          Comprehensive metrics from Experiment 1 (Real → Real) and Experiment 2 (SMOTE → Real).
          Basis for the two planned research papers.
        </p>
      </div>

      {/* Key stats row */}
      <div className="stats-row fade-up fade-up-1">
        {KEY_STATS.map((s, i) => (
          <div className="stat-card" key={i}>
            <div className="stat-label">{s.label}</div>
            <div className="stat-value" style={{ color: s.color }}>{s.value}</div>
            <div className="stat-sub">{s.sub}</div>
          </div>
        ))}
      </div>

      {/* Tab navigation */}
      <div className="research-tabs fade-up fade-up-2">
        {[
          { key: 'models',      label: '🤖 Model Comparison' },
          { key: 'features',   label: '📈 Feature Importance' },
          { key: 'confusion',  label: '🔢 Confusion Matrix' },
          { key: 'comparison', label: '⚖️ Exp 1 vs Exp 2' },
        ].map((t) => (
          <button
            key={t.key}
            className={`res-tab ${activeTab === t.key ? 'active' : ''}`}
            onClick={() => setActiveTab(t.key)}
          >
            {t.label}
          </button>
        ))}
      </div>

      {/* Tab content */}
      {activeTab === 'models' && (
        <div className="card fade-up">
          <div className="section-header">
            <div className="section-dot" />
            <h2>Model Performance Comparison</h2>
          </div>
          <ModelComparisonTable experiments={experiments} />
        </div>
      )}

      {activeTab === 'features' && (
        <div className="card fade-up">
          <div className="section-header">
            <div className="section-dot" />
            <h2>XGBoost Feature Importance</h2>
          </div>
          <p style={{ marginBottom: 20, fontSize: '0.85rem' }}>
            Top 12 features ranked by their contribution to the XGBoost model decision.
            Engineered features like <strong>SystolicBP_Squared</strong> and <strong>MAP</strong> show high importance.
          </p>
          <FeatureImportanceChart data={featureImportance} />
        </div>
      )}

      {activeTab === 'confusion' && (
        <div className="card fade-up">
          <div className="section-header">
            <div className="section-dot" />
            <h2>Confusion Matrix</h2>
          </div>
          <div className="exp-toggle" style={{ marginBottom: 20 }}>
            {[1, 2].map((n) => (
              <button
                key={n}
                className={`exp-btn ${cmExp === n ? 'active' : ''}`}
                onClick={() => setCmExp(n)}
              >
                Experiment {n}
              </button>
            ))}
          </div>
          <ConfusionMatrix data={cmData[cmExp]} loading={!cmData[cmExp]} />
        </div>
      )}

      {activeTab === 'comparison' && (
        <div className="fade-up">
          <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 20 }}>
            {/* Exp 1 */}
            <div className="card">
              <div className="section-header">
                <div className="section-dot" />
                <h2>Experiment 1</h2>
              </div>
              <p style={{ fontSize: '0.82rem', marginBottom: 20 }}>Real Clinical Data → Real Test Set</p>

              {[
                { label: 'Best Model', value: 'Soft Voting Ensemble', highlight: true },
                { label: 'Accuracy', value: '94.09%', highlight: true },
                { label: 'High-Risk Recall', value: '96.36%' },
                { label: 'MLP Accuracy', value: '77.34%' },
                { label: 'ROC-AUC', value: '0.9890' },
                { label: 'Train Samples', value: '811' },
              ].map((r) => (
                <div key={r.label} style={{
                  display: 'flex',
                  justifyContent: 'space-between',
                  padding: '10px 0',
                  borderBottom: '1px solid var(--border)',
                  fontSize: '0.88rem',
                }}>
                  <span style={{ color: 'var(--text-muted)' }}>{r.label}</span>
                  <span style={{ fontWeight: 700, color: r.highlight ? 'var(--accent)' : 'var(--text-primary)' }}>{r.value}</span>
                </div>
              ))}
            </div>

            {/* Exp 2 */}
            <div className="card" style={{ borderColor: 'rgba(34,197,94,0.2)' }}>
              <div className="section-header">
                <div className="section-dot" style={{ background: 'var(--low-risk)' }} />
                <h2>Experiment 2</h2>
                <span className="risk-badge low" style={{ fontSize: '0.65rem' }}>Superior Recall</span>
              </div>
              <p style={{ fontSize: '0.82rem', marginBottom: 20 }}>SMOTE Synthetic (4500 samples) → Real Test Set</p>

              {[
                { label: 'Best Model', value: 'Hierarchical Cascade', highlight: true },
                { label: 'Accuracy', value: '94.09%', highlight: true },
                { label: 'High-Risk Recall', value: '98.18% ↑', color: 'var(--low-risk)', highlight: true },
                { label: 'MLP Accuracy', value: '84.73% ↑', color: 'var(--low-risk)' },
                { label: 'ROC-AUC', value: '0.9859' },
                { label: 'Train Samples', value: '4,500 synthetic' },
              ].map((r) => (
                <div key={r.label} style={{
                  display: 'flex',
                  justifyContent: 'space-between',
                  padding: '10px 0',
                  borderBottom: '1px solid var(--border)',
                  fontSize: '0.88rem',
                }}>
                  <span style={{ color: 'var(--text-muted)' }}>{r.label}</span>
                  <span style={{ fontWeight: 700, color: r.color ?? (r.highlight ? 'var(--low-risk)' : 'var(--text-primary)') }}>{r.value}</span>
                </div>
              ))}
            </div>
          </div>

          {/* Key takeaway */}
          <div className="card" style={{ marginTop: 20, borderColor: 'rgba(59,130,246,0.2)', background: 'rgba(59,130,246,0.04)' }}>
            <h3 style={{ marginBottom: 12 }}>📝 Key Research Finding</h3>
            <p style={{ lineHeight: 1.8 }}>
              Training on <strong>synthetic SMOTE data</strong> achieved <strong>identical accuracy (94.09%)</strong> to
              real-data training, while improving High-Risk Recall by <strong style={{ color: 'var(--low-risk)' }}>+1.82 percentage points (96.36% → 98.18%)</strong>.
              Neural networks (MLP) improved by <strong style={{ color: 'var(--mid-risk)' }}>+7.4%</strong> due to larger training size.
              This supports the viability of <strong>privacy-preserving synthetic training</strong> in clinical settings.
            </p>
          </div>
        </div>
      )}
    </div>
  );
}
