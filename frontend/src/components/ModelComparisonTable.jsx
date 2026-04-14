// src/components/ModelComparisonTable.jsx
import { useState } from 'react';

export default function ModelComparisonTable({ experiments }) {
  const [selectedExp, setSelectedExp] = useState(0);

  if (!experiments || experiments.length === 0) {
    return <div className="loading-row"><div className="spinner" /><span>Loading metrics…</span></div>;
  }

  const exp = experiments[selectedExp];
  if (!exp) return null;

  const sorted = [...(exp.metrics || [])].sort((a, b) => b.accuracy - a.accuracy);
  const bestAcc = sorted[0]?.accuracy ?? 1;

  return (
    <div>
      {/* Experiment selector */}
      <div className="exp-toggle">
        {experiments.map((e, i) => (
          <button
            key={i}
            className={`exp-btn ${selectedExp === i ? 'active' : ''}`}
            onClick={() => setSelectedExp(i)}
          >
            {e.experiment}
          </button>
        ))}
      </div>

      <p style={{ fontSize: '0.85rem', marginBottom: 16, color: 'var(--text-muted)' }}>
        <strong style={{ color: 'var(--text-secondary)' }}>{exp.description}</strong>
      </p>

      <div style={{ overflowX: 'auto' }}>
        <table className="model-table">
          <thead>
            <tr>
              <th>Model</th>
              <th>Accuracy</th>
              <th>High-Risk Recall</th>
              <th>ROC-AUC</th>
            </tr>
          </thead>
          <tbody>
            {sorted.map((m, i) => (
              <tr key={i} className={i === 0 ? 'best-row' : ''}>
                <td>
                  {i === 0 && <span style={{ marginRight: 6 }}>🏆</span>}
                  {m.model}
                </td>
                <td>
                  <div className="acc-bar-wrap">
                    <div className="acc-bar-track">
                      <div
                        className="acc-bar-fill"
                        style={{ width: `${(m.accuracy / bestAcc) * 100}%` }}
                      />
                    </div>
                    <span style={{ minWidth: 52, fontWeight: 700, fontSize: '0.87rem' }}>
                      {(m.accuracy * 100).toFixed(2)}%
                    </span>
                  </div>
                </td>
                <td>
                  <span style={{
                    color: m.high_risk_recall >= 0.95 ? 'var(--low-risk)'
                         : m.high_risk_recall >= 0.90 ? 'var(--mid-risk)'
                         : 'var(--high-risk)',
                    fontWeight: 700,
                  }}>
                    {(m.high_risk_recall * 100).toFixed(2)}%
                  </span>
                </td>
                <td style={{ color: 'var(--text-secondary)' }}>
                  {m.roc_auc_ovr != null ? m.roc_auc_ovr.toFixed(4) : '—'}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
