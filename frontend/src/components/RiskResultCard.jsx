// src/components/RiskResultCard.jsx

const RISK_CONFIG = {
  'Low Risk':  { cls: 'low',  icon: '✅', color: '#22c55e' },
  'Mid Risk':  { cls: 'mid',  icon: '⚠️', color: '#f59e0b' },
  'High Risk': { cls: 'high', icon: '🚨', color: '#ef4444' },
};

export default function RiskResultCard({ result }) {
  if (!result) {
    return (
      <div className="card" style={{ minHeight: 320 }}>
        <div className="empty-result">
          <div className="empty-result-icon">🩺</div>
          <p style={{ fontWeight: 600, color: 'var(--text-secondary)' }}>
            Enter patient vitals and click Predict
          </p>
          <p style={{ fontSize: '0.82rem' }}>
            The AI model will analyze 20 clinical features
          </p>
        </div>
      </div>
    );
  }

  const cfg = RISK_CONFIG[result.prediction] ?? RISK_CONFIG['Mid Risk'];

  return (
    <div className={`result-card ${cfg.cls}`}>
      <div className="result-icon-ring">{cfg.icon}</div>

      <div className={`result-label risk-${cfg.cls}`}>
        {result.prediction}
      </div>
      <div className="result-confidence">
        Confidence: {(result.confidence * 100).toFixed(1)}% &nbsp;·&nbsp;
        <span style={{ color: 'var(--text-muted)', fontSize: '0.8rem' }}>
          {result.model_used}
        </span>
      </div>

      {/* Probability bars */}
      <div className="prob-bars">
        {result.probabilities.map((p) => (
          <div className="prob-row" key={p.label}>
            <div className="prob-header">
              <span>{p.label}</span>
              <span style={{ color: p.color }}>{(p.probability * 100).toFixed(1)}%</span>
            </div>
            <div className="prob-track">
              <div
                className="prob-fill"
                style={{
                  width: `${p.probability * 100}%`,
                  background: p.color,
                  opacity: 0.85,
                }}
              />
            </div>
          </div>
        ))}
      </div>

      {/* Clinical flags */}
      {Object.entries(result.clinical_flags).some(([, v]) => v) && (
        <div className="flag-chips" style={{ marginTop: 16, justifyContent: 'center' }}>
          {result.clinical_flags.hypertension && (
            <span className="flag-chip">🔴 Hypertension</span>
          )}
          {result.clinical_flags.fever && (
            <span className="flag-chip mild">🌡️ Fever</span>
          )}
          {result.clinical_flags.tachycardia && (
            <span className="flag-chip mild">💓 Tachycardia</span>
          )}
          {result.clinical_flags.high_blood_sugar && (
            <span className="flag-chip">🍬 High Glucose</span>
          )}
        </div>
      )}

      {/* Recommendation */}
      <div className="result-recommendation">
        📋 {result.recommendation}
      </div>
    </div>
  );
}
