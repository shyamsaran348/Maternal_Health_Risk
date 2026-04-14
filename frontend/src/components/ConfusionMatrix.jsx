// src/components/ConfusionMatrix.jsx
import { useState } from 'react';

const LABELS = ['Low Risk', 'Mid Risk', 'High Risk'];

function cellColor(value, rowTotal) {
  const intensity = rowTotal > 0 ? value / rowTotal : 0;
  if (intensity > 0.6)  return `rgba(59,130,246,${0.2 + intensity * 0.5})`;
  if (intensity > 0.1)  return `rgba(245,158,11,${0.15 + intensity * 0.4})`;
  return `rgba(239,68,68,${0.08 + intensity * 0.3})`;
}

export default function ConfusionMatrix({ data, loading }) {
  const [hover, setHover] = useState(null);

  if (loading) return <div className="loading-row"><div className="spinner" /><span>Loading…</span></div>;
  if (!data || !data.matrix || data.matrix.length === 0) {
    return <p style={{ color: 'var(--text-muted)', padding: 20 }}>No confusion matrix data available.</p>;
  }

  const { matrix } = data;
  const labels = data.labels ?? LABELS;

  return (
    <div>
      <p style={{ fontSize: '0.82rem', color: 'var(--text-muted)', marginBottom: 16 }}>
        Rows = actual class, Columns = predicted class. Diagonal = correct predictions.
      </p>

      {/* Column headers */}
      <div style={{ display: 'flex', gap: 4, marginBottom: 4 }}>
        <div style={{ width: 80 }} />  {/* spacer for row labels */}
        {['', ...labels].map((l, i) => (
          <div key={i} style={{
            width: 80,
            textAlign: 'center',
            fontSize: '0.7rem',
            fontWeight: 700,
            color: 'var(--text-muted)',
            textTransform: 'uppercase',
            letterSpacing: '0.06em',
          }}>
            {i === 0 ? 'Pred ↓' : l.split(' ')[0]}
          </div>
        ))}
      </div>

      {/* Matrix rows */}
      {matrix.map((row, ri) => {
        const rowTotal = row.reduce((a, b) => a + b, 0);
        return (
          <div key={ri} style={{ display: 'flex', gap: 4, marginBottom: 4, alignItems: 'center' }}>
            {/* Row label */}
            <div style={{
              width: 76,
              fontSize: '0.7rem',
              fontWeight: 700,
              color: 'var(--text-muted)',
              textTransform: 'uppercase',
              letterSpacing: '0.06em',
              paddingRight: 8,
              textAlign: 'right',
            }}>
              {labels[ri]?.split(' ')[0]}
            </div>
            {row.map((val, ci) => {
              const isDiag = ri === ci;
              const isHovered = hover?.r === ri && hover?.c === ci;
              return (
                <div
                  key={ci}
                  className="cm-cell"
                  onMouseEnter={() => setHover({ r: ri, c: ci })}
                  onMouseLeave={() => setHover(null)}
                  style={{
                    background: isDiag
                      ? `rgba(59,130,246,${0.15 + (val / rowTotal) * 0.5})`
                      : `rgba(239,68,68,${0.05 + (val / rowTotal) * 0.5})`,
                    border: isDiag
                      ? '1px solid rgba(59,130,246,0.4)'
                      : val > 0 ? '1px solid rgba(239,68,68,0.25)' : '1px solid var(--border)',
                    color: isDiag ? '#93c5fd' : val > 0 ? '#fca5a5' : 'var(--text-muted)',
                    transform: isHovered ? 'scale(1.1)' : 'scale(1)',
                  }}
                  title={`True: ${labels[ri]}, Pred: ${labels[ci]} → ${val} (${rowTotal > 0 ? ((val/rowTotal)*100).toFixed(1) : 0}%)`}
                >
                  {val}
                </div>
              );
            })}
          </div>
        );
      })}

      {/* Legend */}
      <div style={{ display: 'flex', gap: 16, marginTop: 16, fontSize: '0.78rem', color: 'var(--text-muted)' }}>
        <span style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
          <span style={{ width: 12, height: 12, borderRadius: 3, background: 'rgba(59,130,246,0.5)', display: 'inline-block' }} />
          Correct
        </span>
        <span style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
          <span style={{ width: 12, height: 12, borderRadius: 3, background: 'rgba(239,68,68,0.4)', display: 'inline-block' }} />
          Misclassified
        </span>
      </div>
    </div>
  );
}
