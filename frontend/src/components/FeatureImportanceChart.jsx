// src/components/FeatureImportanceChart.jsx
import {
  BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer, Cell,
} from 'recharts';

const COLORS = [
  '#3b82f6','#6366f1','#8b5cf6','#a855f7',
  '#ec4899','#06b6d4','#14b8a6','#22c55e',
  '#84cc16','#eab308','#f97316','#ef4444',
];

export default function FeatureImportanceChart({ data }) {
  if (!data || data.length === 0) {
    return <div className="loading-row"><div className="spinner" /><span>Loading feature importance…</span></div>;
  }

  const top12 = data.slice(0, 12);

  const CustomTooltip = ({ active, payload }) => {
    if (active && payload?.length) {
      const d = payload[0].payload;
      return (
        <div style={{
          background: 'var(--bg-card)',
          border: '1px solid var(--border)',
          borderRadius: 8,
          padding: '10px 14px',
          fontSize: '0.82rem',
        }}>
          <p style={{ color: 'var(--text-primary)', fontWeight: 700 }}>{d.feature}</p>
          <p style={{ color: 'var(--accent)' }}>Importance: {(d.importance * 100).toFixed(2)}%</p>
        </div>
      );
    }
    return null;
  };

  return (
    <ResponsiveContainer width="100%" height={340}>
      <BarChart
        data={top12}
        layout="vertical"
        margin={{ left: 100, right: 20, top: 4, bottom: 4 }}
      >
        <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.05)" horizontal={false} />
        <XAxis
          type="number"
          tickFormatter={(v) => `${(v * 100).toFixed(1)}%`}
          tick={{ fill: 'var(--text-muted)', fontSize: 11 }}
          axisLine={false}
          tickLine={false}
        />
        <YAxis
          type="category"
          dataKey="feature"
          tick={{ fill: 'var(--text-secondary)', fontSize: 12 }}
          axisLine={false}
          tickLine={false}
          width={105}
        />
        <Tooltip content={<CustomTooltip />} cursor={{ fill: 'rgba(255,255,255,0.03)' }} />
        <Bar dataKey="importance" radius={[0, 4, 4, 0]}>
          {top12.map((_, i) => (
            <Cell key={i} fill={COLORS[i % COLORS.length]} opacity={0.85} />
          ))}
        </Bar>
      </BarChart>
    </ResponsiveContainer>
  );
}
