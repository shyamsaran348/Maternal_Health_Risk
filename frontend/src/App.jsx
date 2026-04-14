// src/App.jsx
import { useState } from 'react';
import './index.css';
import './App.css';
import Navbar from './components/Navbar';
import PredictorPage from './pages/PredictorPage';
import ResultsPage from './pages/ResultsPage';

export default function App() {
  const [activePage, setActivePage] = useState('predictor');

  return (
    <div className="app-layout">
      <Navbar activePage={activePage} setActivePage={setActivePage} />

      <main>
        {activePage === 'predictor' && <PredictorPage />}
        {activePage === 'results'   && <ResultsPage />}
      </main>

      <footer className="footer">
        <span>MaternalHealthAI — Research Demo &nbsp;·&nbsp; Soft Voting Ensemble (XGBoost + Extra Trees + Random Forest)</span>
        <span style={{ color: 'var(--accent)' }}>94.09% Accuracy · 98.18% High-Risk Recall</span>
      </footer>
    </div>
  );
}
