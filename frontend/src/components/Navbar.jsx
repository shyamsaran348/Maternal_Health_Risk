// src/components/Navbar.jsx
export default function Navbar({ activePage, setActivePage }) {
  return (
    <nav className="navbar">
      <div className="navbar-brand">
        <div className="navbar-logo">🩺</div>
        <span className="navbar-title">
          Maternal<span>Health</span>AI
        </span>
        <span className="navbar-badge">Research Demo</span>
      </div>

      <div className="navbar-tabs">
        <button
          className={`nav-tab ${activePage === 'predictor' ? 'active' : ''}`}
          onClick={() => setActivePage('predictor')}
        >
          🔍 Risk Predictor
        </button>
        <button
          className={`nav-tab ${activePage === 'results' ? 'active' : ''}`}
          onClick={() => setActivePage('results')}
        >
          📊 Research Results
        </button>
      </div>
    </nav>
  );
}
