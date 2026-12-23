import React from "react";
import {
  Activity,
  BarChart3,
  Calendar,
  Home,
  Layers,
  Monitor,
  RefreshCw,
  TrendingUp,
  Trophy,
  Zap
} from "lucide-react";

const PULSE_ICONS = {
  leader: { Icon: Trophy, cls: "blue" },
  defensive: { Icon: Zap, cls: "purple" },
  best_sharpe: { Icon: Layers, cls: "teal" },
  benchmark: { Icon: TrendingUp, cls: "indigo" }
};

const WORKSPACE_TABS = [
  { id: "home", label: "Overview", icon: Home },
  { id: "strategies", label: "Strategies & Factors", icon: BarChart3 },
  { id: "portfolio", label: "Portfolio Lab", icon: Layers },
  { id: "risk", label: "Risk & Derivatives", icon: Activity },
  { id: "stock_trade", label: "Stock Lab & Trade Desk", icon: Monitor }
];

export default function HeroBanner({ meta, pulse, activeTab, onSelectTab }) {
  const fmtPct = (v) => (v == null ? "N/A" : `${(v * 100).toFixed(2)}%`);

  return (
    <>
      <section className="hero-banner">
        <svg className="hero-wave-svg" viewBox="0 0 600 220" preserveAspectRatio="none">
          <defs>
            <linearGradient id="qpWave1" x1="0%" y1="0%" x2="100%" y2="0%">
              <stop offset="0%" stopColor="#60a5fa" stopOpacity="0.05" />
              <stop offset="50%" stopColor="#a78bfa" stopOpacity="0.55" />
              <stop offset="100%" stopColor="#c084fc" stopOpacity="0.85" />
            </linearGradient>
            <linearGradient id="qpWave2" x1="0%" y1="0%" x2="100%" y2="100%">
              <stop offset="0%" stopColor="#38bdf8" stopOpacity="0.05" />
              <stop offset="100%" stopColor="#818cf8" stopOpacity="0.6" />
            </linearGradient>
          </defs>
          {[0, 1, 2, 3, 4, 5, 6].map((i) => (
            <path
              key={i}
              d={`M ${20 + i * 16} ${195 - i * 8} C ${190 + i * 14} ${25 + i * 12}, ${350 - i * 10} ${175 - i * 11}, 610 ${18 + i * 14}`}
              fill="none"
              stroke={i % 2 === 0 ? "url(#qpWave1)" : "url(#qpWave2)"}
              strokeWidth={1.6}
            />
          ))}
        </svg>

        <div className="hero-content">
          <div className="hero-top-row">
            <div className="hero-logo-box">Q</div>
            <div>
              <h1 className="hero-title">NSE QuantPulse Studio</h1>
              <p className="hero-subtitle">
                Institutional Indian Equity Research, Multi-Factor Backtesting, Bayesian &amp; HRP
                Portfolio Construction, Derivatives Hedging, and Stochastic Volatility Analytics.
              </p>
            </div>
          </div>

          <div className="hero-pills">
            <span className="hero-pill">
              <Layers size={14} />
              {meta?.n_assets ?? 20} NSE Assets (.NS)
            </span>
            <span className="hero-pill">
              <Calendar size={14} />
              {meta?.start_date ?? "Dec 2019"} → {meta?.end_date ?? "Dec 2026"}
            </span>
            <span className="hero-pill">
              <RefreshCw size={14} />
              {meta?.rebalance_label ?? "Quarterly"} Rebalance
            </span>
            <span className="hero-pill mint">
              <BarChart3 size={14} />
              {meta?.primary_strategy_name ?? "Multi-Factor Composite"}: {fmtPct(meta?.primary_cagr)}
            </span>
            <span className="hero-pill">
              <TrendingUp size={14} />
              Nifty 50: {fmtPct(meta?.nifty_cagr)}
            </span>
          </div>
        </div>
      </section>

      <section className="pulse-grid">
        {(pulse || []).map((card) => {
          const metaIcon = PULSE_ICONS[card.id] || PULSE_ICONS.leader;
          const Icon = metaIcon.Icon;
          return (
            <div key={card.id} className="pulse-card">
              <div className="pulse-head">
                <div className="pulse-title-group">
                  <span className={`pulse-icon-tile ${metaIcon.cls}`}>
                    <Icon size={15} />
                  </span>
                  <span className="pulse-tag">{card.tag}</span>
                </div>
                <span className={`badge-pill ${card.tone}`}>{card.badge}</span>
              </div>
              <div className="pulse-main-title">{card.title}</div>
              <div className="pulse-main-val">{card.value}</div>
              <div className="pulse-sub">{card.sub}</div>
            </div>
          );
        })}
      </section>

      <div className="workspace-bar">
        {WORKSPACE_TABS.map((tab) => {
          const Icon = tab.icon;
          return (
            <button
              key={tab.id}
              type="button"
              className={`ws-tab-btn ${activeTab === tab.id ? "active" : ""}`}
              onClick={() => onSelectTab(tab.id)}
            >
              <Icon size={15} />
              <span>{tab.label}</span>
            </button>
          );
        })}
      </div>
    </>
  );
}
