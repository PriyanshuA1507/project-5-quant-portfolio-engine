import React, { useState } from "react";
import {
  Activity,
  BarChart3,
  ChevronDown,
  ChevronRight,
  ChevronsLeft,
  ChevronsRight,
  Home,
  Layers,
  Monitor
} from "lucide-react";

const NAV_ITEMS = [
  { id: "home", label: "Home", icon: Home },
  { id: "strategies", label: "Strategies & Factors", icon: BarChart3 },
  { id: "portfolio", label: "Portfolio Lab", icon: Layers },
  { id: "risk", label: "Risk & Derivatives", icon: Activity },
  { id: "stock_trade", label: "Stock Lab & Trade Desk", icon: Monitor }
];

export default function Sidebar({
  activeTab,
  onSelectTab,
  universeMeta,
  presetName,
  onPresetChange,
  params,
  onParamsChange,
  customTickerInput,
  onCustomTickerChange,
  onToggleTicker
}) {
  const [collapsed, setCollapsed] = useState(false);
  const [openSec1, setOpenSec1] = useState(true);
  const [openStocks, setOpenStocks] = useState(false);
  const [openSec2, setOpenSec2] = useState(false);
  const [openSec3, setOpenSec3] = useState(false);

  const presets = universeMeta?.presets || {};
  const allAvailableTickers = [
    ...(universeMeta?.nse_equities || []),
    ...(universeMeta?.multi_asset_etfs || [])
  ];
  const strategyLabels = universeMeta?.strategy_labels || {};
  const factorStrategies = [
    "multi_factor",
    "momentum",
    "low_volatility",
    "value",
    "quality",
    "equal_weight"
  ];

  return (
    <aside className={`sidebar ${collapsed ? "collapsed" : ""}`}>
      <div className="sb-brand-row">
        <div className="sb-brand">
          <div className="brand-orb">Q</div>
          {!collapsed && (
            <div className="sb-brand-text">
              <span className="sb-brand-name">QuantPulse</span>
              <span className="sb-brand-sub">Studio</span>
            </div>
          )}
        </div>
        <button
          type="button"
          className="sb-collapse-btn"
          onClick={() => setCollapsed((v) => !v)}
          title={collapsed ? "Expand sidebar" : "Collapse sidebar"}
        >
          {collapsed ? <ChevronsRight size={17} /> : <ChevronsLeft size={17} />}
        </button>
      </div>

      <nav className="sb-nav">
        {NAV_ITEMS.map((item) => {
          const Icon = item.icon;
          return (
            <button
              key={item.id}
              type="button"
              className={`sb-nav-item ${activeTab === item.id ? "active" : ""}`}
              onClick={() => onSelectTab(item.id)}
              title={item.label}
            >
              <Icon size={17} />
              {!collapsed && <span>{item.label}</span>}
            </button>
          );
        })}
      </nav>

      {!collapsed && (
        <>
          <div className="sb-divider" />
          <div className="sb-controls-head">
            <span className="sb-controls-title">QuantPulse Controls</span>
            <span className="live-badge">NSE · LIVE</span>
          </div>
          <p className="sb-controls-desc">
            Tune your NSE stock universe, factor rules, Indian taxes, and tail-risk parameters below.
          </p>

          <div className="accordion-card">
            <button
              type="button"
              className="accordion-trigger"
              onClick={() => setOpenSec1((v) => !v)}
            >
              <span>1. Market Universe &amp; Horizon</span>
              {openSec1 ? <ChevronDown size={15} /> : <ChevronRight size={15} />}
            </button>
            {openSec1 && (
              <div className="accordion-body">
                <div>
                  <div className="field-label">
                    <span>Universe Preset</span>
                  </div>
                  <select
                    className="qp-select"
                    value={presetName}
                    onChange={(e) => onPresetChange(e.target.value)}
                  >
                    {Object.keys(presets).map((name) => (
                      <option key={name} value={name}>
                        {name}
                      </option>
                    ))}
                  </select>
                </div>

                <div>
                  <div className="field-label">
                    <span>Historical Window (Years)</span>
                    <span className="mono">{params.years}</span>
                  </div>
                  <input
                    className="qp-range"
                    type="range"
                    min={3}
                    max={10}
                    value={params.years}
                    onChange={(e) => onParamsChange({ years: Number(e.target.value) })}
                  />
                </div>

                <div>
                  <div className="field-label">
                    <span>Add Custom NSE Tickers</span>
                  </div>
                  <input
                    className="qp-input"
                    type="text"
                    value={customTickerInput}
                    placeholder="e.g. BAJAJFINSV, ADANIPORTS"
                    onChange={(e) => onCustomTickerChange(e.target.value)}
                  />
                </div>
              </div>
            )}
          </div>

          <div className="accordion-card">
            <button
              type="button"
              className="accordion-trigger"
              onClick={() => setOpenStocks((v) => !v)}
            >
              <span>Edit Individual Stocks ({params.tickers.length} active)</span>
              {openStocks ? <ChevronDown size={15} /> : <ChevronRight size={15} />}
            </button>
            {openStocks && (
              <div className="accordion-body">
                <div className="stock-chip-grid">
                  {allAvailableTickers.map((sym) => {
                    const isSelected = params.tickers.includes(sym);
                    return (
                      <button
                        key={sym}
                        type="button"
                        className={`stock-chip ${isSelected ? "selected" : ""}`}
                        onClick={() => onToggleTicker(sym)}
                      >
                        {sym.replace(".NS", "")}
                      </button>
                    );
                  })}
                </div>
              </div>
            )}
          </div>

          <div className="accordion-card">
            <button
              type="button"
              className="accordion-trigger"
              onClick={() => setOpenSec2((v) => !v)}
            >
              <span>2. Strategy &amp; Portfolio Rules</span>
              {openSec2 ? <ChevronDown size={15} /> : <ChevronRight size={15} />}
            </button>
            {openSec2 && (
              <div className="accordion-body">
                <div>
                  <div className="field-label">
                    <span>Primary Factor Strategy</span>
                  </div>
                  <select
                    className="qp-select"
                    value={params.primary_strategy}
                    onChange={(e) => onParamsChange({ primary_strategy: e.target.value })}
                  >
                    {factorStrategies.map((k) => (
                      <option key={k} value={k}>
                        {strategyLabels[k] || k}
                      </option>
                    ))}
                  </select>
                </div>

                <div>
                  <div className="field-label">
                    <span>Rebalance Cadence</span>
                  </div>
                  <div className="pill-toggle-row">
                    <button
                      type="button"
                      className={`pill-toggle-btn ${params.rebalance_frequency === "Q" ? "active" : ""}`}
                      onClick={() => onParamsChange({ rebalance_frequency: "Q" })}
                    >
                      Quarterly
                    </button>
                    <button
                      type="button"
                      className={`pill-toggle-btn ${params.rebalance_frequency === "M" ? "active" : ""}`}
                      onClick={() => onParamsChange({ rebalance_frequency: "M" })}
                    >
                      Monthly
                    </button>
                  </div>
                </div>

                <div>
                  <div className="field-label">
                    <span>Top-N Holdings</span>
                    <span className="mono">{params.top_n}</span>
                  </div>
                  <input
                    className="qp-range"
                    type="range"
                    min={4}
                    max={Math.max(5, Math.min(20, params.tickers.length))}
                    value={Math.min(params.top_n, params.tickers.length)}
                    onChange={(e) => onParamsChange({ top_n: Number(e.target.value) })}
                  />
                </div>

                <div>
                  <div className="field-label">
                    <span>Max Single-Stock Cap</span>
                    <span className="mono">{Math.round(params.max_weight * 100)}%</span>
                  </div>
                  <input
                    className="qp-range"
                    type="range"
                    min={10}
                    max={40}
                    value={Math.round(params.max_weight * 100)}
                    onChange={(e) => onParamsChange({ max_weight: Number(e.target.value) / 100 })}
                  />
                </div>

                <label className="checkbox-row">
                  <input
                    type="checkbox"
                    checked={params.use_ledoit_wolf}
                    onChange={(e) => onParamsChange({ use_ledoit_wolf: e.target.checked })}
                  />
                  <span>Analytical Ledoit-Wolf Shrinkage</span>
                </label>

                <label className="checkbox-row">
                  <input
                    type="checkbox"
                    checked={params.target_volatility !== null}
                    onChange={(e) =>
                      onParamsChange({ target_volatility: e.target.checked ? 0.12 : null })
                    }
                  />
                  <span>Causal 12% Volatility Targeting</span>
                </label>
              </div>
            )}
          </div>

          <div className="accordion-card">
            <button
              type="button"
              className="accordion-trigger"
              onClick={() => setOpenSec3((v) => !v)}
            >
              <span>3. Indian Taxes &amp; Risk Engine</span>
              {openSec3 ? <ChevronDown size={15} /> : <ChevronRight size={15} />}
            </button>
            {openSec3 && (
              <div className="accordion-body">
                <div>
                  <div className="field-label">
                    <span>Brokerage (bps)</span>
                    <span className="mono">{params.brokerage_bps}</span>
                  </div>
                  <input
                    className="qp-range"
                    type="range"
                    min={0}
                    max={25}
                    step={0.5}
                    value={params.brokerage_bps}
                    onChange={(e) => onParamsChange({ brokerage_bps: Number(e.target.value) })}
                  />
                </div>
                <div>
                  <div className="field-label">
                    <span>STT Delivery (bps)</span>
                    <span className="mono">{params.stt_bps}</span>
                  </div>
                  <input
                    className="qp-range"
                    type="range"
                    min={0}
                    max={25}
                    step={1}
                    value={params.stt_bps}
                    onChange={(e) => onParamsChange({ stt_bps: Number(e.target.value) })}
                  />
                </div>
                <div>
                  <div className="field-label">
                    <span>Student-t Degrees of Freedom</span>
                    <span className="mono">df={params.student_t_df}</span>
                  </div>
                  <input
                    className="qp-range"
                    type="range"
                    min={3}
                    max={15}
                    value={params.student_t_df}
                    onChange={(e) => onParamsChange({ student_t_df: Number(e.target.value) })}
                  />
                </div>
              </div>
            )}
          </div>
        </>
      )}
    </aside>
  );
}
