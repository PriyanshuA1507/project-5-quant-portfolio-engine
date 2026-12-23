import React, { useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis
} from "recharts";

const fmtPct = (v, signed = false) => {
  if (v == null) return "N/A";
  const s = (v * 100).toFixed(2);
  return signed && v >= 0 ? `+${s}%` : `${s}%`;
};
const fmtNum = (v, d = 2) => (v == null ? "N/A" : Number(v).toFixed(d));

export default function PortfolioLabView({ data, loading, labParams, onLabParamsChange, tickers }) {
  const [subTab, setSubTab] = useState("markowitz");
  const [inspectKey, setInspectKey] = useState("max_sharpe");

  if (loading || !data) {
    return (
      <div className="glass-card loading-banner">
        Computing Ledoit-Wolf Markowitz Frontier, Black-Litterman Posterior, RMT-HRP &amp; Walk-Forward Backtests...
      </div>
    );
  }

  const chosen = data.portfolios[inspectKey] || data.portfolios.max_sharpe;
  const specialPts = [
    { name: "Max Sharpe", volatility: +(data.portfolios.max_sharpe.volatility * 100).toFixed(2), expected_return: +(data.portfolios.max_sharpe.expected_return * 100).toFixed(2) },
    { name: "Min Variance", volatility: +(data.portfolios.min_variance.volatility * 100).toFixed(2), expected_return: +(data.portfolios.min_variance.expected_return * 100).toFixed(2) },
    { name: "Risk Parity", volatility: +(data.portfolios.risk_parity.volatility * 100).toFixed(2), expected_return: +(data.portfolios.risk_parity.expected_return * 100).toFixed(2) },
    { name: "HRP (RMT)", volatility: +(data.portfolios.hrp.volatility * 100).toFixed(2), expected_return: +(data.portfolios.hrp.expected_return * 100).toFixed(2) }
  ];

  return (
    <>
      <div className="subtab-strip">
        <button type="button" className={`subtab-btn ${subTab === "markowitz" ? "active" : ""}`} onClick={() => setSubTab("markowitz")}>
          Markowitz &amp; Walk-Forward
        </button>
        <button type="button" className={`subtab-btn ${subTab === "bl" ? "active" : ""}`} onClick={() => setSubTab("bl")}>
          Black-Litterman Bayesian Views
        </button>
        <button type="button" className={`subtab-btn ${subTab === "hrp" ? "active" : ""}`} onClick={() => setSubTab("hrp")}>
          HRP &amp; Marchenko-Pastur RMT
        </button>
      </div>

      {subTab === "markowitz" && (
        <>
          <div className="charts-two-col">
            <div className="glass-card">
              <div className="card-header-row">
                <div>
                  <h3 className="card-title">Markowitz Efficient Frontier (Ledoit-Wolf Shrinkage = {fmtNum(data.shrinkage_intensity, 3)})</h3>
                  <p className="card-subtitle">Optimal return-risk curve under long-only &amp; single-stock weight caps.</p>
                </div>
              </div>
              <ResponsiveContainer width="100%" height={290}>
                <ScatterChart margin={{ top: 10, right: 16, left: -10, bottom: 12 }}>
                  <CartesianGrid stroke="rgba(130, 145, 255, 0.14)" />
                  <XAxis type="number" dataKey="volatility" unit="%" stroke="#8b95c9" tick={{ fontSize: 11 }} name="Volatility" />
                  <YAxis type="number" dataKey="expected_return" unit="%" stroke="#8b95c9" tick={{ fontSize: 11 }} name="Expected Return" />
                  <Tooltip contentStyle={{ background: "#121738", border: "1px solid rgba(147,160,255,0.4)", borderRadius: 10, fontSize: 12 }} />
                  <Scatter name="Individual NSE Stocks" data={data.assets} fill="#64748b" fillOpacity={0.65} />
                  <Scatter name="Efficient Frontier" data={data.frontier} fill="#4db7ff" line={{ stroke: "#4db7ff", strokeWidth: 2.5 }} />
                  <Scatter name="Key Portfolios" data={specialPts} fill="#22d3a8" stroke="#ffffff" strokeWidth={2} />
                </ScatterChart>
              </ResponsiveContainer>
            </div>

            <div className="glass-card">
              <div className="card-header-row">
                <h3 className="card-title">Inspect Portfolio Weights vs. Risk Share</h3>
                <select className="qp-select" style={{ width: 175 }} value={inspectKey} onChange={(e) => setInspectKey(e.target.value)}>
                  <option value="max_sharpe">Maximum Sharpe</option>
                  <option value="min_variance">Minimum Variance</option>
                  <option value="risk_parity">Risk Parity</option>
                  <option value="hrp">HRP (RMT)</option>
                  <option value="black_litterman">Black-Litterman</option>
                  <option value="equal_weight">Equal Weight</option>
                </select>
              </div>
              <div className="legend-inline" style={{ marginBottom: 10 }}>
                <span>Return: <strong className="mono val-pos">{fmtPct(chosen.expected_return)}</strong></span>
                <span>Vol: <strong className="mono">{fmtPct(chosen.volatility)}</strong></span>
                <span>Sharpe: <strong className="mono">{fmtNum(chosen.sharpe_ratio)}</strong></span>
                <span>Div Ratio: <strong className="mono">{fmtNum(chosen.diversification_ratio)}x</strong></span>
              </div>
              <ResponsiveContainer width="100%" height={250}>
                <BarChart data={chosen.weights.slice(0, 10)} margin={{ top: 6, right: 10, left: -14, bottom: 4 }}>
                  <CartesianGrid stroke="rgba(130, 145, 255, 0.14)" vertical={false} />
                  <XAxis dataKey="symbol" stroke="#8b95c9" tick={{ fontSize: 10 }} />
                  <YAxis tickFormatter={(v) => `${(v * 100).toFixed(0)}%`} stroke="#8b95c9" tick={{ fontSize: 11 }} />
                  <Tooltip formatter={(v) => `${(v * 100).toFixed(2)}%`} contentStyle={{ background: "#121738", border: "1px solid rgba(147,160,255,0.4)", borderRadius: 10 }} />
                  <Legend wrapperStyle={{ fontSize: 11 }} />
                  <Bar dataKey="weight" name="Capital Weight" fill="#8b6cff" radius={[4, 4, 0, 0]} />
                  <Bar dataKey="risk_contribution" name="Risk Share" fill="#22d3a8" radius={[4, 4, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>

          <div className="glass-card">
            <div className="card-header-row">
              <div>
                <h3 className="card-title">Out-of-Sample Walk-Forward Optimizer Backtest</h3>
                <p className="card-subtitle">Re-estimates covariance &amp; weights strictly on trailing 252-day returns at each rebalance.</p>
              </div>
            </div>
            <ResponsiveContainer width="100%" height={280}>
              <LineChart data={data.walk_forward.curves} margin={{ top: 8, right: 14, left: -10, bottom: 4 }}>
                <CartesianGrid stroke="rgba(130, 145, 255, 0.14)" vertical={false} />
                <XAxis dataKey="date" tickFormatter={(d) => String(d).slice(0, 4)} stroke="#8b95c9" tick={{ fontSize: 11 }} minTickGap={34} />
                <YAxis tickFormatter={(v) => `${Number(v).toFixed(1)}x`} stroke="#8b95c9" tick={{ fontSize: 11 }} />
                <Tooltip contentStyle={{ background: "#121738", border: "1px solid rgba(147,160,255,0.4)", borderRadius: 10, fontSize: 12 }} />
                <Legend wrapperStyle={{ fontSize: 11 }} />
                <Line type="monotone" dataKey="walk_forward_hrp" name="WF HRP (RMT)" stroke="#22d3a8" strokeWidth={2.4} dot={false} />
                <Line type="monotone" dataKey="walk_forward_risk_parity" name="WF Risk Parity" stroke="#c084fc" strokeWidth={2.0} dot={false} />
                <Line type="monotone" dataKey="walk_forward_min_variance" name="WF Min Variance" stroke="#4db7ff" strokeWidth={2.0} dot={false} />
                <Line type="monotone" dataKey="walk_forward_max_sharpe" name="WF Max Sharpe" stroke="#f6b74c" strokeWidth={1.8} dot={false} />
                <Line type="monotone" dataKey="nifty_50" name="Nifty 50" stroke="#94a3b8" strokeDasharray="5 4" strokeWidth={2.0} dot={false} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </>
      )}

      {subTab === "bl" && (
        <>
          <div className="glass-card">
            <div className="card-header-row">
              <h3 className="card-title">Black-Litterman Bayesian Parameters &amp; Active Views</h3>
            </div>
            <div className="control-inline-row">
              <div className="control-inline-item">
                <div className="field-label"><span>Risk Aversion (δ)</span><span className="mono">{labParams.risk_aversion}</span></div>
                <input className="qp-range" type="range" min={1} max={6} step={0.1} value={labParams.risk_aversion} onChange={(e) => onLabParamsChange({ risk_aversion: Number(e.target.value) })} />
              </div>
              <div className="control-inline-item">
                <div className="field-label"><span>Prior Scalar (τ)</span><span className="mono">{labParams.tau}</span></div>
                <input className="qp-range" type="range" min={0.01} max={0.2} step={0.01} value={labParams.tau} onChange={(e) => onLabParamsChange({ tau: Number(e.target.value) })} />
              </div>
              <div className="control-inline-item">
                <div className="field-label"><span>Absolute View Stock</span></div>
                <select className="qp-select" value={labParams.abs_ticker || tickers[0] || ""} onChange={(e) => onLabParamsChange({ abs_ticker: e.target.value })}>
                  {tickers.map((t) => <option key={t} value={t}>{t.replace(".NS", "")}</option>)}
                </select>
              </div>
              <div className="control-inline-item">
                <div className="field-label"><span>Expected Return</span><span className="mono">{Math.round(labParams.abs_return * 100)}%</span></div>
                <input className="qp-range" type="range" min={5} max={35} value={Math.round(labParams.abs_return * 100)} onChange={(e) => onLabParamsChange({ abs_return: Number(e.target.value) / 100 })} />
              </div>
            </div>

            <div className="charts-equal-col">
              <div>
                <h4 className="card-title" style={{ marginBottom: 10 }}>Prior vs. Posterior Returns (%)</h4>
                <ResponsiveContainer width="100%" height={260}>
                  <BarChart data={data.black_litterman.comparison.slice(0, 10)} margin={{ top: 6, right: 10, left: -14, bottom: 4 }}>
                    <CartesianGrid stroke="rgba(130, 145, 255, 0.14)" vertical={false} />
                    <XAxis dataKey="symbol" stroke="#8b95c9" tick={{ fontSize: 10 }} />
                    <YAxis tickFormatter={(v) => `${(v * 100).toFixed(0)}%`} stroke="#8b95c9" tick={{ fontSize: 11 }} />
                    <Tooltip formatter={(v) => `${(v * 100).toFixed(2)}%`} contentStyle={{ background: "#121738", border: "1px solid rgba(147,160,255,0.4)", borderRadius: 10 }} />
                    <Legend wrapperStyle={{ fontSize: 11 }} />
                    <Bar dataKey="prior_return" name="Equilibrium Prior" fill="#4db7ff" radius={[4, 4, 0, 0]} />
                    <Bar dataKey="posterior_return" name="BL Posterior" fill="#c084fc" radius={[4, 4, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
              <div>
                <h4 className="card-title" style={{ marginBottom: 10 }}>Active Portfolio Tilts vs. Prior</h4>
                <ResponsiveContainer width="100%" height={260}>
                  <BarChart data={data.black_litterman.comparison.slice(0, 10)} layout="vertical" margin={{ top: 4, right: 16, left: 20, bottom: 4 }}>
                    <CartesianGrid stroke="rgba(130, 145, 255, 0.14)" horizontal={false} />
                    <XAxis type="number" tickFormatter={(v) => `${(v * 100).toFixed(1)}%`} stroke="#8b95c9" tick={{ fontSize: 11 }} />
                    <YAxis type="category" dataKey="symbol" stroke="#c4cbf0" tick={{ fontSize: 10 }} width={76} />
                    <ReferenceLine x={0} stroke="#8b95c9" />
                    <Tooltip formatter={(v) => `${(v * 100).toFixed(2)}%`} contentStyle={{ background: "#121738", border: "1px solid rgba(147,160,255,0.4)", borderRadius: 10 }} />
                    <Bar dataKey="active_tilt" name="Active Tilt" radius={[4, 4, 4, 4]}>
                      {data.black_litterman.comparison.slice(0, 10).map((entry, idx) => (
                        <Cell key={idx} fill={(entry.active_tilt ?? 0) >= 0 ? "#22d3a8" : "#f47280"} />
                      ))}
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>
          </div>
        </>
      )}

      {subTab === "hrp" && data.rmt && (
        <div className="charts-equal-col">
          <div className="glass-card">
            <div className="card-header-row">
              <div>
                <h3 className="card-title">Marchenko-Pastur Eigenvalue Spectrum</h3>
                <p className="card-subtitle">
                  {data.rmt.n_signal_factors} true market/sector factors exceed λ+ = {fmtNum(data.rmt.lambda_plus)} ({fmtPct(data.rmt.variance_explained)} of variance).
                </p>
              </div>
            </div>
            <ResponsiveContainer width="100%" height={280}>
              <BarChart data={data.rmt.eigenvalues} margin={{ top: 8, right: 12, left: -12, bottom: 4 }}>
                <CartesianGrid stroke="rgba(130, 145, 255, 0.14)" vertical={false} />
                <XAxis dataKey="rank" stroke="#8b95c9" tick={{ fontSize: 11 }} />
                <YAxis stroke="#8b95c9" tick={{ fontSize: 11 }} />
                <Tooltip contentStyle={{ background: "#121738", border: "1px solid rgba(147,160,255,0.4)", borderRadius: 10, fontSize: 12 }} />
                <ReferenceLine y={data.rmt.lambda_plus} stroke="#f47280" strokeDasharray="4 4" label={{ value: "λ+", fill: "#f47280", fontSize: 11 }} />
                <Bar dataKey="raw" name="Empirical λ" fill="#6366f1" radius={[4, 4, 0, 0]} />
                <Bar dataKey="denoised" name="MP Denoised λ" fill="#22d3a8" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>

          <div className="glass-card">
            <div className="card-header-row">
              <div>
                <h3 className="card-title">Hierarchical Risk Parity (HRP) Weights</h3>
                <p className="card-subtitle">
                  Return {fmtPct(data.portfolios.hrp.expected_return)} · Vol {fmtPct(data.portfolios.hrp.volatility)} · Sharpe {fmtNum(data.portfolios.hrp.sharpe_ratio)}
                </p>
              </div>
            </div>
            <ResponsiveContainer width="100%" height={280}>
              <BarChart data={data.portfolios.hrp.weights.slice(0, 12)} layout="vertical" margin={{ top: 4, right: 16, left: 20, bottom: 4 }}>
                <CartesianGrid stroke="rgba(130, 145, 255, 0.14)" horizontal={false} />
                <XAxis type="number" tickFormatter={(v) => `${(v * 100).toFixed(0)}%`} stroke="#8b95c9" tick={{ fontSize: 11 }} />
                <YAxis type="category" dataKey="symbol" stroke="#c4cbf0" tick={{ fontSize: 10 }} width={76} />
                <Tooltip formatter={(v) => `${(v * 100).toFixed(2)}%`} contentStyle={{ background: "#121738", border: "1px solid rgba(147,160,255,0.4)", borderRadius: 10 }} />
                <Bar dataKey="weight" name="HRP Weight" fill="#22d3a8" radius={[0, 6, 6, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      )}
    </>
  );
}
