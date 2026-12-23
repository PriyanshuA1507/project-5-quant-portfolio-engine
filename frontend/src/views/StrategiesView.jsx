import React, { useState } from "react";
import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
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

export default function StrategiesView({ overview, factorsData, loading }) {
  const [subTab, setSubTab] = useState("backtest");
  const [icHorizon, setIcHorizon] = useState("63");

  if (!overview) {
    return <div className="glass-card loading-banner">Loading strategy analytics...</div>;
  }

  const icBlock = factorsData?.rank_ic?.[icHorizon];

  return (
    <>
      <div className="subtab-strip">
        <button
          type="button"
          className={`subtab-btn ${subTab === "backtest" ? "active" : ""}`}
          onClick={() => setSubTab("backtest")}
        >
          Factor Backtest &amp; Scorecard
        </button>
        <button
          type="button"
          className={`subtab-btn ${subTab === "style" ? "active" : ""}`}
          onClick={() => setSubTab("style")}
        >
          Multi-Factor OLS &amp; Kelly Sizing
        </button>
        <button
          type="button"
          className={`subtab-btn ${subTab === "ic" ? "active" : ""}`}
          onClick={() => setSubTab("ic")}
        >
          Factor Efficacy (Rank IC / ICIR)
        </button>
      </div>

      {subTab === "backtest" && (
        <>
          <div className="glass-card">
            <div className="card-header-row">
              <div>
                <h3 className="card-title">All Factor Strategies vs. Nifty 50 (Net of Indian Costs)</h3>
                <p className="card-subtitle">
                  Strictly causal rebalancing using lagged prices and 90-day lagged financial statements.
                </p>
              </div>
            </div>
            <ResponsiveContainer width="100%" height={310}>
              <LineChart data={overview.cumulative_series} margin={{ top: 8, right: 14, left: -10, bottom: 4 }}>
                <CartesianGrid stroke="rgba(130, 145, 255, 0.14)" vertical={false} />
                <XAxis dataKey="date" tickFormatter={(d) => String(d).slice(0, 4)} stroke="#8b95c9" tick={{ fontSize: 11 }} minTickGap={34} />
                <YAxis tickFormatter={(v) => `${Number(v).toFixed(1)}x`} stroke="#8b95c9" tick={{ fontSize: 11 }} />
                <Tooltip contentStyle={{ background: "#121738", border: "1px solid rgba(147,160,255,0.4)", borderRadius: 10, fontSize: 12 }} />
                <Legend wrapperStyle={{ fontSize: 11 }} />
                <Line type="monotone" dataKey="multi_factor" name="Multi-Factor" stroke="#c084fc" strokeWidth={2.6} dot={false} />
                <Line type="monotone" dataKey="momentum" name="12-1M Momentum" stroke="#22d3a8" strokeWidth={1.9} dot={false} />
                <Line type="monotone" dataKey="value" name="Value (EY)" stroke="#60a5fa" strokeWidth={1.9} dot={false} />
                <Line type="monotone" dataKey="low_volatility" name="Low Volatility" stroke="#f6b74c" strokeWidth={1.8} dot={false} />
                <Line type="monotone" dataKey="quality" name="Quality (ROE)" stroke="#f47280" strokeWidth={1.6} dot={false} />
                <Line type="monotone" dataKey="benchmark" name="Nifty 50" stroke="#94a3b8" strokeDasharray="5 4" strokeWidth={2.2} dot={false} />
              </LineChart>
            </ResponsiveContainer>
          </div>

          <div className="charts-equal-col">
            <div className="glass-card">
              <div className="card-header-row">
                <h3 className="card-title">Underwater Drawdown Profile (%)</h3>
              </div>
              <ResponsiveContainer width="100%" height={250}>
                <AreaChart data={overview.drawdown_series} margin={{ top: 8, right: 12, left: -12, bottom: 4 }}>
                  <CartesianGrid stroke="rgba(130, 145, 255, 0.14)" vertical={false} />
                  <XAxis dataKey="date" tickFormatter={(d) => String(d).slice(0, 4)} stroke="#8b95c9" tick={{ fontSize: 11 }} minTickGap={34} />
                  <YAxis tickFormatter={(v) => `${Number(v).toFixed(0)}%`} stroke="#8b95c9" tick={{ fontSize: 11 }} />
                  <Tooltip contentStyle={{ background: "#121738", border: "1px solid rgba(147,160,255,0.4)", borderRadius: 10, fontSize: 12 }} />
                  <Area type="monotone" dataKey="strategy" name="Primary Strategy" stroke="#f47280" fill="rgba(244,114,128,0.22)" strokeWidth={2} />
                  <Area type="monotone" dataKey="benchmark" name="Nifty 50" stroke="#f6b74c" fill="transparent" strokeDasharray="4 4" strokeWidth={1.7} />
                </AreaChart>
              </ResponsiveContainer>
            </div>

            <div className="glass-card">
              <div className="card-header-row">
                <h3 className="card-title">Calendar-Year Returns (%)</h3>
              </div>
              <ResponsiveContainer width="100%" height={250}>
                <BarChart data={overview.calendar_returns} margin={{ top: 8, right: 12, left: -12, bottom: 4 }}>
                  <CartesianGrid stroke="rgba(130, 145, 255, 0.14)" vertical={false} />
                  <XAxis dataKey="year" stroke="#8b95c9" tick={{ fontSize: 11 }} />
                  <YAxis tickFormatter={(v) => `${v}%`} stroke="#8b95c9" tick={{ fontSize: 11 }} />
                  <Tooltip contentStyle={{ background: "#121738", border: "1px solid rgba(147,160,255,0.4)", borderRadius: 10, fontSize: 12 }} />
                  <Legend wrapperStyle={{ fontSize: 11 }} />
                  <Bar dataKey="strategy" name={overview.meta.primary_strategy_name} fill="#a855f7" radius={[6, 6, 0, 0]} />
                  <Bar dataKey="benchmark" name="Nifty 50" fill="#38bdf8" radius={[6, 6, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>

          <div className="glass-card">
            <div className="card-header-row">
              <h3 className="card-title">Strategy Performance &amp; Risk Scorecard</h3>
            </div>
            <div className="data-table-wrap">
              <table className="qp-table">
                <thead>
                  <tr>
                    <th>Strategy</th>
                    <th>Net CAGR</th>
                    <th>Gross CAGR</th>
                    <th>Cost Drag</th>
                    <th>Volatility</th>
                    <th>Sharpe</th>
                    <th>Sortino</th>
                    <th>Max DD</th>
                    <th>Beta</th>
                    <th>Turnover</th>
                  </tr>
                </thead>
                <tbody>
                  {overview.scorecard.map((row) => (
                    <tr key={row.strategy}>
                      <td style={{ fontWeight: 700 }}>{row.strategy}</td>
                      <td className={`mono ${(row.net_cagr ?? 0) >= 0 ? "val-pos" : "val-neg"}`}>{fmtPct(row.net_cagr)}</td>
                      <td className="mono">{fmtPct(row.gross_cagr)}</td>
                      <td className="mono">{fmtPct(row.cost_drag)}</td>
                      <td className="mono">{fmtPct(row.volatility)}</td>
                      <td className="mono">{fmtNum(row.sharpe)}</td>
                      <td className="mono">{fmtNum(row.sortino)}</td>
                      <td className="mono val-neg">{fmtPct(row.max_drawdown)}</td>
                      <td className="mono">{fmtNum(row.beta)}</td>
                      <td className="mono">{fmtPct(row.turnover)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </>
      )}

      {subTab === "style" && (
        <>
          {loading || !factorsData ? (
            <div className="glass-card loading-banner">Running multi-factor OLS regression &amp; Fractional Kelly sizing...</div>
          ) : (
            <>
              {factorsData.style_regression && (
                <div className="glass-card">
                  <div className="card-header-row">
                    <div>
                      <h3 className="card-title">Multi-Factor Style Regression (Newey-West HAC)</h3>
                      <p className="card-subtitle">
                        Annualized Alpha: {fmtPct(factorsData.style_regression.annualized_alpha, true)} (t = {fmtNum(factorsData.style_regression.alpha_hac_t_stat)}) · R² = {fmtPct(factorsData.style_regression.r_squared)}
                      </p>
                    </div>
                  </div>
                  <div className="data-table-wrap">
                    <table className="qp-table">
                      <thead>
                        <tr>
                          <th>Factor</th>
                          <th>Beta Exposure</th>
                          <th>HAC t-Stat</th>
                          <th>p-Value</th>
                          <th>VIF</th>
                          <th>95% Significant</th>
                        </tr>
                      </thead>
                      <tbody>
                        {factorsData.style_regression.loadings.map((r) => (
                          <tr key={r.Factor}>
                            <td style={{ fontWeight: 700 }}>{r.Factor}</td>
                            <td className={`mono ${r["Beta Exposure"] >= 0 ? "val-pos" : "val-neg"}`}>{fmtNum(r["Beta Exposure"], 3)}</td>
                            <td className="mono">{fmtNum(r["HAC t-Stat"])}</td>
                            <td className="mono">{fmtNum(r["p-Value"], 4)}</td>
                            <td className="mono">{fmtNum(r.VIF)}</td>
                            <td>
                              <span className={`badge-pill ${r["Significant (95%)"] ? "pos" : "neutral"}`}>
                                {r["Significant (95%)"] ? "Yes" : "No"}
                              </span>
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}

              <div className="charts-equal-col">
                <div className="glass-card">
                  <div className="card-header-row">
                    <h3 className="card-title">Fractional Kelly Criterion Sizing</h3>
                  </div>
                  <div className="data-table-wrap">
                    <table className="qp-table">
                      <thead>
                        <tr>
                          <th>Kelly Profile</th>
                          <th>Exposure</th>
                          <th>Exp. Return</th>
                          <th>Volatility</th>
                          <th>Sharpe</th>
                          <th>Geom. Growth</th>
                        </tr>
                      </thead>
                      <tbody>
                        {factorsData.kelly.comparison.map((row) => (
                          <tr key={row["Kelly Profile"]}>
                            <td style={{ fontWeight: 600 }}>{row["Kelly Profile"]}</td>
                            <td className="mono">{fmtPct(row["Equity Exposure"])}</td>
                            <td className="mono val-pos">{fmtPct(row["Expected Return"])}</td>
                            <td className="mono">{fmtPct(row["Annual Volatility"])}</td>
                            <td className="mono">{fmtNum(row["Sharpe Ratio"])}</td>
                            <td className="mono val-pos">{fmtPct(row["Geometric Growth Rate"])}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>

                <div className="glass-card">
                  <div className="card-header-row">
                    <h3 className="card-title">Half-Kelly Optimal Weights (%)</h3>
                  </div>
                  <ResponsiveContainer width="100%" height={250}>
                    <BarChart data={factorsData.kelly.weights.slice(0, 10)} layout="vertical" margin={{ top: 4, right: 16, left: 20, bottom: 4 }}>
                      <CartesianGrid stroke="rgba(130, 145, 255, 0.14)" horizontal={false} />
                      <XAxis type="number" tickFormatter={(v) => `${(v * 100).toFixed(0)}%`} stroke="#8b95c9" tick={{ fontSize: 11 }} />
                      <YAxis type="category" dataKey="symbol" stroke="#c4cbf0" tick={{ fontSize: 11 }} width={76} />
                      <Tooltip formatter={(v) => [`${(v * 100).toFixed(2)}%`, "Weight"]} contentStyle={{ background: "#121738", border: "1px solid rgba(147,160,255,0.4)", borderRadius: 10 }} />
                      <Bar dataKey="weight" fill="#22d3a8" radius={[0, 6, 6, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </div>
            </>
          )}
        </>
      )}

      {subTab === "ic" && (
        <>
          {loading || !factorsData ? (
            <div className="glass-card loading-banner">Computing cross-sectional Spearman Rank IC &amp; ICIR...</div>
          ) : (
            <>
              <div className="subtab-strip">
                <button type="button" className={`subtab-btn ${icHorizon === "21" ? "active" : ""}`} onClick={() => setIcHorizon("21")}>
                  1-Month Horizon (21D)
                </button>
                <button type="button" className={`subtab-btn ${icHorizon === "63" ? "active" : ""}`} onClick={() => setIcHorizon("63")}>
                  1-Quarter Horizon (63D)
                </button>
              </div>
              {icBlock && (
                <div className="charts-equal-col">
                  <div className="glass-card">
                    <div className="card-header-row">
                      <h3 className="card-title">Factor Rank IC &amp; ICIR Summary ({icHorizon}D)</h3>
                    </div>
                    <div className="data-table-wrap">
                      <table className="qp-table">
                        <thead>
                          <tr>
                            <th>Factor</th>
                            <th>Mean IC</th>
                            <th>IC Std</th>
                            <th>ICIR</th>
                            <th>Positive %</th>
                          </tr>
                        </thead>
                        <tbody>
                          {icBlock.summary.map((row) => (
                            <tr key={row.factor}>
                              <td style={{ fontWeight: 700, textTransform: "capitalize" }}>{row.factor.replace("_", " ")}</td>
                              <td className={`mono ${(row.mean_ic ?? 0) >= 0 ? "val-pos" : "val-neg"}`}>{fmtNum(row.mean_ic, 3)}</td>
                              <td className="mono">{fmtNum(row.ic_std, 3)}</td>
                              <td className={`mono ${(row.icir ?? 0) >= 0 ? "val-pos" : "val-neg"}`}>{fmtNum(row.icir)}</td>
                              <td className="mono">{fmtPct(row.positive_pct)}</td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  </div>

                  <div className="glass-card">
                    <div className="card-header-row">
                      <h3 className="card-title">Cumulative Spearman Rank IC Trajectory</h3>
                    </div>
                    <ResponsiveContainer width="100%" height={260}>
                      <LineChart data={icBlock.cumulative} margin={{ top: 8, right: 12, left: -12, bottom: 4 }}>
                        <CartesianGrid stroke="rgba(130, 145, 255, 0.14)" vertical={false} />
                        <XAxis dataKey="date" tickFormatter={(d) => String(d).slice(0, 4)} stroke="#8b95c9" tick={{ fontSize: 11 }} minTickGap={34} />
                        <YAxis stroke="#8b95c9" tick={{ fontSize: 11 }} />
                        <Tooltip contentStyle={{ background: "#121738", border: "1px solid rgba(147,160,255,0.4)", borderRadius: 10, fontSize: 12 }} />
                        <Legend wrapperStyle={{ fontSize: 11 }} />
                        <Line type="monotone" dataKey="composite" name="Composite" stroke="#22d3a8" strokeWidth={2.6} dot={false} />
                        <Line type="monotone" dataKey="momentum" name="Momentum" stroke="#c084fc" strokeWidth={1.8} dot={false} />
                        <Line type="monotone" dataKey="value" name="Value" stroke="#4db7ff" strokeWidth={1.8} dot={false} />
                        <Line type="monotone" dataKey="low_volatility" name="Low Vol" stroke="#f6b74c" strokeWidth={1.6} dot={false} />
                      </LineChart>
                    </ResponsiveContainer>
                  </div>
                </div>
              )}
            </>
          )}
        </>
      )}
    </>
  );
}
