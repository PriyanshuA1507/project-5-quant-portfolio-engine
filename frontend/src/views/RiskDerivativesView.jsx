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
  ReferenceLine,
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

export default function RiskDerivativesView({ data, loading, riskParams, onRiskParamsChange }) {
  const [subTab, setSubTab] = useState("var");

  if (loading || !data) {
    return (
      <div className="glass-card loading-banner">
        Simulating Gaussian &amp; Fat-Tail Student-t Cholesky Monte Carlo VaR, Crisis Replay, Kalman Pairs &amp; Options Hedges...
      </div>
    );
  }

  return (
    <>
      <div className="subtab-strip">
        <button type="button" className={`subtab-btn ${subTab === "var" ? "active" : ""}`} onClick={() => setSubTab("var")}>
          Tail Risk, Student-t VaR &amp; Stress Replay
        </button>
        <button type="button" className={`subtab-btn ${subTab === "pairs" ? "active" : ""}`} onClick={() => setSubTab("pairs")}>
          Cointegration &amp; Kalman Pairs Trading
        </button>
        <button type="button" className={`subtab-btn ${subTab === "options" ? "active" : ""}`} onClick={() => setSubTab("options")}>
          Black-Scholes Greeks &amp; Tail-Hedge
        </button>
      </div>

      {subTab === "var" && (
        <>
          <div className="glass-card">
            <div className="card-header-row">
              <h3 className="card-title">Value-at-Risk &amp; Expected Shortfall Matrix</h3>
              <select
                className="qp-select"
                style={{ width: 220 }}
                value={riskParams.portfolio_choice}
                onChange={(e) => onRiskParamsChange({ portfolio_choice: e.target.value })}
              >
                <option value="Latest Factor Strategy">Latest Factor Strategy</option>
                <option value="Maximum Sharpe">Maximum Sharpe</option>
                <option value="Minimum Variance">Minimum Variance</option>
                <option value="Risk Parity">Risk Parity</option>
                <option value="Hierarchical Risk Parity">Hierarchical Risk Parity</option>
              </select>
            </div>
            <div className="data-table-wrap">
              <table className="qp-table">
                <thead>
                  <tr>
                    <th>Methodology</th>
                    <th>95% VaR</th>
                    <th>95% CVaR (ES)</th>
                    <th>99% VaR</th>
                    <th>99% CVaR (ES)</th>
                  </tr>
                </thead>
                <tbody>
                  {data.var_table.map((row) => (
                    <tr key={row.method}>
                      <td style={{ fontWeight: 700 }}>{row.method}</td>
                      <td className="mono">{fmtPct(row.var_95)}</td>
                      <td className="mono">{fmtPct(row.cvar_95)}</td>
                      <td className="mono val-neg">{fmtPct(row.var_99)}</td>
                      <td className="mono val-neg">{fmtPct(row.cvar_99)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          <div className="charts-equal-col">
            <div className="glass-card">
              <div className="card-header-row">
                <h3 className="card-title">Gaussian vs. Fat-Tail Student-t Simulated Return Distribution</h3>
              </div>
              <ResponsiveContainer width="100%" height={265}>
                <BarChart data={data.histogram} margin={{ top: 8, right: 12, left: -12, bottom: 4 }}>
                  <CartesianGrid stroke="rgba(130, 145, 255, 0.14)" vertical={false} />
                  <XAxis dataKey="bin" tickFormatter={(v) => `${v}%`} stroke="#8b95c9" tick={{ fontSize: 10 }} minTickGap={22} />
                  <YAxis stroke="#8b95c9" tick={{ fontSize: 11 }} />
                  <Tooltip contentStyle={{ background: "#121738", border: "1px solid rgba(147,160,255,0.4)", borderRadius: 10, fontSize: 12 }} />
                  <Legend wrapperStyle={{ fontSize: 11 }} />
                  <Bar dataKey="gaussian" name="Gaussian Cholesky" fill="#4db7ff" fillOpacity={0.6} />
                  <Bar dataKey="student_t" name="Fat-Tail Student-t" fill="#f47280" fillOpacity={0.55} />
                </BarChart>
              </ResponsiveContainer>
            </div>

            <div className="glass-card">
              <div className="card-header-row">
                <h3 className="card-title">126-Day Rolling Market Beta vs. Nifty 50</h3>
              </div>
              <ResponsiveContainer width="100%" height={265}>
                <LineChart data={data.rolling_beta} margin={{ top: 8, right: 12, left: -12, bottom: 4 }}>
                  <CartesianGrid stroke="rgba(130, 145, 255, 0.14)" vertical={false} />
                  <XAxis dataKey="date" tickFormatter={(d) => String(d).slice(0, 4)} stroke="#8b95c9" tick={{ fontSize: 11 }} minTickGap={34} />
                  <YAxis stroke="#8b95c9" tick={{ fontSize: 11 }} domain={["auto", "auto"]} />
                  <ReferenceLine y={1.0} stroke="#8b95c9" strokeDasharray="4 4" />
                  <Tooltip contentStyle={{ background: "#121738", border: "1px solid rgba(147,160,255,0.4)", borderRadius: 10, fontSize: 12 }} />
                  <Line type="monotone" dataKey="value" name="Rolling Beta" stroke="#c084fc" strokeWidth={2.2} dot={false} />
                </LineChart>
              </ResponsiveContainer>
            </div>
          </div>

          {data.stress_tests.length > 0 && (
            <div className="glass-card">
              <div className="card-header-row">
                <h3 className="card-title">Indian Market Historical Crisis Stress-Test Replay</h3>
              </div>
              <div className="data-table-wrap">
                <table className="qp-table">
                  <thead>
                    <tr>
                      <th>Crisis Regime</th>
                      <th>Date Window</th>
                      <th>Days</th>
                      <th>Portfolio Return</th>
                      <th>Nifty 50 Return</th>
                      <th>Relative Edge</th>
                      <th>Intra-Crisis Max DD</th>
                    </tr>
                  </thead>
                  <tbody>
                    {data.stress_tests.map((s) => (
                      <tr key={s.regime}>
                        <td style={{ fontWeight: 700 }}>{s.regime}</td>
                        <td className="mono">{s.window}</td>
                        <td className="mono">{s.days}</td>
                        <td className={`mono ${(s.portfolio_return ?? 0) >= 0 ? "val-pos" : "val-neg"}`}>{fmtPct(s.portfolio_return, true)}</td>
                        <td className={`mono ${(s.benchmark_return ?? 0) >= 0 ? "val-pos" : "val-neg"}`}>{fmtPct(s.benchmark_return, true)}</td>
                        <td className={`mono ${(s.relative_edge ?? 0) >= 0 ? "val-pos" : "val-neg"}`}>{fmtPct(s.relative_edge, true)}</td>
                        <td className="mono val-neg">{fmtPct(s.max_drawdown)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </>
      )}

      {subTab === "pairs" && (
        <>
          <div className="glass-card">
            <div className="card-header-row">
              <div>
                <h3 className="card-title">Intra-Sector NSE Engle-Granger Cointegration Scanner</h3>
                <p className="card-subtitle">Click any pair to run the causal Kalman-Filter dynamic hedge ratio backtest.</p>
              </div>
            </div>
            <div className="data-table-wrap">
              <table className="qp-table">
                <thead>
                  <tr>
                    <th>Pair</th>
                    <th>Sector</th>
                    <th>Corr</th>
                    <th>OLS β</th>
                    <th>ADF t-Stat</th>
                    <th>p-Val</th>
                    <th>Cointegrated</th>
                    <th>Half-Life</th>
                    <th>Current Z</th>
                  </tr>
                </thead>
                <tbody>
                  {data.pairs.candidates.map((c) => (
                    <tr
                      key={c.label}
                      onClick={() => onRiskParamsChange({ pair_index: c.index })}
                      style={{
                        cursor: "pointer",
                        background: riskParams.pair_index === c.index ? "rgba(139,108,255,0.2)" : undefined
                      }}
                    >
                      <td style={{ fontWeight: 700 }}>{c.label}</td>
                      <td>{c.sector}</td>
                      <td className="mono">{fmtNum(c.correlation)}</td>
                      <td className="mono">{fmtNum(c.hedge_ratio)}</td>
                      <td className="mono">{fmtNum(c.adf_stat)}</td>
                      <td className="mono">{fmtNum(c.p_value, 3)}</td>
                      <td>
                        <span className={`badge-pill ${c.is_cointegrated ? "pos" : "neutral"}`}>
                          {c.is_cointegrated ? "Yes" : "No"}
                        </span>
                      </td>
                      <td className="mono">{c.half_life ? `${fmtNum(c.half_life, 1)}d` : "N/A"}</td>
                      <td className="mono">{fmtNum(c.current_z)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          {data.pairs.active_backtest && (
            <div className="charts-equal-col">
              <div className="glass-card">
                <div className="card-header-row">
                  <h3 className="card-title">Kalman Spread Z-Score — {data.pairs.active_backtest.label}</h3>
                </div>
                <ResponsiveContainer width="100%" height={250}>
                  <LineChart data={data.pairs.active_backtest.zscore_series} margin={{ top: 8, right: 12, left: -12, bottom: 4 }}>
                    <CartesianGrid stroke="rgba(130, 145, 255, 0.14)" vertical={false} />
                    <XAxis dataKey="date" tickFormatter={(d) => String(d).slice(0, 4)} stroke="#8b95c9" tick={{ fontSize: 11 }} minTickGap={34} />
                    <YAxis stroke="#8b95c9" tick={{ fontSize: 11 }} />
                    <ReferenceLine y={2} stroke="#f47280" strokeDasharray="4 4" />
                    <ReferenceLine y={-2} stroke="#22d3a8" strokeDasharray="4 4" />
                    <Tooltip contentStyle={{ background: "#121738", border: "1px solid rgba(147,160,255,0.4)", borderRadius: 10, fontSize: 12 }} />
                    <Line type="monotone" dataKey="value" name="Z-Score" stroke="#4db7ff" strokeWidth={1.8} dot={false} />
                  </LineChart>
                </ResponsiveContainer>
              </div>

              <div className="glass-card">
                <div className="card-header-row">
                  <div>
                    <h3 className="card-title">Market-Neutral Pairs Equity Curve</h3>
                    <p className="card-subtitle">
                      Net CAGR: {fmtPct(data.pairs.active_backtest.cagr, true)} · {data.pairs.active_backtest.n_trades} trades · Latest Kalman β = {fmtNum(data.pairs.active_backtest.latest_beta)}
                    </p>
                  </div>
                </div>
                <ResponsiveContainer width="100%" height={250}>
                  <AreaChart data={data.pairs.active_backtest.equity_series} margin={{ top: 8, right: 12, left: -12, bottom: 4 }}>
                    <CartesianGrid stroke="rgba(130, 145, 255, 0.14)" vertical={false} />
                    <XAxis dataKey="date" tickFormatter={(d) => String(d).slice(0, 4)} stroke="#8b95c9" tick={{ fontSize: 11 }} minTickGap={34} />
                    <YAxis tickFormatter={(v) => `${Number(v).toFixed(2)}x`} stroke="#8b95c9" tick={{ fontSize: 11 }} domain={["auto", "auto"]} />
                    <Tooltip contentStyle={{ background: "#121738", border: "1px solid rgba(147,160,255,0.4)", borderRadius: 10, fontSize: 12 }} />
                    <Area type="monotone" dataKey="value" name="Equity" stroke="#22d3a8" fill="rgba(34,211,168,0.18)" strokeWidth={2.2} />
                  </AreaChart>
                </ResponsiveContainer>
              </div>
            </div>
          )}
        </>
      )}

      {subTab === "options" && (
        <>
          <div className="glass-card">
            <div className="card-header-row">
              <div>
                <h3 className="card-title">Options Tail-Hedge Overlay — Unhedged vs. Protective Put vs. Zero-Cost Collar</h3>
                <p className="card-subtitle">
                  Unhedged DD: {fmtPct(data.options_hedge.unhedged_dd)} · Put Hedge DD: {fmtPct(data.options_hedge.put_dd)} ({data.options_hedge.put_payout_months}/{data.options_hedge.total_months} payout months) · Collar DD: {fmtPct(data.options_hedge.collar_dd)}
                </p>
              </div>
              <div style={{ width: 200 }}>
                <div className="field-label">
                  <span>Put Strike OTM</span>
                  <span className="mono">{Math.round(riskParams.put_otm_pct * 100)}%</span>
                </div>
                <input
                  className="qp-range"
                  type="range"
                  min={2}
                  max={10}
                  value={Math.round(riskParams.put_otm_pct * 100)}
                  onChange={(e) => onRiskParamsChange({ put_otm_pct: Number(e.target.value) / 100 })}
                />
              </div>
            </div>
            <ResponsiveContainer width="100%" height={280}>
              <LineChart data={data.options_hedge.curves} margin={{ top: 8, right: 14, left: -10, bottom: 4 }}>
                <CartesianGrid stroke="rgba(130, 145, 255, 0.14)" vertical={false} />
                <XAxis dataKey="date" tickFormatter={(d) => String(d).slice(0, 4)} stroke="#8b95c9" tick={{ fontSize: 11 }} minTickGap={34} />
                <YAxis tickFormatter={(v) => `${Number(v).toFixed(1)}x`} stroke="#8b95c9" tick={{ fontSize: 11 }} />
                <Tooltip contentStyle={{ background: "#121738", border: "1px solid rgba(147,160,255,0.4)", borderRadius: 10, fontSize: 12 }} />
                <Legend wrapperStyle={{ fontSize: 11 }} />
                <Line type="monotone" dataKey="unhedged" name="Unhedged" stroke="#f6b74c" strokeDasharray="4 4" strokeWidth={2.0} dot={false} />
                <Line type="monotone" dataKey="protective_put" name="Protective Put" stroke="#c084fc" strokeWidth={2.2} dot={false} />
                <Line type="monotone" dataKey="zero_cost_collar" name="Zero-Cost Collar" stroke="#22d3a8" strokeWidth={2.4} dot={false} />
              </LineChart>
            </ResponsiveContainer>
          </div>

          <div className="glass-card">
            <div className="card-header-row">
              <h3 className="card-title">Black-Scholes-Merton European Put Greeks Surface</h3>
            </div>
            <div className="data-table-wrap">
              <table className="qp-table">
                <thead>
                  <tr>
                    <th>Expiry</th>
                    <th>Moneyness</th>
                    <th>Strike (₹)</th>
                    <th>Premium (₹)</th>
                    <th>% Spot</th>
                    <th>Delta</th>
                    <th>Gamma</th>
                    <th>Vega (1%)</th>
                    <th>Theta / Day</th>
                  </tr>
                </thead>
                <tbody>
                  {data.options_hedge.option_chain.map((r, idx) => (
                    <tr key={idx}>
                      <td className="mono">{r["Expiry (Days)"]}d</td>
                      <td className="mono">{r.Moneyness}</td>
                      <td className="mono">₹{Math.round(r["Strike (₹)"]).toLocaleString("en-IN")}</td>
                      <td className="mono">₹{Number(r["Premium (₹)"]).toFixed(2)}</td>
                      <td className="mono">{fmtPct(r["Premium (% Spot)"])}</td>
                      <td className="mono val-neg">{fmtNum(r.Delta, 3)}</td>
                      <td className="mono">{fmtNum(r.Gamma, 6)}</td>
                      <td className="mono">₹{Number(r["Vega (1% Vol)"]).toFixed(2)}</td>
                      <td className="mono val-neg">₹{Number(r["Theta (Daily ₹)"]).toFixed(2)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </>
      )}
    </>
  );
}
