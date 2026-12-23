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
const fmtInr = (v) =>
  v == null ? "N/A" : `₹${Math.round(Number(v)).toLocaleString("en-IN")}`;

export default function StockTradeView({
  stockLabData,
  tradeDeskData,
  loadingStock,
  loadingTrade,
  selectedTicker,
  onSelectTicker,
  tradeParams,
  onTradeParamsChange
}) {
  const [subTab, setSubTab] = useState("stochastics");

  const sel = stockLabData?.selected;

  return (
    <>
      <div className="subtab-strip">
        <button type="button" className={`subtab-btn ${subTab === "stochastics" ? "active" : ""}`} onClick={() => setSubTab("stochastics")}>
          7Y Stock Trend &amp; GARCH/Kalman Lab
        </button>
        <button type="button" className={`subtab-btn ${subTab === "attribution" ? "active" : ""}`} onClick={() => setSubTab("attribution")}>
          Brinson Sector Attribution
        </button>
        <button type="button" className={`subtab-btn ${subTab === "blotter" ? "active" : ""}`} onClick={() => setSubTab("blotter")}>
          ₹ Order Blotter &amp; Tax Rebalancer
        </button>
      </div>

      {subTab === "stochastics" && (
        <>
          {loadingStock || !stockLabData ? (
            <div className="glass-card loading-banner">
              Fitting GARCH(1,1) MLE, Hurst R/S, Kalman Filter, Ornstein-Uhlenbeck &amp; EM Regimes across NSE universe...
            </div>
          ) : (
            <>
              <div className="glass-card">
                <div className="card-header-row">
                  <div>
                    <h3 className="card-title">
                      {sel.symbol} · {sel.sector} — ₹{Number(sel.latest_price).toLocaleString("en-IN", { minimumFractionDigits: 2 })}
                    </h3>
                    <p className="card-subtitle">
                      {sel.trend_signal} · {sel.fractal_regime} (H = {fmtNum(sel.hurst, 3)}) · GARCH Vol {fmtPct(sel.garch_current_vol)} (LR {fmtPct(sel.garch_long_run_vol)}) · Kalman Drift {fmtPct(sel.kalman_drift, true)} · EM Stress Prob {fmtPct(sel.stress_prob)}
                    </p>
                  </div>
                  <select
                    className="qp-select"
                    style={{ width: 220 }}
                    value={selectedTicker || sel.ticker}
                    onChange={(e) => onSelectTicker(e.target.value)}
                  >
                    {stockLabData.screener.map((row) => (
                      <option key={row.ticker} value={row.ticker}>
                        {row.symbol} · {row.sector}
                      </option>
                    ))}
                  </select>
                </div>

                <ResponsiveContainer width="100%" height={290}>
                  <LineChart data={sel.price_series} margin={{ top: 8, right: 14, left: -4, bottom: 4 }}>
                    <CartesianGrid stroke="rgba(130, 145, 255, 0.14)" vertical={false} />
                    <XAxis dataKey="date" tickFormatter={(d) => String(d).slice(0, 4)} stroke="#8b95c9" tick={{ fontSize: 11 }} minTickGap={34} />
                    <YAxis tickFormatter={(v) => `₹${Math.round(v)}`} stroke="#8b95c9" tick={{ fontSize: 11 }} domain={["auto", "auto"]} />
                    <Tooltip contentStyle={{ background: "#121738", border: "1px solid rgba(147,160,255,0.4)", borderRadius: 10, fontSize: 12 }} />
                    <Legend wrapperStyle={{ fontSize: 11 }} />
                    <Line type="monotone" dataKey="price" name="Close (₹)" stroke="#e2e8f0" strokeWidth={1.6} dot={false} />
                    <Line type="monotone" dataKey="kalman" name="Kalman Trend" stroke="#22d3a8" strokeWidth={2.5} dot={false} />
                    <Line type="monotone" dataKey="sma50" name="50D SMA" stroke="#c084fc" strokeDasharray="3 3" strokeWidth={1.4} dot={false} />
                    <Line type="monotone" dataKey="sma200" name="200D SMA" stroke="#f6b74c" strokeDasharray="5 4" strokeWidth={1.6} dot={false} />
                  </LineChart>
                </ResponsiveContainer>
              </div>

              <div className="charts-equal-col">
                <div className="glass-card">
                  <div className="card-header-row">
                    <h3 className="card-title">
                      GARCH(1,1) Conditional Volatility (α={fmtNum(sel.garch_alpha, 2)}, β={fmtNum(sel.garch_beta, 2)})
                    </h3>
                  </div>
                  <ResponsiveContainer width="100%" height={240}>
                    <AreaChart data={sel.garch_series} margin={{ top: 8, right: 12, left: -12, bottom: 4 }}>
                      <CartesianGrid stroke="rgba(130, 145, 255, 0.14)" vertical={false} />
                      <XAxis dataKey="date" tickFormatter={(d) => String(d).slice(0, 4)} stroke="#8b95c9" tick={{ fontSize: 11 }} minTickGap={34} />
                      <YAxis tickFormatter={(v) => `${Number(v).toFixed(0)}%`} stroke="#8b95c9" tick={{ fontSize: 11 }} />
                      <ReferenceLine y={sel.garch_long_run_vol * 100} stroke="#f6b74c" strokeDasharray="4 4" />
                      <Tooltip contentStyle={{ background: "#121738", border: "1px solid rgba(147,160,255,0.4)", borderRadius: 10, fontSize: 12 }} />
                      <Area type="monotone" dataKey="value" name="GARCH Vol %" stroke="#c084fc" fill="rgba(192,132,252,0.22)" strokeWidth={2} />
                    </AreaChart>
                  </ResponsiveContainer>
                </div>

                <div className="glass-card">
                  <div className="card-header-row">
                    <h3 className="card-title">21-Day GARCH Volatility Forecast Term Structure</h3>
                  </div>
                  <ResponsiveContainer width="100%" height={240}>
                    <LineChart data={sel.garch_forecast} margin={{ top: 8, right: 12, left: -12, bottom: 4 }}>
                      <CartesianGrid stroke="rgba(130, 145, 255, 0.14)" vertical={false} />
                      <XAxis dataKey="day" stroke="#8b95c9" tick={{ fontSize: 11 }} />
                      <YAxis tickFormatter={(v) => `${Number(v).toFixed(1)}%`} stroke="#8b95c9" tick={{ fontSize: 11 }} domain={["auto", "auto"]} />
                      <ReferenceLine y={sel.garch_long_run_vol * 100} stroke="#f6b74c" strokeDasharray="4 4" />
                      <Tooltip contentStyle={{ background: "#121738", border: "1px solid rgba(147,160,255,0.4)", borderRadius: 10, fontSize: 12 }} />
                      <Line type="monotone" dataKey="vol" name="Forecast Vol %" stroke="#22d3a8" strokeWidth={2.5} dot={{ r: 3 }} />
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              </div>

              <div className="glass-card">
                <div className="card-header-row">
                  <h3 className="card-title">Universe Stochastic &amp; Historical Trend Screener</h3>
                </div>
                <div className="data-table-wrap">
                  <table className="qp-table">
                    <thead>
                      <tr>
                        <th>Stock</th>
                        <th>LTP (₹)</th>
                        <th>1Y Return</th>
                        <th>Full CAGR</th>
                        <th>Trend</th>
                        <th>Hurst (H)</th>
                        <th>GARCH Vol</th>
                        <th>Kalman Drift</th>
                        <th>OU Half-Life</th>
                        <th>Stress Prob</th>
                      </tr>
                    </thead>
                    <tbody>
                      {stockLabData.screener.map((row) => (
                        <tr key={row.ticker} onClick={() => onSelectTicker(row.ticker)} style={{ cursor: "pointer" }}>
                          <td style={{ fontWeight: 700 }}>{row.symbol}</td>
                          <td className="mono">₹{Number(row.price).toFixed(2)}</td>
                          <td className={`mono ${(row.return_1y ?? 0) >= 0 ? "val-pos" : "val-neg"}`}>{fmtPct(row.return_1y, true)}</td>
                          <td className={`mono ${(row.cagr_full ?? 0) >= 0 ? "val-pos" : "val-neg"}`}>{fmtPct(row.cagr_full, true)}</td>
                          <td>{row.trend_signal}</td>
                          <td className="mono">{fmtNum(row.hurst, 3)}</td>
                          <td className="mono">{fmtPct(row.garch_vol)}</td>
                          <td className={`mono ${(row.kalman_drift ?? 0) >= 0 ? "val-pos" : "val-neg"}`}>{fmtPct(row.kalman_drift, true)}</td>
                          <td className="mono">{row.ou_half_life ? `${fmtNum(row.ou_half_life, 1)}d` : "N/A"}</td>
                          <td className="mono">{fmtPct(row.stress_prob)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            </>
          )}
        </>
      )}

      {subTab === "attribution" && (
        <>
          {loadingTrade || !tradeDeskData ? (
            <div className="glass-card loading-banner">Computing Brinson-Hood-Beebower sector attribution...</div>
          ) : (
            <div className="glass-card">
              <div className="card-header-row">
                <div>
                  <h3 className="card-title">Brinson-Hood-Beebower Sector Performance Attribution</h3>
                  <p className="card-subtitle">
                    Active Return: {fmtPct(tradeDeskData.brinson.active_return, true)} = Allocation {fmtPct(tradeDeskData.brinson.allocation_effect, true)} + Selection {fmtPct(tradeDeskData.brinson.selection_effect, true)} + Interaction {fmtPct(tradeDeskData.brinson.interaction_effect, true)}
                  </p>
                </div>
              </div>
              <ResponsiveContainer width="100%" height={270}>
                <BarChart data={tradeDeskData.brinson.sectors} margin={{ top: 8, right: 14, left: -12, bottom: 4 }}>
                  <CartesianGrid stroke="rgba(130, 145, 255, 0.14)" vertical={false} />
                  <XAxis dataKey="Sector" stroke="#8b95c9" tick={{ fontSize: 10 }} />
                  <YAxis tickFormatter={(v) => `${(v * 100).toFixed(1)}%`} stroke="#8b95c9" tick={{ fontSize: 11 }} />
                  <Tooltip formatter={(v) => `${(v * 100).toFixed(2)}%`} contentStyle={{ background: "#121738", border: "1px solid rgba(147,160,255,0.4)", borderRadius: 10 }} />
                  <Legend wrapperStyle={{ fontSize: 11 }} />
                  <Bar dataKey="Allocation Effect" fill="#4db7ff" stackId="a" />
                  <Bar dataKey="Selection Effect" fill="#22d3a8" stackId="a" />
                  <Bar dataKey="Interaction Effect" fill="#c084fc" stackId="a" />
                </BarChart>
              </ResponsiveContainer>
            </div>
          )}
        </>
      )}

      {subTab === "blotter" && (
        <>
          {loadingTrade || !tradeDeskData ? (
            <div className="glass-card loading-banner">Generating executable ₹ NSE Order Blotter &amp; STCG/LTCG tax plan...</div>
          ) : (
            <>
              <div className="glass-card">
                <div className="card-header-row">
                  <div>
                    <h3 className="card-title">Interactive ₹ Capital Allocator &amp; NSE Order Blotter</h3>
                    <p className="card-subtitle">
                      Deployed {fmtInr(tradeDeskData.blotter.invested_capital)} ({fmtPct(tradeDeskData.blotter.deployment_ratio)}) · Cash Buffer {fmtInr(tradeDeskData.blotter.residual_cash)} · Est. Entry Fees {fmtInr(tradeDeskData.blotter.estimated_total_costs)}
                    </p>
                  </div>
                  <div style={{ display: "flex", gap: 10, alignItems: "center" }}>
                    <input
                      className="qp-input mono"
                      style={{ width: 150 }}
                      type="number"
                      min={50000}
                      step={50000}
                      value={tradeParams.capital_inr}
                      onChange={(e) => onTradeParamsChange({ capital_inr: Number(e.target.value) })}
                    />
                    <select
                      className="qp-select"
                      style={{ width: 190 }}
                      value={tradeParams.portfolio_choice}
                      onChange={(e) => onTradeParamsChange({ portfolio_choice: e.target.value })}
                    >
                      <option value="Latest Factor Strategy">Latest Factor Strategy</option>
                      <option value="Maximum Sharpe">Maximum Sharpe</option>
                      <option value="Risk Parity">Risk Parity</option>
                      <option value="Hierarchical Risk Parity">Hierarchical Risk Parity</option>
                    </select>
                  </div>
                </div>
                <div className="data-table-wrap">
                  <table className="qp-table">
                    <thead>
                      <tr>
                        <th>Stock</th>
                        <th>Sector</th>
                        <th>LTP (₹)</th>
                        <th>Target %</th>
                        <th>Qty</th>
                        <th>Order Value (₹)</th>
                        <th>Actual %</th>
                        <th>Est. Taxes &amp; Slip (₹)</th>
                      </tr>
                    </thead>
                    <tbody>
                      {tradeDeskData.blotter.orders.map((o) => (
                        <tr key={o.Ticker}>
                          <td style={{ fontWeight: 700 }}>{o.Stock}</td>
                          <td>{o.Sector}</td>
                          <td className="mono">₹{Number(o["LTP (₹)"]).toFixed(2)}</td>
                          <td className="mono">{fmtPct(o["Target Weight"])}</td>
                          <td className="mono val-pos">{o["Qty (Shares)"]}</td>
                          <td className="mono">{fmtInr(o["Order Value (₹)"])}</td>
                          <td className="mono">{fmtPct(o["Actual Weight"])}</td>
                          <td className="mono val-neg">₹{Number(o["Est. Taxes & Slippage (₹)"]).toFixed(2)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>

              <div className="glass-card">
                <div className="card-header-row">
                  <div>
                    <h3 className="card-title">Indian STCG (20%) / LTCG (12.5%) Tax-Aware Rebalancer</h3>
                    <p className="card-subtitle">
                      Est. Total Tax {fmtInr(tradeDeskData.rebalance.estimated_total_tax)} (STCG {fmtInr(tradeDeskData.rebalance.estimated_stcg_tax)} · LTCG {fmtInr(tradeDeskData.rebalance.estimated_ltcg_tax)}) · One-Way Turnover {fmtPct(tradeDeskData.rebalance.one_way_turnover)}
                    </p>
                  </div>
                  <div style={{ width: 200 }}>
                    <div className="field-label">
                      <span>L1 Turnover Penalty (λ)</span>
                      <span className="mono">{tradeParams.turnover_penalty.toFixed(3)}</span>
                    </div>
                    <input
                      className="qp-range"
                      type="range"
                      min={0}
                      max={0.15}
                      step={0.005}
                      value={tradeParams.turnover_penalty}
                      onChange={(e) => onTradeParamsChange({ turnover_penalty: Number(e.target.value) })}
                    />
                  </div>
                </div>
                <div className="data-table-wrap">
                  <table className="qp-table">
                    <thead>
                      <tr>
                        <th>Stock</th>
                        <th>Action</th>
                        <th>Curr Qty</th>
                        <th>Target Qty</th>
                        <th>Delta</th>
                        <th>Trade Value</th>
                        <th>Realized P&amp;L</th>
                        <th>Tax Bucket</th>
                      </tr>
                    </thead>
                    <tbody>
                      {tradeDeskData.rebalance.orders.slice(0, 12).map((o) => (
                        <tr key={o.Stock}>
                          <td style={{ fontWeight: 700 }}>{o.Stock}</td>
                          <td>
                            <span className={`badge-pill ${o.Action === "BUY" ? "pos" : "neg"}`}>{o.Action}</span>
                          </td>
                          <td className="mono">{o["Current Qty"]}</td>
                          <td className="mono">{o["Target Qty"]}</td>
                          <td className={`mono ${o["Delta Qty"] >= 0 ? "val-pos" : "val-neg"}`}>
                            {o["Delta Qty"] > 0 ? `+${o["Delta Qty"]}` : o["Delta Qty"]}
                          </td>
                          <td className="mono">{fmtInr(Math.abs(o["Trade Value (₹)"]))}</td>
                          <td className={`mono ${o["Realized P&L (₹)"] >= 0 ? "val-pos" : "val-neg"}`}>
                            {fmtInr(o["Realized P&L (₹)"])}
                          </td>
                          <td>{o["Tax Bucket"]}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            </>
          )}
        </>
      )}
    </>
  );
}
