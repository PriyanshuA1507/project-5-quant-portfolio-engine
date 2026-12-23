import React from "react";
import { Info, Scale, Shield, Sparkles, TrendingUp } from "lucide-react";
import {
  Area,
  AreaChart,
  CartesianGrid,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
  ZAxis
} from "recharts";

const fmtPct = (v, signed = false) => {
  if (v == null) return "N/A";
  const pct = (v * 100).toFixed(2);
  return signed && v >= 0 ? `+${pct}%` : `${pct}%`;
};

const fmtNum = (v, digits = 2) => (v == null ? "N/A" : Number(v).toFixed(digits));

export default function OverviewView({ data, onSelectStock }) {
  if (!data) {
    return <div className="glass-card loading-banner">Loading NSE QuantPulse overview...</div>;
  }

  const { meta, kpis, cumulative_series, risk_return_points, watchlist } = data;
  const primaryPoint = risk_return_points.filter((p) => p.is_primary);
  const benchPoint = risk_return_points.filter((p) => p.is_benchmark);
  const otherPoints = risk_return_points.filter((p) => !p.is_primary && !p.is_benchmark);

  const stratLabel = meta.primary_strategy_name;
  const outperf =
    kpis.cagr_vs_nifty != null
      ? `outperforming Nifty 50 (${fmtPct(meta.nifty_cagr)}) by ${fmtPct(kpis.cagr_vs_nifty, true)}/yr`
      : "";
  const hacSentence =
    kpis.hac_alpha != null
      ? ` Newey-West HAC CAPM Alpha is ${fmtPct(kpis.hac_alpha, true)}/yr (t = ${kpis.hac_t_stat >= 0 ? "+" : ""}${fmtNum(kpis.hac_t_stat)}, p = ${fmtNum(kpis.hac_p_value, 4)}).`
      : "";

  return (
    <>
      <div className="exec-summary-banner">
        <div className="exec-summary-left">
          <Sparkles size={20} color="#3b2fb8" style={{ flexShrink: 0, marginTop: 2 }} />
          <div>
            <h2 className="exec-summary-title">30-Second Executive Summary — {stratLabel}</h2>
            <p className="exec-summary-body">
              Over {meta.active_days.toLocaleString()} active NSE trading days, {stratLabel}{" "}
              compounded at {fmtPct(kpis.net_cagr)} net of Indian delivery taxes &amp; slippage (
              {outperf}), achieving a {fmtNum(kpis.sharpe)} Sharpe Ratio and{" "}
              {fmtPct(kpis.max_drawdown)} max drawdown.{hacSentence}
            </p>
          </div>
        </div>
        <Info size={18} color="#30387a" style={{ flexShrink: 0, marginTop: 2 }} />
      </div>

      <div className="charts-two-col">
        <div className="glass-card">
          <div className="card-header-row">
            <div className="card-title-wrap">
              <h3 className="card-title">Cumulative Returns</h3>
              <Info size={14} color="#8b95c9" />
            </div>
            <div className="legend-inline">
              <span>
                <span className="legend-dot" style={{ background: "#b37bff" }} />
                {stratLabel} ({fmtPct(kpis.net_cagr)} CAGR)
              </span>
              <span>
                <span className="legend-dot" style={{ background: "#4db7ff" }} />
                Nifty 50 ({fmtPct(meta.nifty_cagr)} CAGR)
              </span>
            </div>
          </div>

          <ResponsiveContainer width="100%" height={265}>
            <AreaChart data={cumulative_series} margin={{ top: 8, right: 12, left: -12, bottom: 2 }}>
              <defs>
                <linearGradient id="stratGrad" x1="0" y1="0" x2="0" y2="1">
                  <stop offset="5%" stopColor="#a855f7" stopOpacity={0.38} />
                  <stop offset="95%" stopColor="#a855f7" stopOpacity={0.02} />
                </linearGradient>
                <linearGradient id="benchGrad" x1="0" y1="0" x2="0" y2="1">
                  <stop offset="5%" stopColor="#38bdf8" stopOpacity={0.28} />
                  <stop offset="95%" stopColor="#38bdf8" stopOpacity={0.02} />
                </linearGradient>
              </defs>
              <CartesianGrid stroke="rgba(130, 145, 255, 0.14)" vertical={false} />
              <XAxis
                dataKey="date"
                tickFormatter={(d) => String(d).slice(0, 4)}
                stroke="#8b95c9"
                tick={{ fontSize: 11 }}
                minTickGap={34}
              />
              <YAxis
                tickFormatter={(v) => `${Number(v).toFixed(1)}x`}
                stroke="#8b95c9"
                tick={{ fontSize: 11 }}
                domain={["auto", "auto"]}
              />
              <Tooltip
                contentStyle={{
                  background: "#121738",
                  border: "1px solid rgba(147,160,255,0.4)",
                  borderRadius: 10,
                  fontSize: 12
                }}
                formatter={(val, name) => [
                  `${Number(val).toFixed(2)}x`,
                  name === "strategy" ? stratLabel : "Nifty 50"
                ]}
              />
              <Area
                type="monotone"
                dataKey="strategy"
                stroke="#b37bff"
                strokeWidth={2.6}
                fill="url(#stratGrad)"
                dot={false}
              />
              <Area
                type="monotone"
                dataKey="benchmark"
                stroke="#4db7ff"
                strokeWidth={2.2}
                fill="url(#benchGrad)"
                dot={false}
              />
            </AreaChart>
          </ResponsiveContainer>
        </div>

        <div className="glass-card">
          <div className="card-header-row">
            <div className="card-title-wrap">
              <h3 className="card-title">Risk–Return Profile</h3>
              <Info size={14} color="#8b95c9" />
            </div>
            <div className="legend-inline">
              <span>
                <span className="legend-dot" style={{ background: "#b37bff" }} />
                {stratLabel.split(" ")[0]} (Sharpe {fmtNum(kpis.sharpe)})
              </span>
              <span>
                <span className="legend-dot" style={{ background: "#4db7ff" }} />
                Nifty 50
              </span>
            </div>
          </div>

          <ResponsiveContainer width="100%" height={265}>
            <ScatterChart margin={{ top: 12, right: 18, left: -12, bottom: 12 }}>
              <CartesianGrid stroke="rgba(130, 145, 255, 0.14)" />
              <XAxis
                type="number"
                dataKey="volatility"
                name="Volatility"
                unit="%"
                stroke="#8b95c9"
                tick={{ fontSize: 11 }}
                domain={["auto", "auto"]}
                label={{
                  value: "Annual Volatility",
                  position: "insideBottom",
                  offset: -6,
                  fill: "#8b95c9",
                  fontSize: 11
                }}
              />
              <YAxis
                type="number"
                dataKey="return"
                name="Annual Return"
                unit="%"
                stroke="#8b95c9"
                tick={{ fontSize: 11 }}
                domain={["auto", "auto"]}
              />
              <ZAxis range={[90, 180]} />
              <Tooltip
                cursor={{ strokeDasharray: "3 3" }}
                contentStyle={{
                  background: "#121738",
                  border: "1px solid rgba(147,160,255,0.4)",
                  borderRadius: 10,
                  fontSize: 12
                }}
                formatter={(val, name) => [`${val}%`, name]}
                labelFormatter={(_, payload) => payload?.[0]?.payload?.name || ""}
              />
              <Scatter name="Peer Strategies" data={otherPoints} fill="#6366f1" fillOpacity={0.45} />
              <Scatter name={stratLabel} data={primaryPoint} fill="#c084fc" stroke="#ffffff" strokeWidth={2} />
              <Scatter name="Nifty 50" data={benchPoint} fill="#38bdf8" stroke="#ffffff" strokeWidth={2} />
            </ScatterChart>
          </ResponsiveContainer>
        </div>
      </div>

      <section className="bottom-kpi-grid">
        <div className="kpi-tile">
          <div className="kpi-icon-box">
            <TrendingUp size={20} />
          </div>
          <div className="kpi-tile-body">
            <div className="kpi-tile-label">NET STRATEGY CAGR</div>
            <div className="kpi-tile-val-row">
              <span className="kpi-tile-val">{fmtPct(kpis.net_cagr)}</span>
              {kpis.cagr_vs_nifty != null && (
                <span className={`badge-pill ${kpis.cagr_vs_nifty >= 0 ? "pos" : "neg"}`}>
                  {fmtPct(kpis.cagr_vs_nifty, true)} vs Nifty
                </span>
              )}
            </div>
          </div>
        </div>

        <div className="kpi-tile">
          <div className="kpi-icon-box">
            <Scale size={20} />
          </div>
          <div className="kpi-tile-body">
            <div className="kpi-tile-label">RISK-ADJUSTED SHARPE</div>
            <div className="kpi-tile-val-row">
              <span className="kpi-tile-val">{fmtNum(kpis.sharpe)}</span>
              {kpis.sharpe_vs_nifty != null && (
                <span className={`badge-pill ${kpis.sharpe_vs_nifty >= 0 ? "pos" : "neg"}`}>
                  {kpis.sharpe_vs_nifty >= 0 ? "+" : ""}
                  {fmtNum(kpis.sharpe_vs_nifty)} vs Nifty
                </span>
              )}
            </div>
          </div>
        </div>

        <div className="kpi-tile">
          <div className="kpi-icon-box">
            <Shield size={20} />
          </div>
          <div className="kpi-tile-body">
            <div className="kpi-tile-label">STUDENT-T 99% 1D CVAR</div>
            <div className="kpi-tile-val-row">
              <span className="kpi-tile-val">{fmtPct(kpis.student_t_cvar_99)}</span>
              {kpis.cvar_tail_gap_pp != null && (
                <span className="badge-pill pos">+{fmtNum(kpis.cvar_tail_gap_pp)} pp tail</span>
              )}
            </div>
          </div>
        </div>

        <div className="kpi-tile">
          <div className="kpi-icon-box">α</div>
          <div className="kpi-tile-body">
            <div className="kpi-tile-label">NEWEY-WEST HAC ALPHA</div>
            <div className="kpi-tile-val-row">
              <span className="kpi-tile-val">{fmtPct(kpis.hac_alpha, true)}/yr</span>
              {kpis.hac_t_stat != null && (
                <span className={`badge-pill ${kpis.hac_t_stat >= 1.96 ? "pos" : "neutral"}`}>
                  t = {kpis.hac_t_stat >= 0 ? "+" : ""}
                  {fmtNum(kpis.hac_t_stat)}
                </span>
              )}
            </div>
          </div>
        </div>
      </section>

      <div className="glass-card">
        <div className="card-header-row">
          <div>
            <h3 className="card-title">Active NSE Portfolio Watchlist</h3>
            <p className="card-subtitle">
              Click any holding to open its 7-year Kalman, GARCH(1,1), Hurst &amp; EM Regime deep dive.
            </p>
          </div>
        </div>
        <div className="watchlist-grid">
          {(watchlist || []).map((item) => {
            const span = Math.max(item.high_52w - item.low_52w, 1e-6);
            const posPct = Math.min(Math.max(((item.price - item.low_52w) / span) * 100, 6), 100);
            const r1y = item.return_1y;
            return (
              <div
                key={item.ticker}
                className="watch-card"
                onClick={() => onSelectStock(item.ticker)}
              >
                <div className="pulse-head">
                  <div>
                    <div style={{ fontWeight: 800, fontSize: "0.95rem" }}>{item.symbol}</div>
                    <div style={{ fontSize: "0.72rem", color: "#8b95c9" }}>{item.sector}</div>
                  </div>
                  <span className={`badge-pill ${(r1y ?? 0) >= 0 ? "pos" : "neg"}`}>
                    {r1y == null ? "N/A" : `${r1y >= 0 ? "+" : ""}${(r1y * 100).toFixed(1)}% 1Y`}
                  </span>
                </div>
                <div
                  style={{
                    display: "flex",
                    justifyContent: "space-between",
                    alignItems: "baseline",
                    marginTop: 8
                  }}
                >
                  <span className="mono" style={{ fontSize: "1.06rem", fontWeight: 700 }}>
                    ₹{item.price.toLocaleString("en-IN", { minimumFractionDigits: 2 })}
                  </span>
                  {item.weight > 0 && (
                    <span className="mono" style={{ fontSize: "0.74rem", color: "#a5b4fc" }}>
                      {(item.weight * 100).toFixed(1)}% wt
                    </span>
                  )}
                </div>
                <div className="range-bar-track">
                  <div className="range-bar-fill" style={{ width: `${posPct}%` }} />
                </div>
                <div
                  className="mono"
                  style={{
                    display: "flex",
                    justifyContent: "space-between",
                    fontSize: "0.68rem",
                    color: "#8b95c9"
                  }}
                >
                  <span>L ₹{Math.round(item.low_52w).toLocaleString("en-IN")}</span>
                  <span>H ₹{Math.round(item.high_52w).toLocaleString("en-IN")}</span>
                </div>
              </div>
            );
          })}
        </div>
      </div>
    </>
  );
}
