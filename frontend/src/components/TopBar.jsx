import React, { useMemo, useState } from "react";
import { Bell, FileDown, Rocket, Search } from "lucide-react";

const QUICK_ROUTES = [
  { label: "Executive Overview", tab: "home", tag: "Workspace" },
  { label: "Factor Backtest & Scorecard", tab: "strategies", tag: "Strategies" },
  { label: "Markowitz & Black-Litterman", tab: "portfolio", tag: "Portfolio" },
  { label: "HRP & Marchenko-Pastur RMT", tab: "portfolio", tag: "Portfolio" },
  { label: "Student-t Monte Carlo VaR", tab: "risk", tag: "Risk" },
  { label: "Pairs Trading & Options Hedge", tab: "risk", tag: "Derivatives" },
  { label: "Brinson Attribution & ₹ Blotter", tab: "stock_trade", tag: "Trade Desk" }
];

export default function TopBar({
  tickers,
  sectorMap,
  onJumpToStock,
  onSelectTab,
  onExportPdf,
  exportingPdf,
  healthInfo
}) {
  const [query, setQuery] = useState("");
  const [showNotif, setShowNotif] = useState(false);

  const matches = useMemo(() => {
    const q = query.trim().toLowerCase();
    if (!q) return [];
    const stockHits = (tickers || [])
      .filter((t) => t.toLowerCase().includes(q) || (sectorMap?.[t] || "").toLowerCase().includes(q))
      .slice(0, 6)
      .map((t) => ({
        label: `${t.replace(".NS", "")} · ${sectorMap?.[t] || "NSE Equity"}`,
        tag: "Stock Lab",
        action: () => onJumpToStock(t)
      }));
    const routeHits = QUICK_ROUTES.filter((r) => r.label.toLowerCase().includes(q)).map((r) => ({
      label: r.label,
      tag: r.tag,
      action: () => onSelectTab(r.tab)
    }));
    return [...stockHits, ...routeHits].slice(0, 8);
  }, [query, tickers, sectorMap, onJumpToStock, onSelectTab]);

  return (
    <header className="topbar">
      <div className="search-wrap">
        <div className="search-box">
          <Search size={16} color="#8b95c9" />
          <input
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Search stocks, strategies, factors..."
          />
          <span className="kbd-hint">⌘ K</span>
        </div>
        {matches.length > 0 && (
          <div className="search-dropdown">
            {matches.map((m, idx) => (
              <button
                key={`${m.label}-${idx}`}
                type="button"
                className="search-result-btn"
                onClick={() => {
                  m.action();
                  setQuery("");
                }}
              >
                <span>{m.label}</span>
                <span className="badge-pill neutral">{m.tag}</span>
              </button>
            ))}
          </div>
        )}
      </div>

      <div className="topbar-actions">
        <div style={{ position: "relative" }}>
          <button
            type="button"
            className="icon-circle-btn"
            onClick={() => setShowNotif((v) => !v)}
            title="Engine cache status"
          >
            <Bell size={17} />
            <span className="notif-dot" />
          </button>
          {showNotif && (
            <div
              className="search-dropdown"
              style={{ width: 270, left: "auto", right: 0, padding: 14 }}
            >
              <div style={{ fontWeight: 700, fontSize: "0.84rem", marginBottom: 6 }}>
                QuantPulse Engine Live
              </div>
              <div style={{ fontSize: "0.76rem", color: "#c4cbf0", lineHeight: 1.5 }}>
                SQLite Cache Active: <strong className="mono">{healthInfo?.cached_tickers ?? 34}</strong>{" "}
                NSE tickers &amp; ETFs synced with 90-day lagged fundamentals.
              </div>
            </div>
          )}
        </div>

        <div className="avatar-circle" title="Priyanshu">
          PB
        </div>

        <button
          type="button"
          className="deploy-btn"
          onClick={onExportPdf}
          disabled={exportingPdf}
          title="Download 2-Page Institutional PDF Fund Fact Sheet"
        >
          {exportingPdf ? <FileDown size={15} /> : <Rocket size={15} />}
          <span>{exportingPdf ? "Generating PDF..." : "Export PDF"}</span>
        </button>
      </div>
    </header>
  );
}
