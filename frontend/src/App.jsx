import React, { useEffect, useMemo, useState } from "react";
import {
  downloadFactSheetPdf,
  fetchFactors,
  fetchHealth,
  fetchOverview,
  fetchPortfolioLab,
  fetchRiskDerivatives,
  fetchStockLab,
  fetchTradeDesk,
  fetchUniverse
} from "./api/client.js";
import HeroBanner from "./components/HeroBanner.jsx";
import Sidebar from "./components/Sidebar.jsx";
import TopBar from "./components/TopBar.jsx";
import OverviewView from "./views/OverviewView.jsx";
import PortfolioLabView from "./views/PortfolioLabView.jsx";
import RiskDerivativesView from "./views/RiskDerivativesView.jsx";
import StockTradeView from "./views/StockTradeView.jsx";
import StrategiesView from "./views/StrategiesView.jsx";

const DEFAULT_PRESET = "Nifty Top 20 (Recommended)";

const DEFAULT_PARAMS = {
  tickers: [
    "HDFCBANK.NS",
    "ICICIBANK.NS",
    "RELIANCE.NS",
    "TCS.NS",
    "INFY.NS",
    "ITC.NS",
    "LT.NS",
    "SBIN.NS",
    "BHARTIARTL.NS",
    "KOTAKBANK.NS",
    "AXISBANK.NS",
    "HINDUNILVR.NS",
    "BAJFINANCE.NS",
    "MARUTI.NS",
    "M&M.NS",
    "SUNPHARMA.NS",
    "TITAN.NS",
    "HCLTECH.NS",
    "NTPC.NS",
    "POWERGRID.NS"
  ],
  years: 7,
  primary_strategy: "multi_factor",
  rebalance_frequency: "Q",
  top_n: 10,
  weighting_method: "equal",
  max_weight: 0.15,
  risk_free_rate: 0.065,
  use_ledoit_wolf: true,
  target_volatility: null,
  brokerage_bps: 3.0,
  stt_bps: 10.0,
  slippage_bps: 5.0,
  horizon_days: 1,
  n_simulations: 5000,
  student_t_df: 5.0
};

export default function App() {
  const [activeTab, setActiveTab] = useState("home");
  const [universeMeta, setUniverseMeta] = useState(null);
  const [healthInfo, setHealthInfo] = useState(null);
  const [presetName, setPresetName] = useState(DEFAULT_PRESET);
  const [customTickerInput, setCustomTickerInput] = useState("");
  const [params, setParams] = useState(DEFAULT_PARAMS);
  const [errorMsg, setErrorMsg] = useState("");
  const [exportingPdf, setExportingPdf] = useState(false);

  const [overviewData, setOverviewData] = useState(null);
  const [factorsData, setFactorsData] = useState(null);
  const [portfolioData, setPortfolioData] = useState(null);
  const [riskData, setRiskData] = useState(null);
  const [stockLabData, setStockLabData] = useState(null);
  const [tradeDeskData, setTradeDeskData] = useState(null);

  const [loadingMap, setLoadingMap] = useState({});

  const [labParams, setLabParams] = useState({
    risk_aversion: 2.5,
    tau: 0.05,
    include_factor_views: true,
    abs_ticker: "HDFCBANK.NS",
    abs_return: 0.2,
    abs_confidence: 0.65,
    linkage_method: "ward",
    use_rmt: true
  });

  const [riskParams, setRiskParams] = useState({
    portfolio_choice: "Latest Factor Strategy",
    put_otm_pct: 0.05,
    iv_premium: 1.1,
    pair_index: 0,
    entry_z: 2.0,
    exit_z: 0.5
  });

  const [selectedTicker, setSelectedTicker] = useState("HDFCBANK.NS");
  const [tradeParams, setTradeParams] = useState({
    capital_inr: 1000000,
    attribution_days: 252,
    portfolio_choice: "Latest Factor Strategy",
    cash_infusion: 200000,
    turnover_penalty: 0.02
  });

  useEffect(() => {
    fetchUniverse().then(setUniverseMeta).catch(() => {});
    fetchHealth().then(setHealthInfo).catch(() => {});
  }, []);

  const effectiveParams = useMemo(() => {
    const extras = customTickerInput
      .split(",")
      .map((s) => s.trim().toUpperCase())
      .filter(Boolean)
      .map((s) => (s.endsWith(".NS") || s.endsWith(".BO") || s.startsWith("^") ? s : `${s}.NS`));
    const merged = Array.from(new Set([...params.tickers, ...extras]));
    return { ...params, tickers: merged };
  }, [params, customTickerInput]);

  useEffect(() => {
    let cancelled = false;
    setErrorMsg("");
    setLoadingMap((m) => ({ ...m, overview: true }));
    fetchOverview(effectiveParams)
      .then((res) => {
        if (!cancelled) setOverviewData(res);
      })
      .catch((err) => {
        if (!cancelled) setErrorMsg(err.message);
      })
      .finally(() => {
        if (!cancelled) setLoadingMap((m) => ({ ...m, overview: false }));
      });
    return () => {
      cancelled = true;
    };
  }, [effectiveParams]);

  useEffect(() => {
    if (activeTab !== "strategies") return;
    let cancelled = false;
    setLoadingMap((m) => ({ ...m, factors: true }));
    fetchFactors(effectiveParams)
      .then((res) => {
        if (!cancelled) setFactorsData(res);
      })
      .catch((err) => {
        if (!cancelled) setErrorMsg(err.message);
      })
      .finally(() => {
        if (!cancelled) setLoadingMap((m) => ({ ...m, factors: false }));
      });
    return () => {
      cancelled = true;
    };
  }, [activeTab, effectiveParams]);

  useEffect(() => {
    if (activeTab !== "portfolio") return;
    let cancelled = false;
    setLoadingMap((m) => ({ ...m, portfolio: true }));
    fetchPortfolioLab({ ...effectiveParams, ...labParams })
      .then((res) => {
        if (!cancelled) setPortfolioData(res);
      })
      .catch((err) => {
        if (!cancelled) setErrorMsg(err.message);
      })
      .finally(() => {
        if (!cancelled) setLoadingMap((m) => ({ ...m, portfolio: false }));
      });
    return () => {
      cancelled = true;
    };
  }, [activeTab, effectiveParams, labParams]);

  useEffect(() => {
    if (activeTab !== "risk") return;
    let cancelled = false;
    setLoadingMap((m) => ({ ...m, risk: true }));
    fetchRiskDerivatives({ ...effectiveParams, ...riskParams })
      .then((res) => {
        if (!cancelled) setRiskData(res);
      })
      .catch((err) => {
        if (!cancelled) setErrorMsg(err.message);
      })
      .finally(() => {
        if (!cancelled) setLoadingMap((m) => ({ ...m, risk: false }));
      });
    return () => {
      cancelled = true;
    };
  }, [activeTab, effectiveParams, riskParams]);

  useEffect(() => {
    if (activeTab !== "stock_trade") return;
    let cancelled = false;
    setLoadingMap((m) => ({ ...m, stock: true }));
    fetchStockLab({ ...effectiveParams, selected_ticker: selectedTicker })
      .then((res) => {
        if (!cancelled) setStockLabData(res);
      })
      .catch((err) => {
        if (!cancelled) setErrorMsg(err.message);
      })
      .finally(() => {
        if (!cancelled) setLoadingMap((m) => ({ ...m, stock: false }));
      });
    return () => {
      cancelled = true;
    };
  }, [activeTab, effectiveParams, selectedTicker]);

  useEffect(() => {
    if (activeTab !== "stock_trade") return;
    let cancelled = false;
    setLoadingMap((m) => ({ ...m, trade: true }));
    fetchTradeDesk({ ...effectiveParams, ...tradeParams })
      .then((res) => {
        if (!cancelled) setTradeDeskData(res);
      })
      .catch((err) => {
        if (!cancelled) setErrorMsg(err.message);
      })
      .finally(() => {
        if (!cancelled) setLoadingMap((m) => ({ ...m, trade: false }));
      });
    return () => {
      cancelled = true;
    };
  }, [activeTab, effectiveParams, tradeParams]);

  const handlePresetChange = (name) => {
    setPresetName(name);
    const list = universeMeta?.presets?.[name];
    if (list && list.length >= 5) {
      setParams((prev) => ({ ...prev, tickers: list, top_n: Math.min(prev.top_n, list.length) }));
    }
  };

  const handleToggleTicker = (sym) => {
    setParams((prev) => {
      const exists = prev.tickers.includes(sym);
      if (exists && prev.tickers.length <= 5) return prev;
      const next = exists ? prev.tickers.filter((t) => t !== sym) : [...prev.tickers, sym];
      return { ...prev, tickers: next, top_n: Math.min(prev.top_n, next.length) };
    });
  };

  const handleJumpToStock = (ticker) => {
    setSelectedTicker(ticker);
    setActiveTab("stock_trade");
  };

  const handleExportPdf = async () => {
    setExportingPdf(true);
    try {
      await downloadFactSheetPdf(effectiveParams);
    } catch (err) {
      setErrorMsg(err.message);
    } finally {
      setExportingPdf(false);
    }
  };

  return (
    <div className="app-shell">
      <Sidebar
        activeTab={activeTab}
        onSelectTab={setActiveTab}
        universeMeta={universeMeta}
        presetName={presetName}
        onPresetChange={handlePresetChange}
        params={effectiveParams}
        onParamsChange={(patch) => setParams((prev) => ({ ...prev, ...patch }))}
        customTickerInput={customTickerInput}
        onCustomTickerChange={setCustomTickerInput}
        onToggleTicker={handleToggleTicker}
      />

      <main className="main-area">
        <TopBar
          tickers={effectiveParams.tickers}
          sectorMap={universeMeta?.sector_map}
          onJumpToStock={handleJumpToStock}
          onSelectTab={setActiveTab}
          onExportPdf={handleExportPdf}
          exportingPdf={exportingPdf}
          healthInfo={healthInfo}
        />

        <HeroBanner
          meta={overviewData?.meta}
          pulse={overviewData?.pulse}
          activeTab={activeTab}
          onSelectTab={setActiveTab}
        />

        {errorMsg && (
          <div className="glass-card" style={{ borderColor: "#f47280", color: "#fca5a5" }}>
            {errorMsg}
          </div>
        )}

        {activeTab === "home" && (
          <OverviewView data={overviewData} onSelectStock={handleJumpToStock} />
        )}

        {activeTab === "strategies" && (
          <StrategiesView
            overview={overviewData}
            factorsData={factorsData}
            loading={loadingMap.factors}
          />
        )}

        {activeTab === "portfolio" && (
          <PortfolioLabView
            data={portfolioData}
            loading={loadingMap.portfolio}
            labParams={labParams}
            onLabParamsChange={(patch) => setLabParams((p) => ({ ...p, ...patch }))}
            tickers={effectiveParams.tickers}
          />
        )}

        {activeTab === "risk" && (
          <RiskDerivativesView
            data={riskData}
            loading={loadingMap.risk}
            riskParams={riskParams}
            onRiskParamsChange={(patch) => setRiskParams((p) => ({ ...p, ...patch }))}
          />
        )}

        {activeTab === "stock_trade" && (
          <StockTradeView
            stockLabData={stockLabData}
            tradeDeskData={tradeDeskData}
            loadingStock={loadingMap.stock}
            loadingTrade={loadingMap.trade}
            selectedTicker={selectedTicker}
            onSelectTicker={setSelectedTicker}
            tradeParams={tradeParams}
            onTradeParamsChange={(patch) => setTradeParams((p) => ({ ...p, ...patch }))}
          />
        )}
      </main>
    </div>
  );
}
