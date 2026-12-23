from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.attribution import (
    compute_brinson_attribution,
    compute_newey_west_alpha_test,
    generate_inr_trade_blotter,
)
from src.backtester import (
    BacktestConfig,
    IndianTransactionCostModel,
    compare_strategies,
    run_backtest,
)
from src.black_litterman import (
    BlackLittermanConfig,
    InvestorView,
    compute_black_litterman,
    estimate_risk_aversion,
    generate_factor_views_from_snapshot,
)
from src.data_loader import (
    BENCHMARK_TICKER,
    DEFAULT_NSE_UNIVERSE,
    MULTI_ASSET_ETFS,
    SECTOR_MAP,
    SURVIVORSHIP_BIAS_NOTICE,
    MarketDataCache,
    audit_price_series,
    default_date_window,
    normalize_ticker,
)
from src.factor_engine import FactorWeights, compute_factor_ic_report
from src.factor_regression import (
    build_long_short_factor_returns,
    compute_fractional_kelly_allocation,
    run_multifactor_style_regression,
)
from src.hrp_allocator import compute_hrp_allocation, marchenko_pastur_pdf
from src.optimizer import (
    OptimizationConstraints,
    compute_efficient_frontier,
    optimize_max_sharpe,
    optimize_min_variance,
    optimize_risk_parity,
)
from src.options_hedging import (
    black_scholes_price_and_greeks,
    compute_option_chain_surface,
    simulate_options_hedge_overlay,
)
from src.pairs_trading import backtest_kalman_pair, scan_cointegrated_pairs
from src.pdf_report import generate_fund_factsheet_pdf
from src.rebalancer import (
    HoldingPosition,
    compute_tax_aware_rebalance_plan,
    optimize_turnover_penalized_portfolio,
)
from src.risk_analytics import (
    compute_diversification_metrics,
    compute_drawdown_metrics,
    compute_historical_stress_tests,
    compute_historical_var_cvar,
    compute_monte_carlo_var_cvar,
    compute_monthly_return_matrix,
    compute_parametric_var_cvar,
    compute_rolling_beta,
    compute_rolling_volatility,
)
from src.stochastic_analytics import analyze_stock_stochastics, analyze_universe_stochastics

ROOT_DIR = Path(__file__).resolve().parents[1]
DB_PATH = ROOT_DIR / "data" / "nse_market_cache.sqlite"
FRONTEND_DIST = ROOT_DIR / "frontend" / "dist"

STRATEGY_LABELS: dict[str, str] = {
    "multi_factor": "Multi-Factor Composite",
    "momentum": "12-1M Momentum",
    "low_volatility": "Low Volatility",
    "value": "Value (Earnings Yield)",
    "quality": "Quality (ROE)",
    "equal_weight": "Equal Weight Universe",
    "walk_forward_min_variance": "Walk-Forward Min Variance",
    "walk_forward_risk_parity": "Walk-Forward Risk Parity",
    "walk_forward_hrp": "Walk-Forward HRP (RMT)",
    "walk_forward_max_sharpe": "Walk-Forward Max Sharpe",
}

UNIVERSE_PRESETS: dict[str, list[str]] = {
    "Nifty Top 20 (Recommended)": list(DEFAULT_NSE_UNIVERSE[:20]),
    "Multi-Asset (Equity + Gold + Debt)": [*DEFAULT_NSE_UNIVERSE[:18], *MULTI_ASSET_ETFS],
    "Nifty Top 12 (Fast)": list(DEFAULT_NSE_UNIVERSE[:12]),
    "Full 30 NSE Leaders": list(DEFAULT_NSE_UNIVERSE),
    "Banks & IT Core (10)": [
        "HDFCBANK.NS",
        "ICICIBANK.NS",
        "SBIN.NS",
        "KOTAKBANK.NS",
        "AXISBANK.NS",
        "TCS.NS",
        "INFY.NS",
        "HCLTECH.NS",
        "WIPRO.NS",
        "TECHM.NS",
    ],
}

app = FastAPI(
    title="NSE QuantPulse Studio API",
    version="3.0.0",
    description="Full-stack FastAPI backend powering the React NSE QuantPulse Studio dashboard and REST endpoints.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _clean_float(val: Any) -> float | None:
    if val is None or pd.isna(val):
        return None
    f = float(val)
    return f if np.isfinite(f) else None


def _downsample_series(series: pd.Series, max_points: int = 260) -> list[dict[str, Any]]:
    clean = series.dropna()
    if clean.empty:
        return []
    step = max(1, len(clean) // max_points)
    sampled = clean.iloc[::step]
    if sampled.index[-1] != clean.index[-1]:
        sampled = pd.concat([sampled, clean.iloc[[-1]]])
    return [
        {"date": pd.Timestamp(idx).strftime("%Y-%m-%d"), "value": _clean_float(val)}
        for idx, val in sampled.items()
    ]


class DashboardParams(BaseModel):
    tickers: list[str] = Field(default_factory=lambda: list(DEFAULT_NSE_UNIVERSE[:20]), min_length=5)
    years: int = Field(default=7, ge=3, le=10)
    primary_strategy: str = Field(default="multi_factor")
    rebalance_frequency: str = Field(default="Q")
    top_n: int = Field(default=10, ge=3, le=30)
    weighting_method: str = Field(default="equal")
    max_weight: float = Field(default=0.15, ge=0.05, le=0.50)
    risk_free_rate: float = Field(default=0.065, ge=0.0, le=0.20)
    use_ledoit_wolf: bool = Field(default=True)
    target_volatility: float | None = Field(default=None)
    brokerage_bps: float = Field(default=3.0, ge=0.0, le=50.0)
    stt_bps: float = Field(default=10.0, ge=0.0, le=50.0)
    slippage_bps: float = Field(default=5.0, ge=0.0, le=50.0)
    horizon_days: int = Field(default=1, ge=1, le=21)
    n_simulations: int = Field(default=5000, ge=500, le=25000)
    student_t_df: float = Field(default=5.0, gt=2.0, le=30.0)


class PortfolioLabParams(DashboardParams):
    risk_aversion: float = Field(default=2.5, ge=1.0, le=6.0)
    tau: float = Field(default=0.05, ge=0.01, le=0.20)
    include_factor_views: bool = Field(default=True)
    abs_ticker: str | None = None
    abs_return: float = Field(default=0.20)
    abs_confidence: float = Field(default=0.65)
    rel_long: str | None = None
    rel_short: str | None = None
    rel_spread: float = Field(default=0.04)
    rel_confidence: float = Field(default=0.70)
    linkage_method: str = Field(default="ward")
    use_rmt: bool = Field(default=True)


class RiskDerivativesParams(DashboardParams):
    portfolio_choice: str = Field(default="Latest Factor Strategy")
    put_otm_pct: float = Field(default=0.05, ge=0.02, le=0.15)
    iv_premium: float = Field(default=1.10, ge=1.0, le=1.5)
    pair_index: int = Field(default=0, ge=0, le=20)
    entry_z: float = Field(default=2.0, ge=1.0, le=3.5)
    exit_z: float = Field(default=0.5, ge=0.1, le=1.5)


class StockLabParams(DashboardParams):
    selected_ticker: str | None = None


class TradeDeskHolding(BaseModel):
    ticker: str
    quantity: int = Field(ge=0)
    avg_buy_price: float = Field(gt=0.0)
    holding_days: int = Field(ge=0)


class TradeDeskParams(DashboardParams):
    capital_inr: float = Field(default=1_000_000.0, gt=0.0)
    attribution_days: int = Field(default=252, ge=30, le=1000)
    portfolio_choice: str = Field(default="Latest Factor Strategy")
    cash_infusion: float = Field(default=200_000.0, ge=0.0)
    turnover_penalty: float = Field(default=0.02, ge=0.0, le=0.25)
    current_holdings: list[TradeDeskHolding] = Field(default_factory=list)


class BacktestRequest(BaseModel):
    tickers: list[str] = Field(default_factory=lambda: list(DEFAULT_NSE_UNIVERSE[:15]), min_length=5)
    strategy: str = Field(default="multi_factor")
    rebalance_frequency: str = Field(default="Q")
    top_n: int = Field(default=8, ge=2, le=30)
    years: int = Field(default=5, ge=2, le=10)
    risk_free_rate: float = Field(default=0.065, ge=0.0, le=0.20)
    target_volatility: float | None = Field(default=None)


class OptimizeRequest(BaseModel):
    tickers: list[str] = Field(default_factory=lambda: list(DEFAULT_NSE_UNIVERSE[:12]), min_length=3)
    method: str = Field(default="max_sharpe")
    max_weight: float = Field(default=0.20, gt=0.05, le=1.0)
    risk_free_rate: float = Field(default=0.065, ge=0.0, le=0.20)
    years: int = Field(default=5, ge=1, le=10)


class ViewItem(BaseModel):
    long_asset: str
    expected_return: float
    confidence: float = Field(default=0.65, gt=0.01, lt=0.999)
    short_asset: str | None = None


class BlackLittermanRequest(BaseModel):
    tickers: list[str] = Field(default_factory=lambda: list(DEFAULT_NSE_UNIVERSE[:10]), min_length=3)
    views: list[ViewItem] = Field(default_factory=list)
    risk_aversion: float = Field(default=2.5, gt=0.1, le=10.0)
    tau: float = Field(default=0.05, gt=0.001, le=0.5)
    max_weight: float = Field(default=0.20, gt=0.05, le=1.0)
    years: int = Field(default=5, ge=1, le=10)


class VaRRequest(BaseModel):
    tickers: list[str] = Field(default_factory=lambda: list(DEFAULT_NSE_UNIVERSE[:10]), min_length=2)
    weights: list[float] | None = None
    horizon_days: int = Field(default=1, ge=1, le=21)
    n_simulations: int = Field(default=5000, ge=500, le=50000)
    distribution: str = Field(default="student_t")
    degrees_of_freedom: float = Field(default=5.0, gt=2.0, le=50.0)
    years: int = Field(default=5, ge=1, le=10)


class OptionGreeksRequest(BaseModel):
    spot: float = Field(..., gt=0.0)
    strike: float = Field(..., gt=0.0)
    time_to_expiry_years: float = Field(..., gt=0.0)
    risk_free_rate: float = Field(default=0.065)
    volatility: float = Field(..., gt=0.0)
    option_type: str = Field(default="put")


def _load_dataset(tickers: list[str], years: int) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, MarketDataCache]:
    cache = MarketDataCache(db_path=DB_PATH)
    start_date, end_date = default_date_window(years=years)
    norm_tickers = list(dict.fromkeys(normalize_ticker(t) for t in tickers))
    query_syms = [*norm_tickers, BENCHMARK_TICKER]
    df = cache.load_cached_close_prices(query_syms, start_date, end_date)
    missing = [t for t in norm_tickers if t not in df.columns]
    if missing:
        try:
            df = cache.fetch_and_cache_prices(query_syms, start_date, end_date)
        except Exception:
            pass
    if df.empty:
        raise HTTPException(status_code=404, detail="No market data found in cache or upstream feed.")
    bench = df[BENCHMARK_TICKER].dropna() if BENCHMARK_TICKER in df.columns else pd.Series(dtype=float)
    valid_cols = [t for t in norm_tickers if t in df.columns]
    if len(valid_cols) < 5:
        raise HTTPException(status_code=400, detail="At least 5 valid NSE tickers are required.")
    stocks = df[valid_cols].dropna(how="all")
    fund = cache.load_cached_fundamentals(valid_cols)
    return stocks, bench, fund, cache


def _build_backtest_config(params: DashboardParams, n_assets: int) -> BacktestConfig:
    cost_model = IndianTransactionCostModel(
        brokerage_bps=params.brokerage_bps,
        stt_bps=params.stt_bps,
        slippage_bps=params.slippage_bps,
    )
    return BacktestConfig(
        strategy=params.primary_strategy,
        rebalance_frequency=params.rebalance_frequency,
        top_n=min(params.top_n, n_assets),
        weighting_method=params.weighting_method,
        max_weight=params.max_weight,
        risk_free_rate=params.risk_free_rate,
        cost_model=cost_model,
        factor_weights=FactorWeights(),
        target_volatility=params.target_volatility,
    )


def _load_prices_or_404(tickers: list[str], years: int, include_benchmark: bool = False):
    cache = MarketDataCache(db_path=DB_PATH)
    start_date, end_date = default_date_window(years=years)
    norm_tickers = [normalize_ticker(t) for t in tickers]
    query_syms = [*norm_tickers, BENCHMARK_TICKER] if include_benchmark else norm_tickers
    df = cache.load_cached_close_prices(query_syms, start_date, end_date)
    if df.empty:
        raise HTTPException(status_code=404, detail="No cached market data available for requested tickers.")
    return df, norm_tickers, cache


@app.get("/health")
def health_check() -> dict[str, object]:
    cache = MarketDataCache(db_path=DB_PATH)
    status = cache.cache_status()
    return {
        "status": "ok",
        "cached_tickers": int(status.shape[0]),
        "service": "NSE QuantPulse Studio",
    }


@app.get("/api/v1/universe")
def get_universe() -> dict[str, object]:
    return {
        "benchmark": BENCHMARK_TICKER,
        "nse_equities": list(DEFAULT_NSE_UNIVERSE),
        "multi_asset_etfs": list(MULTI_ASSET_ETFS),
        "presets": UNIVERSE_PRESETS,
        "strategy_labels": STRATEGY_LABELS,
        "sector_map": SECTOR_MAP,
    }


@app.post("/api/v1/dashboard/overview")
def dashboard_overview(params: DashboardParams) -> dict[str, Any]:
    stocks, bench, fund, _ = _load_dataset(params.tickers, params.years)
    base_cfg = _build_backtest_config(params, stocks.shape[1])
    results = compare_strategies(
        prices=stocks,
        benchmark_prices=bench if not bench.empty else None,
        fundamentals=fund if not fund.empty else None,
        base_config=base_cfg,
    )
    primary = results[params.primary_strategy]
    ns = primary.net_summary
    gs = primary.gross_summary
    bs = primary.benchmark_summary

    asset_returns = stocks.pct_change(fill_method=None).dropna(how="any")
    latest_w = primary.weights_history.iloc[-1].reindex(asset_returns.columns).fillna(0.0)
    mc_g = compute_monte_carlo_var_cvar(asset_returns, latest_w, horizon_days=params.horizon_days, n_simulations=params.n_simulations, seed=42, distribution="gaussian")
    mc_t = compute_monte_carlo_var_cvar(asset_returns, latest_w, horizon_days=params.horizon_days, n_simulations=params.n_simulations, seed=42, distribution="student_t", degrees_of_freedom=params.student_t_df)
    hac = (
        compute_newey_west_alpha_test(primary.net_returns, primary.benchmark_returns, risk_free_rate=params.risk_free_rate)
        if primary.benchmark_returns is not None
        else None
    )

    ret_1y = ((stocks.iloc[-1] / stocks.iloc[-253]) - 1.0).dropna() if stocks.shape[0] > 252 else pd.Series(dtype=float)
    top_ticker = str(ret_1y.idxmax()) if not ret_1y.empty else str(stocks.columns[0])
    top_ret = _clean_float(ret_1y.loc[top_ticker]) if top_ticker in ret_1y.index else 0.0

    vol_1y = (stocks.pct_change(fill_method=None).iloc[-252:].std(ddof=1) * np.sqrt(252.0)).dropna()
    calm_ticker = str(vol_1y.idxmin()) if not vol_1y.empty else str(stocks.columns[0])
    calm_vol = _clean_float(vol_1y.loc[calm_ticker]) if calm_ticker in vol_1y.index else 0.0

    best_key = max(results.keys(), key=lambda k: results[k].net_summary.sharpe_ratio)
    best_res = results[best_key]
    bench_1y = _clean_float(bench.iloc[-1] / bench.iloc[-253] - 1.0) if bench.shape[0] > 252 else None

    pulse = [
        {
            "id": "leader",
            "tag": "TOP 1Y NSE LEADER",
            "badge": f"{(top_ret or 0.0) * 100.0:+.2f}%",
            "tone": "pos" if (top_ret or 0.0) >= 0.0 else "neg",
            "title": top_ticker.replace(".NS", ""),
            "value": f"₹{float(stocks[top_ticker].iloc[-1]):,.2f}",
            "sub": f"Sector: {SECTOR_MAP.get(top_ticker, 'NSE Equity')}",
        },
        {
            "id": "defensive",
            "tag": "MOST DEFENSIVE (1Y VOL)",
            "badge": f"{(calm_vol or 0.0) * 100.0:.1f}% Vol",
            "tone": "neutral",
            "title": calm_ticker.replace(".NS", ""),
            "value": f"₹{float(stocks[calm_ticker].iloc[-1]):,.2f}",
            "sub": f"Sector: {SECTOR_MAP.get(calm_ticker, 'NSE Equity')}",
        },
        {
            "id": "best_sharpe",
            "tag": "HIGHEST RISK-ADJUSTED",
            "badge": f"Sharpe {best_res.net_summary.sharpe_ratio:.2f}",
            "tone": "pos",
            "title": STRATEGY_LABELS.get(best_key, best_key),
            "value": f"{best_res.net_summary.cagr * 100.0:.2f}% CAGR",
            "sub": f"Max DD: {best_res.net_summary.max_drawdown * 100.0:.1f}% (Net of costs)",
        },
        {
            "id": "benchmark",
            "tag": "BENCHMARK INDEX",
            "badge": f"{(bench_1y or 0.0) * 100.0:+.2f}% (1Y)" if bench_1y is not None else "Live",
            "tone": "pos" if (bench_1y or 0.0) >= 0.0 else "neg",
            "title": "Nifty 50 (^NSEI)",
            "value": f"{float(bench.iloc[-1]):,.1f}" if not bench.empty else "N/A",
            "sub": "Indian large-cap market baseline",
        },
    ]

    eq_df = pd.DataFrame({"strategy": primary.net_equity_curve, "gross": primary.gross_equity_curve})
    if primary.benchmark_equity_curve is not None:
        eq_df["benchmark"] = primary.benchmark_equity_curve
    for k, r in results.items():
        eq_df[k] = r.net_equity_curve
    step = max(1, len(eq_df) // 220)
    eq_sampled = eq_df.iloc[::step]
    if eq_sampled.index[-1] != eq_df.index[-1]:
        eq_sampled = pd.concat([eq_sampled, eq_df.iloc[[-1]]])
    cumulative_series = []
    for idx, row in eq_sampled.iterrows():
        item: dict[str, Any] = {"date": pd.Timestamp(idx).strftime("%Y-%m-%d")}
        for col in eq_sampled.columns:
            item[col] = _clean_float(row[col])
        cumulative_series.append(item)

    dd_p = compute_drawdown_metrics(primary.net_returns).underwater_series
    dd_b = compute_drawdown_metrics(primary.benchmark_returns).underwater_series if primary.benchmark_returns is not None else None
    dd_frame = pd.DataFrame({"strategy": dd_p * 100.0})
    if dd_b is not None:
        dd_frame["benchmark"] = dd_b * 100.0
    dd_sampled = dd_frame.iloc[::step]
    drawdown_series = [
        {
            "date": pd.Timestamp(idx).strftime("%Y-%m-%d"),
            "strategy": _clean_float(row["strategy"]),
            "benchmark": _clean_float(row["benchmark"]) if "benchmark" in row else None,
        }
        for idx, row in dd_sampled.iterrows()
    ]

    ann_s = (1.0 + primary.net_returns).groupby(primary.net_returns.index.year).prod() - 1.0
    ann_b = (
        (1.0 + primary.benchmark_returns).groupby(primary.benchmark_returns.index.year).prod() - 1.0
        if primary.benchmark_returns is not None
        else pd.Series(dtype=float)
    )
    calendar_returns = [
        {
            "year": str(yr),
            "strategy": _clean_float(val * 100.0),
            "benchmark": _clean_float(ann_b.get(yr, np.nan) * 100.0),
        }
        for yr, val in ann_s.items()
    ]

    monthly_mat = compute_monthly_return_matrix(primary.net_returns)
    monthly_rows = []
    if not monthly_mat.empty:
        for yr, row in monthly_mat.iterrows():
            entry: dict[str, Any] = {"year": str(yr)}
            for col in monthly_mat.columns:
                entry[str(col)] = _clean_float(row[col] * 100.0) if pd.notna(row[col]) else None
            monthly_rows.append(entry)

    risk_return_points = []
    scorecard = []
    for k, res in results.items():
        s_net = res.net_summary
        s_gross = res.gross_summary
        ann_to = float(res.turnover_series.sum() / max(len(res.net_returns) / 252.0, 1e-6))
        risk_return_points.append(
            {
                "key": k,
                "name": STRATEGY_LABELS.get(k, k),
                "volatility": round(s_net.annualized_volatility * 100.0, 2),
                "return": round(s_net.cagr * 100.0, 2),
                "sharpe": round(s_net.sharpe_ratio, 2),
                "is_primary": k == params.primary_strategy,
            }
        )
        scorecard.append(
            {
                "strategy": STRATEGY_LABELS.get(k, k),
                "net_cagr": _clean_float(s_net.cagr),
                "gross_cagr": _clean_float(s_gross.cagr),
                "cost_drag": _clean_float(s_gross.cagr - s_net.cagr),
                "volatility": _clean_float(s_net.annualized_volatility),
                "sharpe": _clean_float(s_net.sharpe_ratio),
                "sortino": _clean_float(s_net.sortino_ratio),
                "calmar": _clean_float(s_net.calmar_ratio),
                "max_drawdown": _clean_float(s_net.max_drawdown),
                "beta": _clean_float(s_net.beta),
                "info_ratio": _clean_float(s_net.information_ratio),
                "turnover": _clean_float(ann_to),
            }
        )
    if bs is not None:
        risk_return_points.append(
            {
                "key": "nifty_50",
                "name": "Nifty 50 (^NSEI)",
                "volatility": round(bs.annualized_volatility * 100.0, 2),
                "return": round(bs.cagr * 100.0, 2),
                "sharpe": round(bs.sharpe_ratio, 2),
                "is_benchmark": True,
            }
        )
        scorecard.append(
            {
                "strategy": "Nifty 50 (^NSEI)",
                "net_cagr": _clean_float(bs.cagr),
                "gross_cagr": _clean_float(bs.cagr),
                "cost_drag": 0.0,
                "volatility": _clean_float(bs.annualized_volatility),
                "sharpe": _clean_float(bs.sharpe_ratio),
                "sortino": _clean_float(bs.sortino_ratio),
                "calmar": _clean_float(bs.calmar_ratio),
                "max_drawdown": _clean_float(bs.max_drawdown),
                "beta": 1.0,
                "info_ratio": 0.0,
                "turnover": 0.0,
            }
        )

    watch_tickers = list(latest_w[latest_w > 1e-4].sort_values(ascending=False).index[:10])
    if not watch_tickers:
        watch_tickers = list(stocks.columns[:8])
    watchlist = []
    for sym in watch_tickers:
        s_clean = stocks[sym].dropna()
        if s_clean.empty:
            continue
        ltp = float(s_clean.iloc[-1])
        r1y = _clean_float(ltp / float(s_clean.iloc[-253]) - 1.0) if s_clean.shape[0] > 252 else None
        recent_w = s_clean.iloc[-min(252, s_clean.shape[0]) :]
        watchlist.append(
            {
                "ticker": str(sym),
                "symbol": str(sym).replace(".NS", ""),
                "sector": SECTOR_MAP.get(str(sym), "NSE Equity"),
                "price": round(ltp, 2),
                "return_1y": r1y,
                "low_52w": round(float(recent_w.min()), 2),
                "high_52w": round(float(recent_w.max()), 2),
                "weight": _clean_float(latest_w.get(sym, 0.0)),
            }
        )

    factor_snapshot_rows = []
    if primary.latest_factor_snapshot is not None:
        z_df = primary.latest_factor_snapshot.z_scores
        comp_s = primary.latest_factor_snapshot.composite_score
        for sym in z_df.index:
            factor_snapshot_rows.append(
                {
                    "symbol": str(sym).replace(".NS", ""),
                    "ticker": str(sym),
                    "sector": SECTOR_MAP.get(str(sym), "Other"),
                    "momentum": _clean_float(z_df.loc[sym, "momentum"]),
                    "low_volatility": _clean_float(z_df.loc[sym, "low_volatility"]),
                    "value": _clean_float(z_df.loc[sym, "value"]),
                    "quality": _clean_float(z_df.loc[sym, "quality"]),
                    "composite": _clean_float(comp_s.get(sym)),
                    "active_weight": _clean_float(latest_w.get(sym, 0.0)),
                }
            )
        factor_snapshot_rows.sort(key=lambda r: r["active_weight"] or 0.0, reverse=True)

    return {
        "meta": {
            "n_assets": int(stocks.shape[1]),
            "start_date": stocks.index.min().strftime("%b %Y"),
            "end_date": stocks.index.max().strftime("%b %Y"),
            "active_days": int(len(primary.net_returns)),
            "rebalances": len(primary.rebalance_dates),
            "rebalance_label": "Quarterly" if params.rebalance_frequency.upper() == "Q" else "Monthly",
            "primary_strategy_key": params.primary_strategy,
            "primary_strategy_name": STRATEGY_LABELS.get(params.primary_strategy, params.primary_strategy),
            "primary_cagr": _clean_float(ns.cagr),
            "nifty_cagr": _clean_float(bs.cagr) if bs is not None else None,
        },
        "pulse": pulse,
        "kpis": {
            "net_cagr": _clean_float(ns.cagr),
            "gross_cagr": _clean_float(gs.cagr),
            "cagr_vs_nifty": _clean_float(ns.cagr - bs.cagr) if bs is not None else None,
            "sharpe": _clean_float(ns.sharpe_ratio),
            "sharpe_vs_nifty": _clean_float(ns.sharpe_ratio - bs.sharpe_ratio) if bs is not None else None,
            "sortino": _clean_float(ns.sortino_ratio),
            "max_drawdown": _clean_float(ns.max_drawdown),
            "volatility": _clean_float(ns.annualized_volatility),
            "beta": _clean_float(ns.beta),
            "student_t_cvar_99": _clean_float(mc_t.cvar_99),
            "gaussian_cvar_99": _clean_float(mc_g.cvar_99),
            "cvar_tail_gap_pp": _clean_float((mc_t.cvar_99 - mc_g.cvar_99) * 100.0),
            "hac_alpha": _clean_float(hac.annualized_alpha) if hac is not None else None,
            "hac_t_stat": _clean_float(hac.hac_t_stat) if hac is not None else None,
            "hac_p_value": _clean_float(hac.p_value) if hac is not None else None,
        },
        "cumulative_series": cumulative_series,
        "risk_return_points": risk_return_points,
        "drawdown_series": drawdown_series,
        "calendar_returns": calendar_returns,
        "monthly_returns": monthly_rows,
        "scorecard": scorecard,
        "watchlist": watchlist,
        "factor_snapshot": factor_snapshot_rows,
    }


@app.post("/api/v1/dashboard/factors")
def dashboard_factors(params: DashboardParams) -> dict[str, Any]:
    stocks, bench, fund, _ = _load_dataset(params.tickers, params.years)
    base_cfg = _build_backtest_config(params, stocks.shape[1])
    primary = run_backtest(stocks, benchmark_prices=bench if not bench.empty else None, fundamentals=fund if not fund.empty else None, config=base_cfg)

    reg_data: dict[str, Any] | None = None
    if not bench.empty and stocks.shape[0] > 300:
        f_rets = build_long_short_factor_returns(stocks, bench, fund if not fund.empty else None, params.risk_free_rate)
        reg = run_multifactor_style_regression(primary.net_returns, f_rets, risk_free_rate=params.risk_free_rate)
        roll_rows = []
        if not reg.rolling_betas.empty:
            for dt, row in reg.rolling_betas.iterrows():
                r_item: dict[str, Any] = {"date": pd.Timestamp(dt).strftime("%Y-%m-%d")}
                for col in reg.rolling_betas.columns:
                    r_item[str(col)] = _clean_float(row[col])
                roll_rows.append(r_item)
        reg_data = {
            "annualized_alpha": _clean_float(reg.annualized_alpha),
            "alpha_hac_t_stat": _clean_float(reg.alpha_hac_t_stat),
            "alpha_p_value": _clean_float(reg.alpha_p_value),
            "r_squared": _clean_float(reg.r_squared),
            "adjusted_r_squared": _clean_float(reg.adjusted_r_squared),
            "observations": reg.observations,
            "loadings": reg.factor_loadings.to_dict(orient="records"),
            "rolling_betas": roll_rows,
        }

    asset_returns = stocks.pct_change(fill_method=None).dropna(how="any")
    kelly = compute_fractional_kelly_allocation(asset_returns, kelly_fraction=0.50, risk_free_rate=params.risk_free_rate, max_weight=params.max_weight)
    kelly_weights = [
        {"symbol": str(k).replace(".NS", ""), "weight": _clean_float(v)}
        for k, v in kelly.weights.sort_values(ascending=False).items()
        if float(v) > 1e-4
    ]

    ic_data: dict[str, Any] = {}
    for horizon in (21, 63):
        if stocks.shape[0] > 252 + horizon + 2:
            rep = compute_factor_ic_report(stocks, fund if not fund.empty else None, forward_days=horizon, step_days=21, lookback_days=252)
            cum_ic = rep.ic_timeseries.fillna(0.0).cumsum()
            cum_rows = []
            for dt, row in cum_ic.iterrows():
                entry: dict[str, Any] = {"date": pd.Timestamp(dt).strftime("%Y-%m-%d")}
                for col in cum_ic.columns:
                    entry[str(col)] = _clean_float(row[col])
                cum_rows.append(entry)
            ic_data[str(horizon)] = {
                "summary": [
                    {
                        "factor": str(r["Factor"]),
                        "mean_ic": _clean_float(r["Mean Rank IC"]),
                        "ic_std": _clean_float(r["IC Std"]),
                        "icir": _clean_float(r["ICIR"]),
                        "positive_pct": _clean_float(r["Positive IC %"]),
                        "observations": int(r["Observations"]),
                    }
                    for _, r in rep.summary.iterrows()
                ],
                "cumulative": cum_rows,
            }

    return {
        "style_regression": reg_data,
        "kelly": {
            "expected_return": _clean_float(kelly.expected_return),
            "volatility": _clean_float(kelly.volatility),
            "sharpe_ratio": _clean_float(kelly.sharpe_ratio),
            "geometric_growth_rate": _clean_float(kelly.geometric_growth_rate),
            "gross_leverage": _clean_float(kelly.gross_leverage),
            "comparison": kelly.comparison_table.to_dict(orient="records"),
            "weights": kelly_weights,
        },
        "rank_ic": ic_data,
    }


@app.post("/api/v1/dashboard/portfolio")
def dashboard_portfolio(params: PortfolioLabParams) -> dict[str, Any]:
    stocks, bench, fund, _ = _load_dataset(params.tickers, params.years)
    returns = stocks.pct_change(fill_method=None).dropna(how="any")
    n_assets = returns.shape[1]
    effective_cap = max(params.max_weight, 1.0 / max(n_assets, 1) + 0.01)

    opt_cfg = OptimizationConstraints(
        min_weight=0.0,
        max_weight=min(1.0, effective_cap),
        risk_free_rate=params.risk_free_rate,
        covariance_shrinkage=None if params.use_ledoit_wolf else 0.0,
    )
    ef = compute_efficient_frontier(returns=returns, constraints=opt_cfg, n_points=28)

    def pack_opt(opt_res) -> dict[str, Any]:
        div = compute_diversification_metrics(returns, opt_res.weights)
        rc_sum = max(float(opt_res.risk_contributions.sum()), 1e-12)
        sec_s = pd.Series({t: SECTOR_MAP.get(t, "Other") for t in opt_res.weights.index})
        sec_w = opt_res.weights.groupby(sec_s).sum()
        return {
            "strategy": opt_res.strategy,
            "expected_return": _clean_float(opt_res.expected_return),
            "volatility": _clean_float(opt_res.volatility),
            "sharpe_ratio": _clean_float(opt_res.sharpe_ratio),
            "diversification_ratio": _clean_float(div["diversification_ratio"]),
            "volatility_reduction": _clean_float(div["volatility_reduction"]),
            "weights": [
                {
                    "ticker": str(t),
                    "symbol": str(t).replace(".NS", ""),
                    "sector": SECTOR_MAP.get(str(t), "Other"),
                    "weight": _clean_float(opt_res.weights[t]),
                    "risk_contribution": _clean_float(opt_res.risk_contributions[t] / rc_sum),
                }
                for t in opt_res.weights.sort_values(ascending=False).index
                if float(opt_res.weights[t]) > 1e-4
            ],
            "sectors": [
                {"sector": str(k), "weight": _clean_float(v)}
                for k, v in sec_w[sec_w > 1e-4].sort_values(ascending=False).items()
            ],
        }

    hrp_res = compute_hrp_allocation(
        returns=returns,
        risk_free_rate=params.risk_free_rate,
        min_weight=0.0,
        max_weight=min(1.0, effective_cap),
        linkage_method=params.linkage_method,
        use_rmt_denoising=params.use_rmt,
    )

    views: list[InvestorView] = []
    if params.include_factor_views:
        base_cfg = _build_backtest_config(params, stocks.shape[1])
        bt_tmp = run_backtest(stocks, benchmark_prices=bench if not bench.empty else None, fundamentals=fund if not fund.empty else None, config=base_cfg)
        if bt_tmp.latest_factor_snapshot is not None:
            views.extend(generate_factor_views_from_snapshot(bt_tmp.latest_factor_snapshot, n_pairs=3))
    if params.abs_ticker:
        views.append(
            InvestorView(
                long_asset=normalize_ticker(params.abs_ticker),
                expected_return=params.abs_return,
                confidence=params.abs_confidence,
                label=f"Absolute: {params.abs_ticker.replace('.NS', '')} = {params.abs_return:.0%}",
            )
        )
    if params.rel_long and params.rel_short and params.rel_long != params.rel_short:
        views.append(
            InvestorView(
                long_asset=normalize_ticker(params.rel_long),
                short_asset=normalize_ticker(params.rel_short),
                expected_return=params.rel_spread,
                confidence=params.rel_confidence,
                label=f"Relative: {params.rel_long.replace('.NS', '')} > {params.rel_short.replace('.NS', '')} +{params.rel_spread:.0%}",
            )
        )

    bl_res = compute_black_litterman(
        returns=returns,
        views=views,
        config=BlackLittermanConfig(
            risk_aversion=params.risk_aversion,
            tau=params.tau,
            risk_free_rate=params.risk_free_rate,
            min_weight=0.0,
            max_weight=min(1.0, effective_cap),
            covariance_shrinkage=None if params.use_ledoit_wolf else 0.0,
        ),
    )

    wf_cfg = _build_backtest_config(params, stocks.shape[1])
    wf_results = compare_strategies(
        prices=stocks,
        benchmark_prices=bench if not bench.empty else None,
        strategies=("walk_forward_min_variance", "walk_forward_risk_parity", "walk_forward_hrp", "walk_forward_max_sharpe", "equal_weight"),
        base_config=wf_cfg,
    )
    wf_df = pd.DataFrame({k: r.net_equity_curve for k, r in wf_results.items()})
    if wf_results["equal_weight"].benchmark_equity_curve is not None:
        wf_df["nifty_50"] = wf_results["equal_weight"].benchmark_equity_curve
    wf_step = max(1, len(wf_df) // 180)
    wf_sampled = wf_df.iloc[::wf_step]
    wf_curves = [
        {"date": pd.Timestamp(idx).strftime("%Y-%m-%d"), **{c: _clean_float(row[c]) for c in wf_sampled.columns}}
        for idx, row in wf_sampled.iterrows()
    ]
    wf_scorecard = [
        {
            "strategy": STRATEGY_LABELS.get(k, k),
            "net_cagr": _clean_float(r.net_summary.cagr),
            "volatility": _clean_float(r.net_summary.annualized_volatility),
            "sharpe": _clean_float(r.net_summary.sharpe_ratio),
            "max_drawdown": _clean_float(r.net_summary.max_drawdown),
        }
        for k, r in wf_results.items()
    ]

    rmt_payload = None
    if hrp_res.rmt_result is not None:
        rmt = hrp_res.rmt_result
        grid = np.linspace(max(rmt.lambda_minus * 0.8, 0.01), max(rmt.lambda_plus * 1.35, 2.0), 60)
        mp_pdf = marchenko_pastur_pdf(grid, rmt.aspect_ratio_q)
        rmt_payload = {
            "n_signal_factors": rmt.n_signal_factors,
            "total_assets": int(returns.shape[1]),
            "lambda_plus": _clean_float(rmt.lambda_plus),
            "aspect_ratio_q": _clean_float(rmt.aspect_ratio_q),
            "variance_explained": _clean_float(rmt.variance_explained_by_signal),
            "eigenvalues": [
                {
                    "rank": idx + 1,
                    "raw": _clean_float(rmt.raw_eigenvalues[idx]),
                    "denoised": _clean_float(rmt.denoised_eigenvalues[idx]),
                }
                for idx in range(len(rmt.raw_eigenvalues))
            ],
            "mp_curve": [
                {"x": _clean_float(grid[i]), "pdf": _clean_float(mp_pdf[i])}
                for i in range(len(grid))
            ],
        }

    return {
        "shrinkage_intensity": _clean_float(ef.shrinkage_intensity),
        "frontier": [
            {
                "volatility": round(float(r["volatility"]) * 100.0, 2),
                "expected_return": round(float(r["expected_return"]) * 100.0, 2),
                "sharpe": round(float(r["sharpe_ratio"]), 2),
            }
            for _, r in ef.frontier_points.iterrows()
        ],
        "assets": [
            {
                "symbol": str(r["ticker"]).replace(".NS", ""),
                "volatility": round(float(r["volatility"]) * 100.0, 2),
                "expected_return": round(float(r["expected_return"]) * 100.0, 2),
            }
            for _, r in ef.asset_metrics.iterrows()
        ],
        "portfolios": {
            "max_sharpe": pack_opt(ef.max_sharpe),
            "min_variance": pack_opt(ef.min_variance),
            "risk_parity": pack_opt(ef.risk_parity),
            "equal_weight": pack_opt(ef.equal_weight),
            "hrp": pack_opt(hrp_res.portfolio),
            "black_litterman": pack_opt(bl_res.optimized_portfolio),
        },
        "black_litterman": {
            "views_applied": [
                {
                    "label": v.label or f"{v.long_asset} vs {v.short_asset or 'Absolute'}",
                    "type": "Relative" if v.is_relative else "Absolute",
                    "expected_return": _clean_float(v.expected_return),
                    "confidence": _clean_float(v.confidence),
                }
                for v in bl_res.views_applied
            ],
            "comparison": [
                {
                    "symbol": str(r["Ticker"]).replace(".NS", ""),
                    "historical_mean": _clean_float(r["Historical Mean"]),
                    "prior_return": _clean_float(r["Implied Prior Return"]),
                    "posterior_return": _clean_float(r["BL Posterior Return"]),
                    "return_shift": _clean_float(r["Return Shift"]),
                    "prior_weight": _clean_float(r["Prior Weight"]),
                    "bl_weight": _clean_float(r["BL Weight"]),
                    "active_tilt": _clean_float(r["Active Tilt"]),
                }
                for _, r in bl_res.return_comparison.sort_values("BL Weight", ascending=False).iterrows()
            ],
        },
        "rmt": rmt_payload,
        "walk_forward": {"curves": wf_curves, "scorecard": wf_scorecard},
    }


@app.post("/api/v1/dashboard/risk-derivatives")
def dashboard_risk_derivatives(params: RiskDerivativesParams) -> dict[str, Any]:
    stocks, bench, fund, _ = _load_dataset(params.tickers, params.years)
    base_cfg = _build_backtest_config(params, stocks.shape[1])
    primary = run_backtest(stocks, benchmark_prices=bench if not bench.empty else None, fundamentals=fund if not fund.empty else None, config=base_cfg)
    asset_returns = stocks.pct_change(fill_method=None).dropna(how="any")
    effective_cap = max(params.max_weight, 1.0 / max(asset_returns.shape[1], 1) + 0.01)

    choice = params.portfolio_choice
    if choice == "Maximum Sharpe":
        w = optimize_max_sharpe(asset_returns, OptimizationConstraints(max_weight=min(1.0, effective_cap), risk_free_rate=params.risk_free_rate)).weights
        port_returns = pd.Series(asset_returns.to_numpy(dtype=float) @ w.to_numpy(dtype=float), index=asset_returns.index)
    elif choice == "Minimum Variance":
        w = optimize_min_variance(asset_returns, OptimizationConstraints(max_weight=min(1.0, effective_cap), risk_free_rate=params.risk_free_rate)).weights
        port_returns = pd.Series(asset_returns.to_numpy(dtype=float) @ w.to_numpy(dtype=float), index=asset_returns.index)
    elif choice == "Risk Parity":
        w = optimize_risk_parity(asset_returns, OptimizationConstraints(max_weight=min(1.0, effective_cap), risk_free_rate=params.risk_free_rate)).weights
        port_returns = pd.Series(asset_returns.to_numpy(dtype=float) @ w.to_numpy(dtype=float), index=asset_returns.index)
    elif choice == "Hierarchical Risk Parity":
        w = compute_hrp_allocation(asset_returns, risk_free_rate=params.risk_free_rate, max_weight=min(1.0, effective_cap)).portfolio.weights
        port_returns = pd.Series(asset_returns.to_numpy(dtype=float) @ w.to_numpy(dtype=float), index=asset_returns.index)
    else:
        w = primary.weights_history.iloc[-1].reindex(asset_returns.columns).fillna(0.0)
        port_returns = primary.net_returns

    h95 = compute_historical_var_cvar(port_returns, 0.95, params.horizon_days)
    h99 = compute_historical_var_cvar(port_returns, 0.99, params.horizon_days)
    p95 = compute_parametric_var_cvar(port_returns, 0.95, params.horizon_days)
    p99 = compute_parametric_var_cvar(port_returns, 0.99, params.horizon_days)
    mc_g = compute_monte_carlo_var_cvar(asset_returns, w, params.horizon_days, params.n_simulations, seed=42, distribution="gaussian")
    mc_t = compute_monte_carlo_var_cvar(asset_returns, w, params.horizon_days, params.n_simulations, seed=42, distribution="student_t", degrees_of_freedom=params.student_t_df)

    lo = float(np.percentile(mc_t.simulated_returns * 100.0, 0.5))
    hi = float(np.percentile(mc_t.simulated_returns * 100.0, 99.5))
    edges = np.linspace(lo, hi, 42)
    g_counts, _ = np.histogram(mc_g.simulated_returns * 100.0, bins=edges)
    t_counts, _ = np.histogram(mc_t.simulated_returns * 100.0, bins=edges)
    hist_bins = [
        {
            "bin": round(float(0.5 * (edges[i] + edges[i + 1])), 2),
            "gaussian": int(g_counts[i]),
            "student_t": int(t_counts[i]),
        }
        for i in range(len(g_counts))
    ]

    bench_ret = bench.pct_change(fill_method=None).dropna() if not bench.empty else None
    stress_list = compute_historical_stress_tests(port_returns, benchmark_returns=bench_ret)
    stress_rows = [
        {
            "regime": s.regime,
            "window": f"{s.start_date} → {s.end_date}",
            "days": s.trading_days,
            "portfolio_return": _clean_float(s.portfolio_return),
            "benchmark_return": _clean_float(s.benchmark_return),
            "relative_edge": _clean_float(s.relative_outperformance),
            "max_drawdown": _clean_float(s.portfolio_max_drawdown),
        }
        for s in stress_list
    ]

    rolling_beta = _downsample_series(compute_rolling_beta(port_returns, bench_ret, window=126), 160) if bench_ret is not None else []
    rolling_vol = _downsample_series(compute_rolling_volatility(port_returns, window=63) * 100.0, 160)

    candidates = scan_cointegrated_pairs(stocks, same_sector_only=True)
    pair_rows = [
        {
            "index": idx,
            "ticker_y": c.ticker_y,
            "ticker_x": c.ticker_x,
            "label": f"{c.ticker_y.replace('.NS', '')} / {c.ticker_x.replace('.NS', '')}",
            "sector": c.sector,
            "correlation": _clean_float(c.correlation),
            "hedge_ratio": _clean_float(c.ols_hedge_ratio),
            "adf_stat": _clean_float(c.adf_statistic),
            "p_value": _clean_float(c.approx_p_value),
            "is_cointegrated": c.is_cointegrated_5pct,
            "half_life": _clean_float(c.spread_half_life_days),
            "current_z": _clean_float(c.current_zscore),
        }
        for idx, c in enumerate(candidates[:10])
    ]
    pair_detail = None
    if candidates:
        c_sel = candidates[min(params.pair_index, len(candidates) - 1)]
        p_bt = backtest_kalman_pair(
            stocks[c_sel.ticker_y],
            stocks[c_sel.ticker_x],
            c_sel.ticker_y,
            c_sel.ticker_x,
            entry_z=params.entry_z,
            exit_z=params.exit_z,
            risk_free_rate=params.risk_free_rate,
            cost_model=base_cfg.cost_model,
        )
        pair_detail = {
            "label": f"{c_sel.ticker_y.replace('.NS', '')} / {c_sel.ticker_x.replace('.NS', '')}",
            "cagr": _clean_float(p_bt.summary.cagr),
            "volatility": _clean_float(p_bt.summary.annualized_volatility),
            "max_drawdown": _clean_float(p_bt.summary.max_drawdown),
            "n_trades": p_bt.n_trades,
            "latest_beta": _clean_float(p_bt.hedge_ratio_series.iloc[-1]),
            "latest_z": _clean_float(p_bt.zscore_series.iloc[-1]),
            "zscore_series": _downsample_series(p_bt.zscore_series, 180),
            "equity_series": _downsample_series(p_bt.equity_curve, 180),
        }

    hedge = simulate_options_hedge_overlay(
        primary.net_returns,
        put_otm_pct=params.put_otm_pct,
        risk_free_rate=params.risk_free_rate,
        implied_vol_premium=params.iv_premium,
    )
    h_df = pd.DataFrame(
        {
            "unhedged": hedge.unhedged_equity,
            "protective_put": hedge.protective_put_equity,
            "zero_cost_collar": hedge.zero_cost_collar_equity,
        }
    )
    h_step = max(1, len(h_df) // 180)
    h_sampled = h_df.iloc[::h_step]
    hedge_curves = [
        {"date": pd.Timestamp(idx).strftime("%Y-%m-%d"), **{c: _clean_float(row[c]) for c in h_sampled.columns}}
        for idx, row in h_sampled.iterrows()
    ]
    spot_ref = float(bench.iloc[-1]) if not bench.empty else 24000.0
    vol_ref = max(float(primary.net_returns.iloc[-63:].std(ddof=1) * np.sqrt(252.0) * params.iv_premium), 0.10)
    chain = compute_option_chain_surface(spot=spot_ref, risk_free_rate=params.risk_free_rate, volatility=vol_ref, option_type="put")
    chain_rows = chain[chain["Expiry (Days)"].isin([7, 30, 90])].to_dict(orient="records")

    return {
        "var_table": [
            {"method": "Historical Simulation", "var_95": _clean_float(h95.var), "cvar_95": _clean_float(h95.cvar), "var_99": _clean_float(h99.var), "cvar_99": _clean_float(h99.cvar)},
            {"method": "Parametric Gaussian", "var_95": _clean_float(p95.var), "cvar_95": _clean_float(p95.cvar), "var_99": _clean_float(p99.var), "cvar_99": _clean_float(p99.cvar)},
            {"method": f"Cholesky MC — Gaussian ({params.n_simulations:,})", "var_95": _clean_float(mc_g.var_95), "cvar_95": _clean_float(mc_g.cvar_95), "var_99": _clean_float(mc_g.var_99), "cvar_99": _clean_float(mc_g.cvar_99)},
            {"method": f"Cholesky MC — Student-t df={params.student_t_df:.0f}", "var_95": _clean_float(mc_t.var_95), "cvar_95": _clean_float(mc_t.cvar_95), "var_99": _clean_float(mc_t.var_99), "cvar_99": _clean_float(mc_t.cvar_99)},
        ],
        "histogram": hist_bins,
        "stress_tests": stress_rows,
        "rolling_beta": rolling_beta,
        "rolling_vol": rolling_vol,
        "pairs": {"candidates": pair_rows, "active_backtest": pair_detail},
        "options_hedge": {
            "unhedged_cagr": _clean_float(hedge.unhedged_summary.cagr),
            "unhedged_dd": _clean_float(hedge.unhedged_summary.max_drawdown),
            "put_cagr": _clean_float(hedge.protective_put_summary.cagr),
            "put_dd": _clean_float(hedge.protective_put_summary.max_drawdown),
            "collar_cagr": _clean_float(hedge.zero_cost_collar_summary.cagr),
            "collar_dd": _clean_float(hedge.zero_cost_collar_summary.max_drawdown),
            "avg_monthly_put_cost": _clean_float(hedge.average_monthly_put_cost),
            "avg_collar_cap": _clean_float(hedge.average_collar_call_cap),
            "put_payout_months": hedge.put_payout_months,
            "total_months": hedge.total_months,
            "curves": hedge_curves,
            "option_chain": chain_rows,
        },
    }


@app.post("/api/v1/dashboard/stock-lab")
def dashboard_stock_lab(params: StockLabParams) -> dict[str, Any]:
    stocks, _, _, _ = _load_dataset(params.tickers, params.years)
    summary_df, profiles = analyze_universe_stochastics(stocks)
    available = list(profiles.keys())
    if not available:
        raise HTTPException(status_code=400, detail="Insufficient price history for stochastic analysis.")
    chosen = normalize_ticker(params.selected_ticker) if params.selected_ticker else available[0]
    if chosen not in profiles:
        chosen = available[0]
    prof = profiles[chosen]
    price_s = stocks[chosen].dropna().sort_index()
    sma50 = price_s.rolling(50).mean()
    sma200 = price_s.rolling(200).mean()
    recent_52w = price_s.iloc[-min(252, len(price_s)) :]

    p_frame = pd.DataFrame(
        {
            "price": price_s,
            "kalman": prof.kalman.filtered_price,
            "sma50": sma50,
            "sma200": sma200,
        }
    )
    step = max(1, len(p_frame) // 220)
    p_sampled = p_frame.iloc[::step]
    price_series = [
        {
            "date": pd.Timestamp(idx).strftime("%Y-%m-%d"),
            "price": _clean_float(row["price"]),
            "kalman": _clean_float(row["kalman"]),
            "sma50": _clean_float(row["sma50"]),
            "sma200": _clean_float(row["sma200"]),
        }
        for idx, row in p_sampled.iterrows()
    ]

    screener_rows = []
    for _, r in summary_df.iterrows():
        screener_rows.append(
            {
                "symbol": str(r["Ticker"]),
                "ticker": f"{r['Ticker']}.NS",
                "sector": SECTOR_MAP.get(f"{r['Ticker']}.NS", "NSE Equity"),
                "price": _clean_float(r["Latest Price"]),
                "return_1y": _clean_float(r["1Y Return"]),
                "cagr_full": _clean_float(r["Full CAGR"]),
                "trend_signal": str(r["Trend Signal"]),
                "kalman_drift": _clean_float(r["Kalman Drift"]),
                "hurst": _clean_float(r["Hurst (H)"]),
                "fractal_regime": str(r["Fractal Regime"]),
                "garch_vol": _clean_float(r["GARCH Vol"]),
                "long_run_vol": _clean_float(r["Long-Run Vol"]),
                "persistence": _clean_float(r["GARCH Persistence"]),
                "ou_half_life": _clean_float(r["OU Half-Life (D)"]),
                "trend_zscore": _clean_float(r["Trend Z-Score"]),
                "stress_prob": _clean_float(r["Stress Prob"]),
            }
        )

    return {
        "screener": screener_rows,
        "selected": {
            "ticker": chosen,
            "symbol": chosen.replace(".NS", ""),
            "sector": SECTOR_MAP.get(chosen, "NSE Equity"),
            "latest_price": _clean_float(prof.latest_price),
            "return_1m": _clean_float(prof.return_1m),
            "return_3m": _clean_float(prof.return_3m),
            "return_6m": _clean_float(prof.return_6m),
            "return_1y": _clean_float(prof.return_1y),
            "cagr_3y": _clean_float(prof.cagr_3y),
            "cagr_full": _clean_float(prof.cagr_full),
            "low_52w": _clean_float(recent_52w.min()),
            "high_52w": _clean_float(recent_52w.max()),
            "trend_signal": prof.trend_signal,
            "hurst": _clean_float(prof.hurst.hurst_exponent),
            "fractal_regime": prof.hurst.regime_label,
            "vr_5d": _clean_float(prof.hurst.variance_ratio_5d),
            "vr_21d": _clean_float(prof.hurst.variance_ratio_21d),
            "garch_alpha": _clean_float(prof.garch.alpha),
            "garch_beta": _clean_float(prof.garch.beta),
            "garch_persistence": _clean_float(prof.garch.persistence),
            "garch_current_vol": _clean_float(prof.garch.current_volatility),
            "garch_long_run_vol": _clean_float(prof.garch.long_run_volatility),
            "kalman_drift": _clean_float(prof.kalman.current_annualized_drift),
            "ou_theta": _clean_float(prof.ou.theta),
            "ou_half_life": _clean_float(prof.ou.half_life_days),
            "ou_zscore": _clean_float(prof.ou.current_zscore),
            "skewness": _clean_float(prof.skewness),
            "excess_kurtosis": _clean_float(prof.excess_kurtosis),
            "stress_prob": _clean_float(prof.regimes.stress_probability.iloc[-1]),
            "stress_fraction": _clean_float(prof.regimes.stress_fraction),
            "price_series": price_series,
            "garch_series": _downsample_series(prof.garch.conditional_volatility * 100.0, 200),
            "garch_forecast": [
                {"day": int(day), "vol": _clean_float(val * 100.0)}
                for day, val in prof.garch.forecast_volatility.items()
            ],
            "drift_series": _downsample_series(prof.kalman.annualized_drift * 100.0, 180),
        },
    }


@app.post("/api/v1/dashboard/trade-desk")
def dashboard_trade_desk(params: TradeDeskParams) -> dict[str, Any]:
    stocks, bench, fund, cache = _load_dataset(params.tickers, params.years)
    base_cfg = _build_backtest_config(params, stocks.shape[1])
    primary = run_backtest(stocks, benchmark_prices=bench if not bench.empty else None, fundamentals=fund if not fund.empty else None, config=base_cfg)
    asset_returns = stocks.pct_change(fill_method=None).dropna(how="any")
    effective_cap = max(params.max_weight, 1.0 / max(asset_returns.shape[1], 1) + 0.01)

    if params.portfolio_choice == "Maximum Sharpe":
        w = optimize_max_sharpe(asset_returns, OptimizationConstraints(max_weight=min(1.0, effective_cap), risk_free_rate=params.risk_free_rate)).weights
    elif params.portfolio_choice == "Risk Parity":
        w = optimize_risk_parity(asset_returns, OptimizationConstraints(max_weight=min(1.0, effective_cap), risk_free_rate=params.risk_free_rate)).weights
    elif params.portfolio_choice == "Hierarchical Risk Parity":
        w = compute_hrp_allocation(asset_returns, risk_free_rate=params.risk_free_rate, max_weight=min(1.0, effective_cap)).portfolio.weights
    else:
        w = primary.weights_history.iloc[-1].reindex(stocks.columns).fillna(0.0)

    bhb = compute_brinson_attribution(stocks, w, lookback_days=params.attribution_days)
    latest_prices = stocks.ffill().iloc[-1]
    blotter = generate_inr_trade_blotter(latest_prices, w, total_capital=params.capital_inr, cost_model=base_cfg.cost_model)

    if params.current_holdings:
        holdings = [
            HoldingPosition(normalize_ticker(h.ticker), h.quantity, h.avg_buy_price, h.holding_days)
            for h in params.current_holdings
            if h.quantity > 0
        ]
    else:
        holdings = [
            HoldingPosition(
                ticker=str(t),
                quantity=80,
                avg_buy_price=round(float(latest_prices[t]) * (0.78 if idx % 2 == 0 else 0.88), 2),
                holding_days=420 if idx % 2 == 0 else 180,
            )
            for idx, t in enumerate(stocks.columns[:5])
        ]

    curr_w_map = {h.ticker: h.quantity * float(latest_prices[h.ticker]) for h in holdings if h.ticker in latest_prices.index}
    curr_w_s = pd.Series(curr_w_map, dtype=float).reindex(stocks.columns).fillna(0.0)
    if float(curr_w_s.sum()) > 0.0 and params.turnover_penalty > 0.0:
        tp = optimize_turnover_penalized_portfolio(
            asset_returns,
            curr_w_s / float(curr_w_s.sum()),
            turnover_penalty=params.turnover_penalty,
            risk_free_rate=params.risk_free_rate,
            max_weight=min(1.0, effective_cap),
        )
        target_rebal_w = tp.portfolio.weights
    else:
        target_rebal_w = w

    rebal = compute_tax_aware_rebalance_plan(
        latest_prices=latest_prices,
        current_holdings=holdings,
        target_weights=target_rebal_w,
        cash_infusion=params.cash_infusion,
        cost_model=base_cfg.cost_model,
    )
    audit = audit_price_series(stocks, jump_threshold=0.30)

    return {
        "brinson": {
            "portfolio_return": _clean_float(bhb.portfolio_return),
            "benchmark_return": _clean_float(bhb.benchmark_return),
            "active_return": _clean_float(bhb.total_active_return),
            "allocation_effect": _clean_float(bhb.total_allocation_effect),
            "selection_effect": _clean_float(bhb.total_selection_effect),
            "interaction_effect": _clean_float(bhb.total_interaction_effect),
            "reconciliation_error": _clean_float(bhb.reconciliation_error),
            "sectors": bhb.sector_table.to_dict(orient="records"),
        },
        "blotter": {
            "total_capital": _clean_float(blotter.total_capital),
            "invested_capital": _clean_float(blotter.invested_capital),
            "residual_cash": _clean_float(blotter.residual_cash),
            "deployment_ratio": _clean_float(blotter.deployment_ratio),
            "estimated_total_costs": _clean_float(blotter.estimated_total_costs),
            "estimated_stt": _clean_float(blotter.estimated_stt),
            "estimated_brokerage": _clean_float(blotter.estimated_brokerage),
            "estimated_slippage": _clean_float(blotter.estimated_slippage),
            "active_positions": blotter.active_positions,
            "orders": blotter.orders_table.to_dict(orient="records") if not blotter.orders_table.empty else [],
        },
        "rebalance": {
            "total_portfolio_value": _clean_float(rebal.total_portfolio_value),
            "current_equity_value": _clean_float(rebal.current_equity_value),
            "cash_infusion": _clean_float(rebal.cash_infusion),
            "total_buy_value": _clean_float(rebal.total_buy_value),
            "total_sell_value": _clean_float(rebal.total_sell_value),
            "estimated_stcg_tax": _clean_float(rebal.estimated_stcg_tax),
            "estimated_ltcg_tax": _clean_float(rebal.estimated_ltcg_tax),
            "estimated_total_tax": _clean_float(rebal.estimated_total_tax),
            "estimated_tx_costs": _clean_float(rebal.estimated_transaction_costs),
            "one_way_turnover": _clean_float(rebal.one_way_turnover),
            "orders": rebal.delta_orders[rebal.delta_orders["Action"] != "HOLD"].to_dict(orient="records")
            if not rebal.delta_orders.empty
            else [],
        },
        "audit": {
            "total_tickers": audit.total_tickers,
            "total_trading_days": audit.total_trading_days,
            "anomaly_count": len(audit.anomalies),
            "survivorship_notice": SURVIVORSHIP_BIAS_NOTICE,
            "cache_rows": int(cache.cache_status().shape[0]),
        },
    }


@app.post("/api/v1/report/factsheet-pdf")
def export_factsheet_pdf(params: DashboardParams) -> Response:
    stocks, bench, fund, _ = _load_dataset(params.tickers, params.years)
    base_cfg = _build_backtest_config(params, stocks.shape[1])
    primary = run_backtest(stocks, benchmark_prices=bench if not bench.empty else None, fundamentals=fund if not fund.empty else None, config=base_cfg)
    asset_returns = stocks.pct_change(fill_method=None).dropna(how="any")
    latest_w = primary.weights_history.iloc[-1].reindex(asset_returns.columns).fillna(0.0)
    mc_g = compute_monte_carlo_var_cvar(asset_returns, latest_w, n_simulations=4000, seed=42, distribution="gaussian")
    mc_t = compute_monte_carlo_var_cvar(asset_returns, latest_w, n_simulations=4000, seed=42, distribution="student_t", degrees_of_freedom=params.student_t_df)
    bhb = compute_brinson_attribution(stocks, latest_w, lookback_days=252)
    hac = (
        compute_newey_west_alpha_test(primary.net_returns, primary.benchmark_returns, risk_free_rate=params.risk_free_rate)
        if primary.benchmark_returns is not None
        else None
    )
    pdf_bytes = generate_fund_factsheet_pdf(
        strategy_name=STRATEGY_LABELS.get(params.primary_strategy, params.primary_strategy),
        backtest_result=primary,
        mc_gaussian=mc_g,
        mc_student_t=mc_t,
        brinson=bhb,
        hac_alpha=hac,
    )
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="nse_quantpulse_{params.primary_strategy}_factsheet.pdf"'},
    )


@app.post("/api/v1/backtest")
def run_backtest_endpoint(payload: BacktestRequest) -> dict[str, object]:
    df, norm_tickers, cache = _load_prices_or_404(payload.tickers, payload.years, include_benchmark=True)
    bench = df[BENCHMARK_TICKER].dropna() if BENCHMARK_TICKER in df.columns else None
    valid_cols = [t for t in norm_tickers if t in df.columns]
    if len(valid_cols) < 5:
        raise HTTPException(status_code=400, detail="At least 5 valid cached tickers are required.")
    fund = cache.load_cached_fundamentals(valid_cols)
    cfg = BacktestConfig(
        strategy=payload.strategy,
        rebalance_frequency=payload.rebalance_frequency,
        top_n=min(payload.top_n, len(valid_cols)),
        risk_free_rate=payload.risk_free_rate,
        cost_model=IndianTransactionCostModel(),
        target_volatility=payload.target_volatility,
    )
    res = run_backtest(df[valid_cols], benchmark_prices=bench, fundamentals=fund if not fund.empty else None, config=cfg)
    return {
        "strategy": res.strategy,
        "rebalances": len(res.rebalance_dates),
        "net_cagr": res.net_summary.cagr,
        "gross_cagr": res.gross_summary.cagr,
        "annualized_volatility": res.net_summary.annualized_volatility,
        "sharpe_ratio": res.net_summary.sharpe_ratio,
        "sortino_ratio": res.net_summary.sortino_ratio,
        "max_drawdown": res.net_summary.max_drawdown,
        "beta": res.net_summary.beta,
        "latest_weights": {k: float(v) for k, v in res.weights_history.iloc[-1].items() if float(v) > 1e-4},
    }


@app.post("/api/v1/optimize")
def optimize_endpoint(payload: OptimizeRequest) -> dict[str, object]:
    df, norm_tickers, _ = _load_prices_or_404(payload.tickers, payload.years)
    valid_cols = [t for t in norm_tickers if t in df.columns]
    returns = df[valid_cols].pct_change(fill_method=None).dropna(how="any")
    if returns.shape[0] < 30 or len(valid_cols) < 2:
        raise HTTPException(status_code=400, detail="Insufficient overlapping return observations.")
    effective_cap = max(payload.max_weight, 1.0 / len(valid_cols) + 0.01)
    cfg = OptimizationConstraints(
        min_weight=0.0,
        max_weight=min(1.0, effective_cap),
        risk_free_rate=payload.risk_free_rate,
        covariance_shrinkage=None,
    )
    method = payload.method.strip().lower()
    if method == "max_sharpe":
        opt = optimize_max_sharpe(returns, cfg)
    elif method == "min_variance":
        opt = optimize_min_variance(returns, cfg)
    elif method == "risk_parity":
        opt = optimize_risk_parity(returns, cfg)
    elif method == "hrp":
        opt = compute_hrp_allocation(returns, risk_free_rate=payload.risk_free_rate, max_weight=min(1.0, effective_cap)).portfolio
    else:
        raise HTTPException(status_code=400, detail=f"Unsupported optimization method '{payload.method}'.")
    return {
        "strategy": opt.strategy,
        "expected_return": opt.expected_return,
        "volatility": opt.volatility,
        "sharpe_ratio": opt.sharpe_ratio,
        "shrinkage_intensity": opt.shrinkage_intensity,
        "weights": {str(k): float(v) for k, v in opt.weights.items() if float(v) > 1e-5},
    }


@app.post("/api/v1/black-litterman")
def black_litterman_endpoint(payload: BlackLittermanRequest) -> dict[str, object]:
    df, norm_tickers, _ = _load_prices_or_404(payload.tickers, payload.years)
    valid_cols = [t for t in norm_tickers if t in df.columns]
    returns = df[valid_cols].pct_change(fill_method=None).dropna(how="any")
    views = [
        InvestorView(
            long_asset=normalize_ticker(v.long_asset),
            short_asset=normalize_ticker(v.short_asset) if v.short_asset else None,
            expected_return=v.expected_return,
            confidence=v.confidence,
        )
        for v in payload.views
    ]
    effective_cap = max(payload.max_weight, 1.0 / max(len(valid_cols), 1) + 0.01)
    res = compute_black_litterman(
        returns=returns,
        views=views,
        config=BlackLittermanConfig(
            risk_aversion=payload.risk_aversion,
            tau=payload.tau,
            max_weight=min(1.0, effective_cap),
        ),
    )
    return {
        "views_applied": len(res.views_applied),
        "expected_return": res.optimized_portfolio.expected_return,
        "volatility": res.optimized_portfolio.volatility,
        "sharpe_ratio": res.optimized_portfolio.sharpe_ratio,
        "posterior_returns": {str(k): float(v) for k, v in res.posterior_returns.items()},
        "weights": {str(k): float(v) for k, v in res.optimized_portfolio.weights.items() if float(v) > 1e-5},
    }


@app.post("/api/v1/risk/var")
def monte_carlo_var_endpoint(payload: VaRRequest) -> dict[str, object]:
    df, norm_tickers, _ = _load_prices_or_404(payload.tickers, payload.years)
    valid_cols = [t for t in norm_tickers if t in df.columns]
    returns = df[valid_cols].pct_change(fill_method=None).dropna(how="any")
    if payload.weights is not None:
        if len(payload.weights) != len(valid_cols):
            raise HTTPException(status_code=400, detail="Weights length must match valid tickers count.")
        w = payload.weights
    else:
        w = [1.0 / len(valid_cols)] * len(valid_cols)
    mc = compute_monte_carlo_var_cvar(
        asset_returns=returns,
        weights=w,
        horizon_days=payload.horizon_days,
        n_simulations=payload.n_simulations,
        distribution=payload.distribution,
        degrees_of_freedom=payload.degrees_of_freedom,
    )
    return {
        "distribution": mc.distribution,
        "horizon_days": mc.horizon_days,
        "n_simulations": mc.n_simulations,
        "var_95": mc.var_95,
        "cvar_95": mc.cvar_95,
        "var_99": mc.var_99,
        "cvar_99": mc.cvar_99,
    }


@app.get("/api/v1/stochastics/{ticker}")
def stock_stochastics_endpoint(ticker: str, years: int = 7) -> dict[str, object]:
    norm = normalize_ticker(ticker)
    df, _, _ = _load_prices_or_404([norm], years)
    if norm not in df.columns:
        raise HTTPException(status_code=404, detail=f"Ticker '{norm}' not found in local cache.")
    prof = analyze_stock_stochastics(df[norm], norm)
    return {
        "ticker": prof.ticker,
        "latest_price": prof.latest_price,
        "return_1y": prof.return_1y,
        "cagr_full": prof.cagr_full,
        "trend_signal": prof.trend_signal,
        "hurst_exponent": prof.hurst.hurst_exponent,
        "fractal_regime": prof.hurst.regime_label,
        "garch_current_vol": prof.garch.current_volatility,
        "garch_long_run_vol": prof.garch.long_run_volatility,
        "garch_persistence": prof.garch.persistence,
        "kalman_annualized_drift": prof.kalman.current_annualized_drift,
        "ou_half_life_days": prof.ou.half_life_days,
        "stress_regime_probability": float(prof.regimes.stress_probability.iloc[-1]),
    }


@app.post("/api/v1/options/greeks")
def option_greeks_endpoint(payload: OptionGreeksRequest) -> dict[str, object]:
    g = black_scholes_price_and_greeks(
        spot=payload.spot,
        strike=payload.strike,
        time_to_expiry_years=payload.time_to_expiry_years,
        risk_free_rate=payload.risk_free_rate,
        volatility=payload.volatility,
        option_type=payload.option_type,
    )
    return {
        "option_type": g.option_type,
        "price": g.price,
        "delta": g.delta,
        "gamma": g.gamma,
        "vega_per_1pct": g.vega_per_1pct,
        "theta_per_day": g.theta_per_day,
        "rho_per_1pct": g.rho_per_1pct,
    }


if FRONTEND_DIST.exists() and (FRONTEND_DIST / "assets").exists():
    app.mount("/assets", StaticFiles(directory=FRONTEND_DIST / "assets"), name="assets")

    @app.get("/{full_path:path}")
    def serve_react_spa(full_path: str) -> Response:
        if full_path.startswith(("api/", "docs", "openapi.json", "redoc", "health")):
            raise HTTPException(status_code=404, detail="Endpoint not found.")
        candidate = FRONTEND_DIST / full_path
        if full_path and candidate.exists() and candidate.is_file():
            return FileResponse(candidate)
        return FileResponse(FRONTEND_DIST / "index.html")
