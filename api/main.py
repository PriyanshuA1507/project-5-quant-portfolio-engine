from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.backtester import BacktestConfig, IndianTransactionCostModel, run_backtest
from src.black_litterman import BlackLittermanConfig, InvestorView, compute_black_litterman
from src.data_loader import (
    BENCHMARK_TICKER,
    DEFAULT_NSE_UNIVERSE,
    MULTI_ASSET_ETFS,
    SECTOR_MAP,
    MarketDataCache,
    default_date_window,
    normalize_ticker,
)
from src.hrp_allocator import compute_hrp_allocation
from src.optimizer import (
    OptimizationConstraints,
    optimize_max_sharpe,
    optimize_min_variance,
    optimize_risk_parity,
)
from src.options_hedging import black_scholes_price_and_greeks
from src.risk_analytics import compute_monte_carlo_var_cvar
from src.stochastic_analytics import analyze_stock_stochastics

ROOT_DIR = Path(__file__).resolve().parents[1]
DB_PATH = ROOT_DIR / "data" / "nse_market_cache.sqlite"

app = FastAPI(
    title="NSE QuantPulse Engine REST API",
    version="2.0.0",
    description="Production REST API for NSE multi-factor backtesting, Ledoit-Wolf Markowitz, Black-Litterman, RMT-HRP, Monte Carlo VaR, Black-Scholes Greeks, and stochastic stock analytics.",
)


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
        "service": "NSE QuantPulse Engine",
    }


@app.get("/api/v1/universe")
def get_universe() -> dict[str, object]:
    return {
        "benchmark": BENCHMARK_TICKER,
        "nse_equities": list(DEFAULT_NSE_UNIVERSE),
        "multi_asset_etfs": list(MULTI_ASSET_ETFS),
        "sector_map": SECTOR_MAP,
    }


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
