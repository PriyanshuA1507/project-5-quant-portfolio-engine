from __future__ import annotations

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from api.main import app
from src.attribution import compute_brinson_attribution, compute_newey_west_alpha_test
from src.backtester import BacktestConfig, run_backtest
from src.pdf_report import generate_fund_factsheet_pdf
from src.risk_analytics import compute_monte_carlo_var_cvar


def test_pdf_fund_factsheet_generates_valid_pdf_bytes() -> None:
    rng = np.random.default_rng(7)
    dates = pd.bdate_range("2021-01-01", periods=450)
    tickers = ["HDFCBANK.NS", "ICICIBANK.NS", "TCS.NS", "INFY.NS", "RELIANCE.NS", "ITC.NS"]
    prices = pd.DataFrame(
        {t: 100.0 * np.cumprod(1.0 + rng.normal(0.0005, 0.012, size=450)) for t in tickers},
        index=dates,
    )
    bench = pd.Series(10000.0 * np.cumprod(1.0 + rng.normal(0.0004, 0.010, size=450)), index=dates)
    bt = run_backtest(prices, benchmark_prices=bench, config=BacktestConfig(top_n=4, max_weight=0.35))
    ret = prices.pct_change().dropna()
    w = bt.weights_history.iloc[-1]
    mc_g = compute_monte_carlo_var_cvar(ret, w, n_simulations=1000, distribution="gaussian")
    mc_t = compute_monte_carlo_var_cvar(ret, w, n_simulations=1000, distribution="student_t")
    bhb = compute_brinson_attribution(prices, w, lookback_days=126)
    hac = compute_newey_west_alpha_test(bt.net_returns, bt.benchmark_returns)

    pdf_bytes = generate_fund_factsheet_pdf("Multi-Factor Composite", bt, mc_g, mc_t, bhb, hac)
    assert isinstance(pdf_bytes, bytes)
    assert pdf_bytes.startswith(b"%PDF-")
    assert len(pdf_bytes) > 10_000


def test_fastapi_endpoints_return_valid_schemas() -> None:
    client = TestClient(app)

    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"

    r_uni = client.get("/api/v1/universe")
    assert r_uni.status_code == 200
    assert "^NSEI" == r_uni.json()["benchmark"]
    assert "GOLDBEES.NS" in r_uni.json()["multi_asset_etfs"]

    r_opt_g = client.post(
        "/api/v1/options/greeks",
        json={
            "spot": 24000.0,
            "strike": 23500.0,
            "time_to_expiry_years": 0.082,
            "risk_free_rate": 0.065,
            "volatility": 0.16,
            "option_type": "put",
        },
    )
    assert r_opt_g.status_code == 200
    body = r_opt_g.json()
    assert body["price"] > 0.0
    assert -1.0 < body["delta"] < 0.0

    r_opt = client.post(
        "/api/v1/optimize",
        json={
            "tickers": ["HDFCBANK.NS", "ICICIBANK.NS", "RELIANCE.NS", "TCS.NS", "INFY.NS", "ITC.NS"],
            "method": "hrp",
            "max_weight": 0.25,
            "years": 5,
        },
    )
    assert r_opt.status_code == 200
    assert abs(sum(r_opt.json()["weights"].values()) - 1.0) < 1e-4

    r_var = client.post(
        "/api/v1/risk/var",
        json={
            "tickers": ["HDFCBANK.NS", "ICICIBANK.NS", "RELIANCE.NS", "TCS.NS"],
            "horizon_days": 1,
            "n_simulations": 1500,
            "distribution": "student_t",
            "years": 5,
        },
    )
    assert r_var.status_code == 200
    v_body = r_var.json()
    assert v_body["var_99"] >= v_body["var_95"]
    assert v_body["cvar_99"] >= v_body["var_99"]

    r_overview = client.post(
        "/api/v1/dashboard/overview",
        json={
            "tickers": ["HDFCBANK.NS", "ICICIBANK.NS", "RELIANCE.NS", "TCS.NS", "INFY.NS", "ITC.NS"],
            "years": 5,
            "n_simulations": 1000,
        },
    )
    assert r_overview.status_code == 200
    ov = r_overview.json()
    assert len(ov["pulse"]) == 4
    assert len(ov["cumulative_series"]) > 20
    assert ov["kpis"]["net_cagr"] is not None

    r_pdf = client.post(
        "/api/v1/report/factsheet-pdf",
        json={
            "tickers": ["HDFCBANK.NS", "ICICIBANK.NS", "RELIANCE.NS", "TCS.NS", "INFY.NS", "ITC.NS"],
            "years": 5,
        },
    )
    assert r_pdf.status_code == 200
    assert r_pdf.content.startswith(b"%PDF-")
