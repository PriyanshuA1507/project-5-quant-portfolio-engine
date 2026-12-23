from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.risk_analytics import (
    compute_diversification_metrics,
    compute_drawdown_metrics,
    compute_historical_stress_tests,
    compute_historical_var_cvar,
    compute_monte_carlo_var_cvar,
    compute_monthly_return_matrix,
    compute_parametric_var_cvar,
    compute_performance_summary,
    compute_rolling_beta,
)


def _make_asset_returns(n_days: int = 1000, n_assets: int = 6, seed: int = 101) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start="2020-01-01", periods=n_days)
    tickers = [f"ASSET{i}.NS" for i in range(n_assets)]
    base_corr = np.full((n_assets, n_assets), 0.35)
    np.fill_diagonal(base_corr, 1.0)
    vols = np.linspace(0.011, 0.022, n_assets)
    cov = np.outer(vols, vols) * base_corr
    chol = np.linalg.cholesky(cov)
    mu = np.linspace(0.0002, 0.0006, n_assets)
    draws = rng.standard_normal(size=(n_days, n_assets)) @ chol.T + mu
    return pd.DataFrame(draws, index=dates, columns=tickers)


@pytest.mark.parametrize("horizon_days", [1, 5, 10])
def test_var_and_cvar_mathematical_inequalities(horizon_days: int) -> None:
    asset_returns = _make_asset_returns(n_days=1200, n_assets=6, seed=42)
    weights = np.full(asset_returns.shape[1], 1.0 / asset_returns.shape[1])
    port_returns = pd.Series(
        asset_returns.to_numpy(dtype=float) @ weights,
        index=asset_returns.index,
    )

    hist_95 = compute_historical_var_cvar(port_returns, confidence_level=0.95, horizon_days=horizon_days)
    hist_99 = compute_historical_var_cvar(port_returns, confidence_level=0.99, horizon_days=horizon_days)
    assert hist_99.var >= hist_95.var
    assert hist_95.cvar >= hist_95.var
    assert hist_99.cvar >= hist_99.var
    assert hist_99.cvar >= hist_95.cvar

    param_95 = compute_parametric_var_cvar(port_returns, confidence_level=0.95, horizon_days=horizon_days)
    param_99 = compute_parametric_var_cvar(port_returns, confidence_level=0.99, horizon_days=horizon_days)
    assert param_99.var >= param_95.var
    assert param_95.cvar >= param_95.var
    assert param_99.cvar >= param_99.var
    assert param_99.cvar >= param_95.cvar

    for dist in ("gaussian", "student_t"):
        mc = compute_monte_carlo_var_cvar(
            asset_returns=asset_returns,
            weights=weights,
            horizon_days=horizon_days,
            n_simulations=15000,
            seed=42,
            distribution=dist,
            degrees_of_freedom=5.0,
        )
        assert mc.var_99 >= mc.var_95
        assert mc.cvar_95 >= mc.var_95
        assert mc.cvar_99 >= mc.var_99
        assert mc.cvar_99 >= mc.cvar_95


def test_student_t_monte_carlo_produces_heavier_99_tail_than_gaussian() -> None:
    asset_returns = _make_asset_returns(n_days=1200, n_assets=5, seed=33)
    weights = np.full(5, 0.2)
    mc_gauss = compute_monte_carlo_var_cvar(
        asset_returns,
        weights,
        horizon_days=1,
        n_simulations=40000,
        seed=99,
        distribution="gaussian",
    )
    mc_t = compute_monte_carlo_var_cvar(
        asset_returns,
        weights,
        horizon_days=1,
        n_simulations=40000,
        seed=99,
        distribution="student_t",
        degrees_of_freedom=4.0,
    )
    assert mc_t.cvar_99 > mc_gauss.cvar_99


def test_diversification_benefit_portfolio_vol_lte_weighted_individual_vol() -> None:
    asset_returns = _make_asset_returns(n_days=800, n_assets=6, seed=88)
    weights = pd.Series([0.25, 0.20, 0.15, 0.15, 0.15, 0.10], index=asset_returns.columns)
    metrics = compute_diversification_metrics(asset_returns, weights)
    assert metrics["portfolio_volatility"] <= metrics["weighted_individual_volatility"] + 1e-12
    assert metrics["diversification_ratio"] >= 1.0 - 1e-12


def test_cholesky_monte_carlo_preserves_covariance_structure() -> None:
    asset_returns = _make_asset_returns(n_days=1500, n_assets=4, seed=9)
    weights = np.array([0.25, 0.25, 0.25, 0.25])
    mc = compute_monte_carlo_var_cvar(
        asset_returns=asset_returns,
        weights=weights,
        horizon_days=1,
        n_simulations=40000,
        seed=123,
    )
    sample_cov = asset_returns.cov(ddof=1).to_numpy(dtype=float)
    reconstructed = mc.cholesky_factor @ mc.cholesky_factor.T
    assert np.allclose(reconstructed, sample_cov, atol=1e-10)

    expected_std = float(np.sqrt(weights @ sample_cov @ weights))
    simulated_std = float(np.std(mc.simulated_returns, ddof=1))
    assert abs(simulated_std - expected_std) / expected_std < 0.03


def test_monthly_matrix_and_stress_test_replay() -> None:
    dates = pd.bdate_range("2020-01-01", "2020-12-31")
    port = pd.Series(0.001, index=dates)
    port.loc["2020-02-20":"2020-03-20"] = -0.015
    bench = pd.Series(0.0008, index=dates)
    bench.loc["2020-02-20":"2020-03-20"] = -0.020

    matrix = compute_monthly_return_matrix(port)
    assert matrix.shape == (1, 13)
    assert "YTD" in matrix.columns
    assert float(matrix.loc[2020, "Mar"]) < 0.0

    stresses = compute_historical_stress_tests(port, benchmark_returns=bench)
    assert len(stresses) == 1
    assert stresses[0].regime == "COVID-19 Liquidity Crash"
    assert stresses[0].portfolio_return < 0.0
    assert stresses[0].relative_outperformance is not None
    assert stresses[0].relative_outperformance > 0.0


def test_drawdown_recovery_and_rolling_beta_exact_checks() -> None:
    dates = pd.bdate_range("2023-01-01", periods=6)
    returns = pd.Series([0.10, -0.20, -0.10, 0.25, 0.15, 0.05], index=dates)
    dd = compute_drawdown_metrics(returns)
    expected_dd = ((1.10 * 0.80 * 0.90) / 1.10) - 1.0
    assert np.isclose(dd.max_drawdown, expected_dd, atol=1e-10)
    assert dd.peak_date == dates[0]
    assert dd.trough_date == dates[2]
    assert dd.recovery_date == dates[4]
    assert dd.recovery_days == (dates[4] - dates[0]).days

    bench_dates = pd.bdate_range("2022-01-01", periods=200)
    rng = np.random.default_rng(7)
    bench = pd.Series(rng.normal(0.0005, 0.01, size=200), index=bench_dates)
    scaled_port = 1.5 * bench + 0.0002
    rolling_b = compute_rolling_beta(scaled_port, bench, window=60)
    assert np.allclose(rolling_b.to_numpy(), 1.5, atol=1e-10)

    summary = compute_performance_summary(scaled_port, benchmark_returns=bench, risk_free_rate=0.065)
    assert summary.beta is not None
    assert np.isclose(summary.beta, 1.5, atol=1e-8)
    assert summary.var_99_hist >= summary.var_95_hist
    assert summary.cvar_99_hist >= summary.var_99_hist
