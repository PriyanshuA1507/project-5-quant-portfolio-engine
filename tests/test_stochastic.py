from __future__ import annotations

import numpy as np
import pandas as pd

from src.stochastic_analytics import (
    analyze_stock_stochastics,
    analyze_universe_stochastics,
    classify_volatility_regimes,
    compute_hurst_exponent,
    fit_garch11_mle,
    fit_ornstein_uhlenbeck,
    run_kalman_trend_filter,
)


def _simulate_garch11(n_days: int = 1200, seed: int = 42) -> pd.Series:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2020-01-01", periods=n_days)
    omega, alpha, beta = 0.05, 0.12, 0.82
    h = np.empty(n_days, dtype=float)
    eps = np.empty(n_days, dtype=float)
    h[0] = omega / (1.0 - alpha - beta)
    eps[0] = np.sqrt(h[0]) * rng.standard_normal()
    for t in range(1, n_days):
        h[t] = omega + alpha * (eps[t - 1] ** 2) + beta * h[t - 1]
        eps[t] = np.sqrt(h[t]) * rng.standard_normal()
    return pd.Series(eps / 100.0, index=dates, name="sim_garch")


def test_garch11_mle_stationarity_and_mean_reverting_forecast() -> None:
    sim_ret = _simulate_garch11(n_days=1200, seed=19)
    res = fit_garch11_mle(sim_ret, forecast_horizon=30)

    assert res.omega > 0.0
    assert 0.0 <= res.alpha <= 0.50
    assert 0.0 <= res.beta < 1.0
    assert res.persistence < 1.0
    assert res.long_run_volatility > 0.0
    assert res.conditional_volatility.shape[0] == sim_ret.shape[0]
    assert res.forecast_volatility.shape[0] == 30

    dist_start = abs(float(res.forecast_volatility.iloc[0]) - res.long_run_volatility)
    dist_end = abs(float(res.forecast_volatility.iloc[-1]) - res.long_run_volatility)
    assert dist_end <= dist_start + 1e-6


def test_hurst_exponent_distinguishes_trending_vs_mean_reverting_series() -> None:
    rng = np.random.default_rng(101)
    dates = pd.bdate_range("2019-01-01", periods=1000)

    trend_steps = np.empty(1000, dtype=float)
    trend_steps[0] = 0.002
    for t in range(1, 1000):
        trend_steps[t] = 0.65 * trend_steps[t - 1] + 0.004 * rng.standard_normal()
    trending_prices = pd.Series(100.0 * np.exp(np.cumsum(trend_steps)), index=dates)

    mr_log = np.zeros(1000, dtype=float)
    for t in range(1, 1000):
        mr_log[t] = 0.55 * mr_log[t - 1] + 0.02 * rng.standard_normal()
    mean_rev_prices = pd.Series(100.0 * np.exp(mr_log), index=dates)

    h_trend = compute_hurst_exponent(trending_prices)
    h_mr = compute_hurst_exponent(mean_rev_prices)
    assert h_trend.hurst_exponent > 0.55
    assert h_mr.hurst_exponent < 0.45
    assert h_trend.hurst_exponent > h_mr.hurst_exponent


def test_ornstein_uhlenbeck_recovers_mean_reversion_half_life() -> None:
    rng = np.random.default_rng(7)
    dates = pd.bdate_range("2020-01-01", periods=800)
    true_phi = 0.90
    x = np.zeros(800, dtype=float)
    for t in range(1, 800):
        x[t] = true_phi * x[t - 1] + 0.02 * rng.standard_normal()
    prices = pd.Series(100.0 * np.exp(0.0004 * np.arange(800) + x), index=dates)

    ou = fit_ornstein_uhlenbeck(prices)
    expected_hl = np.log(2.0) / (-np.log(true_phi))
    assert ou.is_mean_reverting
    assert ou.half_life_days is not None
    assert abs(ou.half_life_days - expected_hl) < 4.0


def test_kalman_trend_filter_tracks_smooth_exponential_growth() -> None:
    rng = np.random.default_rng(33)
    dates = pd.bdate_range("2020-01-01", periods=600)
    true_daily_drift = 0.18 / 252.0
    clean_log = np.log(100.0) + true_daily_drift * np.arange(600)
    noisy_prices = pd.Series(np.exp(clean_log + rng.normal(0.0, 0.015, size=600)), index=dates)

    kf = run_kalman_trend_filter(noisy_prices)
    assert kf.filtered_price.shape[0] == noisy_prices.shape[0]
    raw_err = float(np.std(np.log(noisy_prices.to_numpy()) - clean_log))
    filt_err = float(np.std(np.log(kf.filtered_price.to_numpy()) - clean_log))
    assert filt_err < raw_err


def test_em_volatility_regime_classifier_separates_calm_and_stress_periods() -> None:
    rng = np.random.default_rng(55)
    dates = pd.bdate_range("2020-01-01", periods=500)
    calm_1 = rng.normal(0.0004, 0.007, size=200)
    stress = rng.normal(-0.001, 0.032, size=100)
    calm_2 = rng.normal(0.0004, 0.007, size=200)
    ret = pd.Series(np.concatenate([calm_1, stress, calm_2]), index=dates)

    reg = classify_volatility_regimes(ret, rolling_window=21)
    assert reg.stress_annualized_vol > reg.calm_annualized_vol * 1.5
    assert np.allclose(reg.transition_matrix.sum(axis=1), 1.0, atol=1e-6)
    stress_window_prob = float(reg.stress_probability.iloc[210:275].mean())
    calm_window_prob = float(reg.stress_probability.iloc[20:170].mean())
    assert stress_window_prob > 0.70
    assert calm_window_prob < 0.30


def test_universe_stochastic_analysis_runs_end_to_end() -> None:
    rng = np.random.default_rng(88)
    dates = pd.bdate_range("2020-01-01", periods=400)
    prices = pd.DataFrame(
        {
            "A.NS": 100.0 * np.cumprod(1.0 + rng.normal(0.0005, 0.012, size=400)),
            "B.NS": 200.0 * np.cumprod(1.0 + rng.normal(0.0003, 0.018, size=400)),
        },
        index=dates,
    )
    summary_df, profiles = analyze_universe_stochastics(prices)
    assert summary_df.shape[0] == 2
    assert set(profiles.keys()) == {"A.NS", "B.NS"}
    prof_a = analyze_stock_stochastics(prices["A.NS"], "A.NS")
    assert prof_a.observations == 400
    assert prof_a.garch.persistence < 1.0
