from __future__ import annotations

import numpy as np
import pandas as pd

from src.black_litterman import (
    BlackLittermanConfig,
    InvestorView,
    compute_black_litterman,
    estimate_risk_aversion,
    generate_factor_views_from_snapshot,
)
from src.factor_engine import compute_factor_snapshot


def _make_returns_and_prices(n_days: int = 600, n_assets: int = 8, seed: int = 2026) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2021-01-01", periods=n_days)
    tickers = [f"BL{i:02d}.NS" for i in range(n_assets)]
    market = rng.normal(0.0004, 0.009, size=(n_days, 1))
    idio = rng.normal(0.0, 0.012, size=(n_days, n_assets))
    drifts = np.linspace(0.0001, 0.0007, n_assets)
    ret_arr = market * 0.8 + idio + drifts
    returns = pd.DataFrame(ret_arr, index=dates, columns=tickers)
    prices = pd.DataFrame(100.0 * np.cumprod(1.0 + ret_arr, axis=0), index=dates, columns=tickers)
    return returns, prices


def test_black_litterman_zero_views_recovers_implied_prior() -> None:
    returns, _ = _make_returns_and_prices(n_days=500, n_assets=8, seed=10)
    prior_w = pd.Series(
        [0.20, 0.15, 0.15, 0.12, 0.12, 0.10, 0.08, 0.08],
        index=returns.columns,
    )
    cfg = BlackLittermanConfig(
        risk_aversion=2.5,
        tau=0.05,
        risk_free_rate=0.065,
        min_weight=0.0,
        max_weight=0.50,
        covariance_shrinkage=0.0,
    )
    res = compute_black_litterman(returns, views=[], prior_weights=prior_w, config=cfg)

    pd.testing.assert_series_equal(
        res.implied_prior_returns,
        res.posterior_returns,
        check_names=False,
        atol=1e-12,
    )
    assert abs(float(res.optimized_portfolio.weights.sum()) - 1.0) < 1e-6
    assert np.allclose(
        res.optimized_portfolio.weights.to_numpy(),
        prior_w.to_numpy() / (1.0 + cfg.tau) + (1.0 - 1.0 / (1.0 + cfg.tau)) * res.optimized_portfolio.weights.to_numpy(),
        atol=0.06,
    )


def test_absolute_view_converges_monotonically_with_confidence() -> None:
    returns, _ = _make_returns_and_prices(n_days=500, n_assets=8, seed=22)
    target_ticker = returns.columns[0]
    target_return = 0.28
    cfg = BlackLittermanConfig(min_weight=0.0, max_weight=0.25, covariance_shrinkage=None)

    low_conf = compute_black_litterman(
        returns,
        views=[InvestorView(long_asset=target_ticker, expected_return=target_return, confidence=0.20)],
        config=cfg,
    )
    high_conf = compute_black_litterman(
        returns,
        views=[InvestorView(long_asset=target_ticker, expected_return=target_return, confidence=0.95)],
        config=cfg,
    )
    prior_val = float(low_conf.implied_prior_returns.loc[target_ticker])
    low_val = float(low_conf.posterior_returns.loc[target_ticker])
    high_val = float(high_conf.posterior_returns.loc[target_ticker])

    assert abs(high_val - target_return) < abs(low_val - target_return) < abs(prior_val - target_return)


def test_positive_relative_view_tilts_weights_toward_long_asset() -> None:
    returns, _ = _make_returns_and_prices(n_days=600, n_assets=8, seed=44)
    long_t = returns.columns[1]
    short_t = returns.columns[2]
    cfg = BlackLittermanConfig(min_weight=0.0, max_weight=0.25, covariance_shrinkage=None)

    base = compute_black_litterman(returns, views=[], config=cfg)
    tilted = compute_black_litterman(
        returns,
        views=[
            InvestorView(
                long_asset=long_t,
                short_asset=short_t,
                expected_return=0.06,
                confidence=0.80,
            )
        ],
        config=cfg,
    )
    base_spread = float(base.posterior_returns[long_t] - base.posterior_returns[short_t])
    tilted_spread = float(tilted.posterior_returns[long_t] - tilted.posterior_returns[short_t])
    assert tilted_spread > base_spread

    base_w_diff = float(base.optimized_portfolio.weights[long_t] - base.optimized_portfolio.weights[short_t])
    tilted_w_diff = float(tilted.optimized_portfolio.weights[long_t] - tilted.optimized_portfolio.weights[short_t])
    assert tilted_w_diff > base_w_diff

    w = tilted.optimized_portfolio.weights.to_numpy(dtype=float)
    assert abs(float(w.sum()) - 1.0) < 1e-6
    assert float(w.min()) >= -1e-8
    assert float(w.max()) <= cfg.max_weight + 1e-6

    cov_mat = tilted.posterior_covariance.to_numpy(dtype=float)
    assert np.allclose(cov_mat, cov_mat.T, atol=1e-12)
    assert float(np.linalg.eigvalsh(cov_mat).min()) > 0.0


def test_factor_implied_views_and_risk_aversion_estimator() -> None:
    returns, prices = _make_returns_and_prices(n_days=400, n_assets=8, seed=77)
    snap = compute_factor_snapshot(prices, as_of_date=prices.index[-1])
    views = generate_factor_views_from_snapshot(snap, n_pairs=3)
    assert len(views) == 3
    for view in views:
        assert view.is_relative
        assert view.expected_return > 0.0
        assert 0.0 < view.confidence < 1.0

    bl_res = compute_black_litterman(
        returns,
        views=views,
        config=BlackLittermanConfig(min_weight=0.0, max_weight=0.25),
    )
    assert len(bl_res.views_applied) == 3
    assert abs(float(bl_res.optimized_portfolio.weights.sum()) - 1.0) < 1e-6

    bench = returns.mean(axis=1)
    delta = estimate_risk_aversion(bench, risk_free_rate=0.065)
    assert 1.0 <= delta <= 6.0
