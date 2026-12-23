from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.optimizer import (
    OptimizationConstraints,
    compute_efficient_frontier,
    estimate_ledoit_wolf_covariance,
    optimize_max_sharpe,
    optimize_min_variance,
    optimize_risk_parity,
    optimize_target_return,
)


def _make_correlated_returns(n_days: int = 750, n_assets: int = 10, seed: int = 2026) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start="2021-01-01", periods=n_days)
    tickers = [f"NSE{i:02d}.NS" for i in range(n_assets)]
    factor = rng.normal(0.0004, 0.009, size=(n_days, 1))
    betas = np.linspace(0.6, 1.4, n_assets)
    idio_vols = np.linspace(0.007, 0.022, n_assets)
    alphas = np.linspace(0.00005, 0.00055, n_assets)
    returns = factor * betas + rng.normal(0.0, 1.0, size=(n_days, n_assets)) * idio_vols + alphas
    return pd.DataFrame(returns, index=dates, columns=tickers)


def test_ledoit_wolf_shrinkage_is_symmetric_pd_and_bounded() -> None:
    returns = _make_correlated_returns(n_days=120, n_assets=10, seed=17)
    lw = estimate_ledoit_wolf_covariance(returns, trading_days=252)
    assert 0.0 <= lw.shrinkage_intensity <= 1.0
    assert np.allclose(lw.covariance, lw.covariance.T, atol=1e-12)
    eigvals = np.linalg.eigvalsh(lw.covariance)
    assert float(eigvals.min()) > 0.0

    cond_sample = float(np.linalg.cond(lw.sample_covariance))
    cond_shrunk = float(np.linalg.cond(lw.covariance))
    assert cond_shrunk <= cond_sample + 1e-6


def test_weight_conservation_long_only_and_concentration_caps() -> None:
    returns = _make_correlated_returns(n_days=750, n_assets=10, seed=11)
    constraints = OptimizationConstraints(
        min_weight=0.0,
        max_weight=0.15,
        risk_free_rate=0.065,
        covariance_shrinkage=None,
    )
    ef = compute_efficient_frontier(returns, constraints=constraints, n_points=25)
    assert 0.0 <= ef.shrinkage_intensity <= 1.0

    for res in [ef.min_variance, ef.max_sharpe, ef.risk_parity, ef.equal_weight]:
        weights = res.weights.to_numpy(dtype=float)
        assert abs(float(weights.sum()) - 1.0) < 1e-6
        assert float(weights.min()) >= -1e-8
        assert float(weights.max()) <= constraints.max_weight + 1e-6


def test_min_variance_and_max_sharpe_optimality() -> None:
    returns = _make_correlated_returns(n_days=900, n_assets=10, seed=31)
    constraints = OptimizationConstraints(
        min_weight=0.0,
        max_weight=0.20,
        risk_free_rate=0.06,
        covariance_shrinkage=0.0,
    )
    ef = compute_efficient_frontier(returns, constraints=constraints, n_points=20)

    assert ef.min_variance.volatility <= ef.equal_weight.volatility + 1e-6
    assert ef.min_variance.volatility <= ef.max_sharpe.volatility + 1e-6
    assert ef.max_sharpe.sharpe_ratio >= ef.equal_weight.sharpe_ratio - 1e-6
    assert ef.max_sharpe.sharpe_ratio >= ef.min_variance.sharpe_ratio - 1e-6


def test_risk_parity_equalizes_risk_contributions() -> None:
    returns = _make_correlated_returns(n_days=900, n_assets=8, seed=77)
    constraints = OptimizationConstraints(
        min_weight=0.0,
        max_weight=0.50,
        risk_free_rate=0.065,
        covariance_shrinkage=0.0,
    )
    rp = optimize_risk_parity(returns, constraints=constraints)
    rc_frac = rp.risk_contributions / float(rp.risk_contributions.sum())
    target = 1.0 / returns.shape[1]
    assert np.allclose(rc_frac.to_numpy(dtype=float), target, atol=5e-3)


def test_efficient_frontier_monotonicity_and_infeasible_cap_validation() -> None:
    returns = _make_correlated_returns(n_days=600, n_assets=10, seed=5)
    constraints = OptimizationConstraints(min_weight=0.0, max_weight=0.20, risk_free_rate=0.065)
    ef = compute_efficient_frontier(returns, constraints=constraints, n_points=20)
    assert not ef.frontier_points.empty
    vols = ef.frontier_points["volatility"].to_numpy(dtype=float)
    assert np.all(np.diff(vols) >= -1e-4)

    target_mid = 0.5 * (ef.min_variance.expected_return + ef.max_sharpe.expected_return)
    pt = optimize_target_return(returns, target_return=target_mid, constraints=constraints)
    assert abs(float(pt.weights.sum()) - 1.0) < 1e-6

    with pytest.raises(ValueError, match="Infeasible max_weight"):
        optimize_min_variance(
            returns,
            constraints=OptimizationConstraints(min_weight=0.0, max_weight=0.05),
        )
