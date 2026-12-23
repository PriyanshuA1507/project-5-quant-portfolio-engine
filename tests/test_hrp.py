from __future__ import annotations

import numpy as np
import pandas as pd

from src.backtester import BacktestConfig, run_backtest
from src.hrp_allocator import (
    compute_hrp_allocation,
    denoise_correlation_marchenko_pastur,
    marchenko_pastur_pdf,
)


def _make_clustered_returns(n_days: int = 800, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2020-01-01", periods=n_days)
    market = rng.normal(0.0004, 0.008, size=(n_days, 1))
    bank_factor = rng.normal(0.0, 0.011, size=(n_days, 1))
    tech_factor = rng.normal(0.0, 0.013, size=(n_days, 1))
    pharma_factor = rng.normal(0.0, 0.009, size=(n_days, 1))

    cols = {
        "BANK1.NS": (market + bank_factor + rng.normal(0.0, 0.004, size=(n_days, 1))).ravel(),
        "BANK2.NS": (market + bank_factor + rng.normal(0.0, 0.004, size=(n_days, 1))).ravel(),
        "BANK3.NS": (market + bank_factor + rng.normal(0.0, 0.004, size=(n_days, 1))).ravel(),
        "TECH1.NS": (market + tech_factor + rng.normal(0.0, 0.005, size=(n_days, 1))).ravel(),
        "TECH2.NS": (market + tech_factor + rng.normal(0.0, 0.005, size=(n_days, 1))).ravel(),
        "TECH3.NS": (market + tech_factor + rng.normal(0.0, 0.005, size=(n_days, 1))).ravel(),
        "PHAR1.NS": (market + pharma_factor + rng.normal(0.0, 0.003, size=(n_days, 1))).ravel(),
        "PHAR2.NS": (market + pharma_factor + rng.normal(0.0, 0.003, size=(n_days, 1))).ravel(),
    }
    return pd.DataFrame(cols, index=dates)


def test_marchenko_pastur_denoising_preserves_trace_unit_diag_and_improves_conditioning() -> None:
    returns = _make_clustered_returns(n_days=600, seed=11)
    rmt = denoise_correlation_marchenko_pastur(returns)

    raw_corr = rmt.raw_correlation.to_numpy(dtype=float)
    den_corr = rmt.denoised_correlation.to_numpy(dtype=float)
    assert np.allclose(np.diag(den_corr), 1.0, atol=1e-10)
    assert np.allclose(den_corr, den_corr.T, atol=1e-12)
    assert float(np.min(np.linalg.eigvalsh(den_corr))) > 0.0
    assert np.isclose(float(np.sum(rmt.denoised_eigenvalues)), float(returns.shape[1]), atol=1e-6)
    assert rmt.n_signal_factors >= 2
    assert float(np.linalg.cond(den_corr)) <= float(np.linalg.cond(raw_corr)) + 1e-6

    grid = np.linspace(rmt.lambda_minus, rmt.lambda_plus, 200)
    pdf = marchenko_pastur_pdf(grid, rmt.aspect_ratio_q)
    integral = float(np.trapezoid(pdf, grid))
    assert abs(integral - 1.0) < 0.05


def test_hrp_weights_obey_simplex_caps_and_quasi_diagonal_clustering() -> None:
    returns = _make_clustered_returns(n_days=700, seed=99)
    hrp = compute_hrp_allocation(returns, max_weight=0.20, use_rmt_denoising=True)

    w = hrp.portfolio.weights.to_numpy(dtype=float)
    assert abs(float(w.sum()) - 1.0) < 1e-6
    assert float(w.min()) >= -1e-8
    assert float(w.max()) <= 0.20 + 1e-6
    assert set(hrp.ordered_tickers) == set(returns.columns)

    ordered = hrp.ordered_tickers
    bank_positions = sorted(ordered.index(t) for t in ("BANK1.NS", "BANK2.NS", "BANK3.NS"))
    assert bank_positions[-1] - bank_positions[0] == 2


def test_walk_forward_hrp_has_no_look_ahead_bias() -> None:
    returns = _make_clustered_returns(n_days=600, seed=7)
    prices = 100.0 * (1.0 + returns).cumprod()
    cfg = BacktestConfig(strategy="walk_forward_hrp", rebalance_frequency="Q", max_weight=0.25)

    base = run_backtest(prices, config=cfg)
    target_dt = base.rebalance_dates[2]
    corrupted = prices.copy()
    corrupted.loc[target_dt:] = corrupted.loc[target_dt:] * 7.5
    perturbed = run_backtest(corrupted, config=cfg)

    pd.testing.assert_series_equal(
        base.weights_history.loc[target_dt],
        perturbed.weights_history.loc[target_dt],
        atol=1e-12,
    )
