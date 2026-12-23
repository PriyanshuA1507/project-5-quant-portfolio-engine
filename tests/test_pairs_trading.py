from __future__ import annotations

import numpy as np
import pandas as pd

from src.pairs_trading import (
    augmented_dickey_fuller_test,
    backtest_kalman_pair,
    estimate_kalman_hedge_ratio,
    scan_cointegrated_pairs,
)


def test_adf_distinguishes_stationary_from_random_walk() -> None:
    rng = np.random.default_rng(42)
    stationary = np.zeros(500, dtype=float)
    for t in range(1, 500):
        stationary[t] = 0.65 * stationary[t - 1] + rng.normal(0.0, 0.5)
    random_walk = np.cumsum(rng.normal(0.0, 1.0, size=500))

    res_stat = augmented_dickey_fuller_test(stationary)
    res_rw = augmented_dickey_fuller_test(random_walk)
    assert res_stat.is_stationary_5pct
    assert not res_rw.is_stationary_5pct
    assert res_stat.adf_statistic < res_rw.adf_statistic


def test_cointegration_scanner_kalman_beta_and_causal_backtest() -> None:
    rng = np.random.default_rng(17)
    n = 500
    dates = pd.bdate_range("2022-01-01", periods=n)
    log_x = np.log(100.0) + np.cumsum(rng.normal(0.0003, 0.012, size=n))
    spread = np.zeros(n, dtype=float)
    for t in range(1, n):
        spread[t] = 0.72 * spread[t - 1] + rng.normal(0.0, 0.015)
    log_y = 0.2 + 1.15 * log_x + spread

    prices = pd.DataFrame(
        {
            "BANKA.NS": np.exp(log_y),
            "BANKB.NS": np.exp(log_x),
        },
        index=dates,
    )
    sector_map = {"BANKA.NS": "Financials", "BANKB.NS": "Financials"}
    pairs = scan_cointegrated_pairs(prices, sector_map=sector_map, same_sector_only=True)
    assert len(pairs) == 1
    assert pairs[0].is_cointegrated_5pct
    assert abs(pairs[0].ols_hedge_ratio - 1.15) < 0.15

    kf_beta, _ = estimate_kalman_hedge_ratio(prices["BANKA.NS"], prices["BANKB.NS"])
    assert abs(float(kf_beta.iloc[-50:].mean()) - 1.15) < 0.20

    bt_base = backtest_kalman_pair(prices["BANKA.NS"], prices["BANKB.NS"], "BANKA.NS", "BANKB.NS")
    assert bt_base.n_trades >= 2

    cutoff_dt = bt_base.position_series.index[150]
    corrupted = prices.copy()
    corrupted.loc[cutoff_dt:] = corrupted.loc[cutoff_dt:] * 5.0
    bt_corr = backtest_kalman_pair(corrupted["BANKA.NS"], corrupted["BANKB.NS"], "BANKA.NS", "BANKB.NS")
    assert bt_base.position_series.loc[cutoff_dt] == bt_corr.position_series.loc[cutoff_dt]
