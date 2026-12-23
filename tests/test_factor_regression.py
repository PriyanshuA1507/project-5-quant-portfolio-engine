from __future__ import annotations

import numpy as np
import pandas as pd

from src.factor_regression import (
    compute_fractional_kelly_allocation,
    run_multifactor_style_regression,
)


def test_multifactor_regression_recovers_exact_factor_betas() -> None:
    rng = np.random.default_rng(33)
    n = 600
    dates = pd.bdate_range("2021-01-01", periods=n)
    factors = pd.DataFrame(
        {
            "MKT_RF": rng.normal(0.0004, 0.010, size=n),
            "MOM": rng.normal(0.0002, 0.006, size=n),
            "VALUE": rng.normal(0.0001, 0.005, size=n),
        },
        index=dates,
    )
    rf = 0.065
    daily_rf = (1.0 + rf) ** (1.0 / 252.0) - 1.0
    port = (
        daily_rf
        + (0.08 / 252.0)
        + 0.95 * factors["MKT_RF"]
        + 0.45 * factors["MOM"]
        - 0.25 * factors["VALUE"]
        + rng.normal(0.0, 0.0004, size=n)
    )

    res = run_multifactor_style_regression(port, factors, risk_free_rate=rf)
    assert res.r_squared > 0.95
    assert abs(res.annualized_alpha - 0.08) < 0.02
    assert res.alpha_hac_t_stat > 2.5

    betas = res.factor_loadings.set_index("Factor")["Beta Exposure"]
    assert abs(float(betas["MKT_RF"]) - 0.95) < 0.03
    assert abs(float(betas["MOM"]) - 0.45) < 0.04
    assert abs(float(betas["VALUE"]) + 0.25) < 0.04
    assert not res.rolling_betas.empty


def test_fractional_kelly_bounds_and_comparison_table() -> None:
    rng = np.random.default_rng(77)
    dates = pd.bdate_range("2021-01-01", periods=500)
    returns = pd.DataFrame(
        {
            f"S{i}.NS": rng.normal(0.0003 + i * 0.0001, 0.014, size=500)
            for i in range(6)
        },
        index=dates,
    )
    kelly = compute_fractional_kelly_allocation(returns, kelly_fraction=0.5, max_weight=0.25)
    assert float(kelly.weights.min()) >= -1e-9
    assert float(kelly.weights.max()) <= 0.25 + 1e-6
    assert 0.0 < kelly.gross_leverage <= 1.0 + 1e-6
    assert kelly.comparison_table.shape[0] == 4
