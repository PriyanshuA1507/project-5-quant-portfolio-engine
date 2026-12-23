from __future__ import annotations

import numpy as np
import pandas as pd

from src.options_hedging import (
    black_scholes_price_and_greeks,
    compute_option_chain_surface,
    simulate_options_hedge_overlay,
    solve_zero_cost_collar_call_strike,
)


def test_black_scholes_put_call_parity_and_greek_bounds() -> None:
    spot, strike, t_yr, rf, vol = 24000.0, 23500.0, 30.0 / 365.0, 0.065, 0.18
    call = black_scholes_price_and_greeks(spot, strike, t_yr, rf, vol, option_type="call")
    put = black_scholes_price_and_greeks(spot, strike, t_yr, rf, vol, option_type="put")

    parity_lhs = call.price - put.price
    parity_rhs = spot - strike * np.exp(-rf * t_yr)
    assert np.isclose(parity_lhs, parity_rhs, atol=1e-8)

    assert 0.0 < call.delta < 1.0
    assert -1.0 < put.delta < 0.0
    assert np.isclose(call.delta - put.delta, 1.0, atol=1e-8)
    assert call.gamma > 0.0 and np.isclose(call.gamma, put.gamma, atol=1e-10)
    assert call.vega_per_1pct > 0.0 and np.isclose(call.vega_per_1pct, put.vega_per_1pct, atol=1e-8)


def test_zero_cost_collar_matches_put_and_call_premiums() -> None:
    spot, k_put, t_yr, rf, vol = 100.0, 95.0, 1.0 / 12.0, 0.065, 0.22
    k_call = solve_zero_cost_collar_call_strike(spot, k_put, t_yr, rf, vol)
    assert k_call > spot

    put_p = black_scholes_price_and_greeks(spot, k_put, t_yr, rf, vol, "put").price
    call_p = black_scholes_price_and_greeks(spot, k_call, t_yr, rf, vol, "call").price
    assert np.isclose(put_p, call_p, atol=1e-4)

    surface = compute_option_chain_surface(spot=24000.0, risk_free_rate=0.065, volatility=0.18)
    assert surface.shape[0] == 35


def test_protective_put_reduces_crash_drawdown() -> None:
    rng = np.random.default_rng(12)
    dates = pd.bdate_range("2020-01-01", periods=300)
    ret = rng.normal(0.0004, 0.011, size=300)
    ret[120:140] = -0.022
    series = pd.Series(ret, index=dates)

    overlay = simulate_options_hedge_overlay(series, put_otm_pct=0.05, risk_free_rate=0.065)
    assert overlay.put_payout_months >= 1
    assert overlay.protective_put_summary.max_drawdown > overlay.unhedged_summary.max_drawdown
    assert overlay.zero_cost_collar_summary.max_drawdown > overlay.unhedged_summary.max_drawdown
