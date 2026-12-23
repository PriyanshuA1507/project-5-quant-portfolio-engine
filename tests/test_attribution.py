from __future__ import annotations

import numpy as np
import pandas as pd

from src.attribution import (
    compute_brinson_attribution,
    compute_newey_west_alpha_test,
    generate_inr_trade_blotter,
)
from src.backtester import IndianTransactionCostModel


def test_brinson_attribution_reconciles_active_return_exactly() -> None:
    dates = pd.bdate_range("2024-01-01", periods=100)
    prices = pd.DataFrame(
        {
            "BANK1.NS": np.linspace(100.0, 125.0, 100),
            "BANK2.NS": np.linspace(100.0, 108.0, 100),
            "TECH1.NS": np.linspace(200.0, 260.0, 100),
            "TECH2.NS": np.linspace(200.0, 190.0, 100),
            "FMCG1.NS": np.linspace(500.0, 520.0, 100),
        },
        index=dates,
    )
    sector_map = {
        "BANK1.NS": "Financials",
        "BANK2.NS": "Financials",
        "TECH1.NS": "IT Services",
        "TECH2.NS": "IT Services",
        "FMCG1.NS": "Consumer Staples",
    }
    port_w = pd.Series(
        {"BANK1.NS": 0.40, "BANK2.NS": 0.05, "TECH1.NS": 0.40, "TECH2.NS": 0.05, "FMCG1.NS": 0.10}
    )
    bench_w = pd.Series(
        {"BANK1.NS": 0.20, "BANK2.NS": 0.20, "TECH1.NS": 0.20, "TECH2.NS": 0.20, "FMCG1.NS": 0.20}
    )

    res = compute_brinson_attribution(
        prices=prices,
        portfolio_weights=port_w,
        benchmark_weights=bench_w,
        sector_map=sector_map,
        lookback_days=99,
    )
    assert res.reconciliation_error < 1e-10
    assert np.isclose(
        res.total_allocation_effect + res.total_selection_effect + res.total_interaction_effect,
        res.total_active_return,
        atol=1e-10,
    )
    assert res.total_active_return > 0.0
    assert res.total_selection_effect > 0.0


def test_newey_west_hac_alpha_detects_true_alpha_vs_pure_beta() -> None:
    rng = np.random.default_rng(42)
    dates = pd.bdate_range("2020-01-01", periods=1000)
    bench = pd.Series(rng.normal(0.0005, 0.010, size=1000), index=dates)

    true_alpha_port = 0.9 * bench + (0.12 / 252.0) + rng.normal(0.0, 0.002, size=1000)
    res_sig = compute_newey_west_alpha_test(true_alpha_port, bench, risk_free_rate=0.065)
    assert res_sig.is_significant_95
    assert res_sig.hac_t_stat > 3.0
    assert abs(res_sig.beta - 0.9) < 0.05

    pure_beta_port = 1.1 * bench + rng.normal(0.0, 0.002, size=1000)
    res_null = compute_newey_west_alpha_test(pure_beta_port, bench, risk_free_rate=0.065)
    assert not res_null.is_significant_95
    assert abs(res_null.beta - 1.1) < 0.05


def test_inr_trade_blotter_conserves_capital_and_integer_shares() -> None:
    prices = pd.Series(
        {
            "HDFCBANK.NS": 1650.0,
            "TCS.NS": 4120.0,
            "RELIANCE.NS": 1340.0,
            "ITC.NS": 475.0,
        }
    )
    weights = pd.Series(
        {
            "HDFCBANK.NS": 0.30,
            "TCS.NS": 0.25,
            "RELIANCE.NS": 0.25,
            "ITC.NS": 0.20,
        }
    )
    blotter = generate_inr_trade_blotter(
        latest_prices=prices,
        target_weights=weights,
        total_capital=1_000_000.0,
        cost_model=IndianTransactionCostModel(),
    )
    assert np.isclose(blotter.invested_capital + blotter.residual_cash, 1_000_000.0, atol=1e-6)
    assert 0.95 <= blotter.deployment_ratio <= 1.0
    assert blotter.active_positions == 4
    assert (blotter.orders_table["Qty (Shares)"] > 0).all()
    assert blotter.estimated_total_costs > 0.0
    assert np.isclose(
        blotter.estimated_brokerage
        + blotter.estimated_stt
        + blotter.estimated_stamp_and_exchange
        + blotter.estimated_slippage,
        blotter.estimated_total_costs,
        atol=1e-6,
    )
