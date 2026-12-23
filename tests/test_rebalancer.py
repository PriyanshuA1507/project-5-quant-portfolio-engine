from __future__ import annotations

import numpy as np
import pandas as pd

from src.backtester import IndianTransactionCostModel
from src.rebalancer import (
    HoldingPosition,
    IndianTaxRules,
    compute_tax_aware_rebalance_plan,
    optimize_turnover_penalized_portfolio,
)


def test_turnover_penalty_monotonically_reduces_portfolio_churn() -> None:
    rng = np.random.default_rng(51)
    dates = pd.bdate_range("2021-01-01", periods=500)
    tickers = [f"T{i}.NS" for i in range(8)]
    returns = pd.DataFrame(
        {t: rng.normal(0.0002 + i * 0.00012, 0.015, size=500) for i, t in enumerate(tickers)},
        index=dates,
    )
    current_w = pd.Series(1.0 / len(tickers), index=tickers)

    low_pen = optimize_turnover_penalized_portfolio(returns, current_w, turnover_penalty=0.0, max_weight=0.25)
    high_pen = optimize_turnover_penalized_portfolio(returns, current_w, turnover_penalty=0.20, max_weight=0.25)

    assert abs(float(low_pen.portfolio.weights.sum()) - 1.0) < 1e-6
    assert abs(float(high_pen.portfolio.weights.sum()) - 1.0) < 1e-6
    assert high_pen.one_way_turnover <= low_pen.one_way_turnover + 1e-6


def test_indian_stcg_and_ltcg_tax_rebalance_calculations() -> None:
    prices = pd.Series({"A.NS": 1500.0, "B.NS": 2000.0, "C.NS": 500.0})
    holdings = [
        HoldingPosition(ticker="A.NS", quantity=300, avg_buy_price=1000.0, holding_days=200),
        HoldingPosition(ticker="B.NS", quantity=300, avg_buy_price=1000.0, holding_days=450),
    ]
    target_w = pd.Series({"A.NS": 0.10, "B.NS": 0.10, "C.NS": 0.80})

    plan = compute_tax_aware_rebalance_plan(
        latest_prices=prices,
        current_holdings=holdings,
        target_weights=target_w,
        cash_infusion=100_000.0,
        cost_model=IndianTransactionCostModel(),
        tax_rules=IndianTaxRules(stcg_rate=0.20, ltcg_rate=0.125, ltcg_annual_exemption_inr=125_000.0),
    )
    assert plan.realized_stcg > 0.0
    assert plan.realized_ltcg > 125_000.0
    assert np.isclose(plan.estimated_stcg_tax, plan.realized_stcg * 0.20, atol=1e-6)
    assert np.isclose(plan.estimated_ltcg_tax, (plan.realized_ltcg - 125_000.0) * 0.125, atol=1e-6)
    assert np.isclose(plan.estimated_total_tax, plan.estimated_stcg_tax + plan.estimated_ltcg_tax, atol=1e-6)
    assert plan.total_buy_value > 0.0 and plan.total_sell_value > 0.0
