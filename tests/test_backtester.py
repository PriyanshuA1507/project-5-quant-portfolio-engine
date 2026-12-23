from __future__ import annotations

from datetime import timedelta

import numpy as np
import pandas as pd
import pytest

from src.backtester import (
    BacktestConfig,
    IndianTransactionCostModel,
    compare_strategies,
    run_backtest,
)
from src.factor_engine import compute_factor_ic_report, compute_factor_snapshot


def _make_synthetic_market(
    n_days: int = 800,
    n_assets: int = 12,
    seed: int = 123,
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start="2020-01-01", periods=n_days)
    tickers = [f"STOCK{i:02d}.NS" for i in range(n_assets)]
    drifts = np.linspace(0.0001, 0.0008, n_assets)
    vols = np.linspace(0.010, 0.025, n_assets)
    market_shock = rng.normal(0.0004, 0.010, size=(n_days, 1))
    idio = rng.normal(0.0, 1.0, size=(n_days, n_assets)) * vols
    daily_returns = market_shock * 0.7 + idio + drifts
    prices_arr = 100.0 * np.cumprod(1.0 + daily_returns, axis=0)
    prices = pd.DataFrame(prices_arr, index=dates, columns=tickers)

    bench_ret = market_shock.ravel() + rng.normal(0.0, 0.003, size=n_days)
    benchmark = pd.Series(10000.0 * np.cumprod(1.0 + bench_ret), index=dates, name="^NSEI")

    fund_rows: list[dict[str, object]] = []
    for year in [2020, 2021, 2022]:
        fiscal_dt = pd.Timestamp(f"{year}-03-31")
        avail_dt = fiscal_dt + timedelta(days=90)
        for idx, ticker in enumerate(tickers):
            eps = 5.0 + idx * 1.5 + (year - 2020) * 0.8
            roe = 0.08 + idx * 0.015
            fund_rows.append(
                {
                    "ticker": ticker,
                    "fiscal_date": fiscal_dt,
                    "available_date": avail_dt,
                    "net_income": eps * 1e7,
                    "stockholders_equity": (eps * 1e7) / roe,
                    "shares_outstanding": 1e7,
                    "roe": roe,
                    "trailing_eps": eps,
                    "fetched_at": "2026-01-01T00:00:00+00:00",
                }
            )
    fundamentals = pd.DataFrame(fund_rows)
    return prices, benchmark, fundamentals


@pytest.mark.parametrize(
    "strategy",
    [
        "momentum",
        "low_volatility",
        "value",
        "quality",
        "multi_factor",
        "walk_forward_min_variance",
        "walk_forward_risk_parity",
    ],
)
def test_no_look_ahead_bias_on_rebalance_weights(strategy: str) -> None:
    prices, benchmark, fundamentals = _make_synthetic_market(n_days=750, n_assets=12, seed=7)
    cfg = BacktestConfig(
        strategy=strategy,
        rebalance_frequency="Q",
        top_n=6,
        weighting_method="rank",
        max_weight=0.25,
    )
    baseline = run_backtest(prices, benchmark_prices=benchmark, fundamentals=fundamentals, config=cfg)
    assert len(baseline.rebalance_dates) >= 4

    target_rebalance_date = baseline.rebalance_dates[2]
    perturbed_prices = prices.copy()
    perturbed_prices.loc[target_rebalance_date:] = perturbed_prices.loc[target_rebalance_date:] * 9.5

    perturbed_fundamentals = fundamentals.copy()
    future_mask = perturbed_fundamentals["available_date"] >= target_rebalance_date
    perturbed_fundamentals.loc[future_mask, "trailing_eps"] = 999999.0
    perturbed_fundamentals.loc[future_mask, "roe"] = 9.99

    perturbed = run_backtest(
        perturbed_prices,
        benchmark_prices=benchmark,
        fundamentals=perturbed_fundamentals,
        config=cfg,
    )

    pd.testing.assert_series_equal(
        baseline.weights_history.loc[target_rebalance_date],
        perturbed.weights_history.loc[target_rebalance_date],
        rtol=0.0,
        atol=1e-12,
    )


def test_factor_snapshot_strictly_ignores_future_dates() -> None:
    prices, _, fundamentals = _make_synthetic_market(n_days=400, n_assets=10, seed=19)
    cutoff = prices.index[300]
    snap_clean = compute_factor_snapshot(prices, as_of_date=cutoff, fundamentals=fundamentals)

    corrupted = prices.copy()
    corrupted.iloc[301:] = corrupted.iloc[301:] * 50.0
    snap_corrupted = compute_factor_snapshot(corrupted, as_of_date=cutoff, fundamentals=fundamentals)

    pd.testing.assert_frame_equal(snap_clean.raw_factors, snap_corrupted.raw_factors)
    pd.testing.assert_series_equal(snap_clean.composite_score, snap_corrupted.composite_score)


def test_gross_cagr_exceeds_net_cagr_under_positive_turnover() -> None:
    prices, benchmark, fundamentals = _make_synthetic_market(n_days=800, n_assets=12, seed=42)
    cfg = BacktestConfig(
        strategy="momentum",
        rebalance_frequency="M",
        top_n=5,
        cost_model=IndianTransactionCostModel(
            brokerage_bps=3.0,
            stt_bps=10.0,
            exchange_sebi_gst_bps=1.5,
            stamp_duty_buy_bps=1.5,
            slippage_bps=5.0,
        ),
    )
    res = run_backtest(prices, benchmark_prices=benchmark, fundamentals=fundamentals, config=cfg)
    assert float(res.turnover_series.sum()) > 0.0
    assert float(res.transaction_costs_series.sum()) > 0.0
    assert res.gross_summary.cagr > res.net_summary.cagr
    assert float(res.gross_equity_curve.iloc[-1]) > float(res.net_equity_curve.iloc[-1])


def test_zero_transaction_cost_matches_gross_and_net() -> None:
    prices, benchmark, fundamentals = _make_synthetic_market(n_days=600, n_assets=10, seed=55)
    zero_costs = IndianTransactionCostModel(
        brokerage_bps=0.0,
        stt_bps=0.0,
        exchange_sebi_gst_bps=0.0,
        stamp_duty_buy_bps=0.0,
        slippage_bps=0.0,
    )
    cfg = BacktestConfig(strategy="multi_factor", rebalance_frequency="Q", top_n=5, cost_model=zero_costs)
    res = run_backtest(prices, benchmark_prices=benchmark, fundamentals=fundamentals, config=cfg)
    assert np.isclose(res.gross_summary.cagr, res.net_summary.cagr, atol=1e-12)
    pd.testing.assert_series_equal(res.gross_returns, res.net_returns, check_names=False)


def test_causal_volatility_targeting_reduces_volatility_without_look_ahead() -> None:
    prices, benchmark, fundamentals = _make_synthetic_market(n_days=700, n_assets=10, seed=61)
    unscaled = run_backtest(
        prices,
        benchmark_prices=benchmark,
        fundamentals=fundamentals,
        config=BacktestConfig(strategy="multi_factor", target_volatility=None),
    )
    targeted = run_backtest(
        prices,
        benchmark_prices=benchmark,
        fundamentals=fundamentals,
        config=BacktestConfig(strategy="multi_factor", target_volatility=0.10, min_equity_exposure=0.25),
    )
    assert targeted.net_summary.annualized_volatility < unscaled.net_summary.annualized_volatility
    assert float(targeted.equity_exposure_series.min()) >= 0.25 - 1e-12
    assert float(targeted.equity_exposure_series.max()) <= 1.0 + 1e-12

    check_date = targeted.net_returns.index[120]
    perturbed = prices.copy()
    perturbed.loc[check_date:] = perturbed.loc[check_date:] * 4.0
    targeted_perturbed = run_backtest(
        perturbed,
        benchmark_prices=benchmark,
        fundamentals=fundamentals,
        config=BacktestConfig(strategy="multi_factor", target_volatility=0.10, min_equity_exposure=0.25),
    )
    assert np.isclose(
        float(targeted.equity_exposure_series.loc[check_date]),
        float(targeted_perturbed.equity_exposure_series.loc[check_date]),
        atol=1e-12,
    )


def test_factor_ic_report_detects_monotonic_momentum_signal() -> None:
    dates = pd.bdate_range("2020-01-01", periods=420)
    n_assets = 8
    tickers = [f"TREND{i}.NS" for i in range(n_assets)]
    drifts = np.linspace(0.0001, 0.0015, n_assets)
    t_grid = np.arange(len(dates))[:, None]
    prices = pd.DataFrame(100.0 * np.exp(t_grid * drifts[None, :]), index=dates, columns=tickers)

    report = compute_factor_ic_report(prices, forward_days=21, step_days=21, lookback_days=252)
    mom_row = report.summary[report.summary["Factor"] == "momentum"].iloc[0]
    assert float(mom_row["Mean Rank IC"]) > 0.99
    assert int(mom_row["Observations"]) >= 5


def test_weights_sum_to_one_and_compare_strategies_runs_cleanly() -> None:
    prices, benchmark, fundamentals = _make_synthetic_market(n_days=600, n_assets=10, seed=99)
    results = compare_strategies(
        prices=prices,
        benchmark_prices=benchmark,
        fundamentals=fundamentals,
        base_config=BacktestConfig(rebalance_frequency="Q", top_n=5, max_weight=0.25),
    )
    assert set(results.keys()) == {
        "multi_factor",
        "momentum",
        "low_volatility",
        "value",
        "quality",
        "equal_weight",
    }
    for res in results.values():
        row_sums = res.weights_history.sum(axis=1)
        assert np.allclose(row_sums.to_numpy(), 1.0, atol=1e-6)
        assert (res.weights_history.to_numpy() >= -1e-9).all()
