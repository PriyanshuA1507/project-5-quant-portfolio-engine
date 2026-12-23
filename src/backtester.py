from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src.factor_engine import FactorSnapshot, FactorWeights, compute_factor_snapshot
from src.hrp_allocator import compute_hrp_allocation
from src.optimizer import (
    OptimizationConstraints,
    optimize_max_sharpe,
    optimize_min_variance,
    optimize_risk_parity,
)
from src.risk_analytics import PerformanceSummary, compute_performance_summary


@dataclass(frozen=True)
class IndianTransactionCostModel:
    brokerage_bps: float = 3.0
    stt_bps: float = 10.0
    exchange_sebi_gst_bps: float = 1.5
    stamp_duty_buy_bps: float = 1.5
    slippage_bps: float = 5.0

    @property
    def buy_cost_rate(self) -> float:
        return (
            self.brokerage_bps
            + self.stt_bps
            + self.exchange_sebi_gst_bps
            + self.stamp_duty_buy_bps
            + self.slippage_bps
        ) / 10000.0

    @property
    def sell_cost_rate(self) -> float:
        return (
            self.brokerage_bps
            + self.stt_bps
            + self.exchange_sebi_gst_bps
            + self.slippage_bps
        ) / 10000.0

    def compute_rebalance_cost(
        self,
        previous_weights: np.ndarray,
        target_weights: np.ndarray,
    ) -> tuple[float, float]:
        delta = target_weights - previous_weights
        buys = float(np.sum(np.maximum(delta, 0.0)))
        sells = float(np.sum(np.maximum(-delta, 0.0)))
        one_way_turnover = 0.5 * (buys + sells)
        total_cost = buys * self.buy_cost_rate + sells * self.sell_cost_rate
        return one_way_turnover, total_cost


@dataclass(frozen=True)
class BacktestConfig:
    strategy: str = "multi_factor"
    rebalance_frequency: str = "Q"
    top_n: int = 10
    weighting_method: str = "equal"
    max_weight: float = 0.15
    lookback_days: int = 252
    volatility_window: int = 126
    risk_free_rate: float = 0.065
    cost_model: IndianTransactionCostModel = field(default_factory=IndianTransactionCostModel)
    factor_weights: FactorWeights = field(default_factory=FactorWeights)
    allow_fundamental_proxies: bool = True
    target_volatility: float | None = None
    vol_target_window: int = 21
    min_equity_exposure: float = 0.25


@dataclass(frozen=True)
class BacktestResult:
    strategy: str
    gross_returns: pd.Series
    net_returns: pd.Series
    gross_equity_curve: pd.Series
    net_equity_curve: pd.Series
    benchmark_returns: pd.Series | None
    benchmark_equity_curve: pd.Series | None
    weights_history: pd.DataFrame
    equity_exposure_series: pd.Series
    rebalance_dates: list[pd.Timestamp]
    turnover_series: pd.Series
    transaction_costs_series: pd.Series
    gross_summary: PerformanceSummary
    net_summary: PerformanceSummary
    benchmark_summary: PerformanceSummary | None
    latest_factor_snapshot: FactorSnapshot | None


def _identify_rebalance_indices(dates: pd.DatetimeIndex, start_idx: int, frequency: str) -> set[int]:
    freq = frequency.upper()
    if freq not in {"M", "Q"}:
        raise ValueError("rebalance_frequency must be 'M' (monthly) or 'Q' (quarterly).")
    rebalance_indices: set[int] = {start_idx}
    prev_period = (dates[start_idx].year, dates[start_idx].month if freq == "M" else (dates[start_idx].month - 1) // 3)
    for idx in range(start_idx + 1, len(dates)):
        dt = dates[idx]
        curr_period = (dt.year, dt.month if freq == "M" else (dt.month - 1) // 3)
        if curr_period != prev_period:
            rebalance_indices.add(idx)
            prev_period = curr_period
    return rebalance_indices


def _select_strategy_scores(snapshot: FactorSnapshot, strategy: str) -> pd.Series:
    key = strategy.lower()
    if key == "momentum":
        return snapshot.z_scores["momentum"]
    if key == "low_volatility":
        return snapshot.z_scores["low_volatility"]
    if key == "value":
        return snapshot.z_scores["value"]
    if key == "quality":
        return snapshot.z_scores["quality"]
    if key == "multi_factor":
        return snapshot.composite_score
    raise ValueError(f"Unsupported strategy '{strategy}'.")


def _compute_target_weights(
    causal_prices: pd.DataFrame,
    fundamentals: pd.DataFrame | None,
    decision_date: pd.Timestamp,
    config: BacktestConfig,
) -> tuple[np.ndarray, FactorSnapshot | None]:
    tickers = list(causal_prices.columns)
    n_universe = len(tickers)
    latest_valid = causal_prices.iloc[-1].notna()
    available_tickers = [t for t in tickers if bool(latest_valid[t])]
    if not available_tickers:
        return np.zeros(n_universe, dtype=float), None

    strategy_key = config.strategy.lower()
    if strategy_key == "equal_weight":
        w_series = pd.Series(0.0, index=tickers, dtype=float)
        w_series.loc[available_tickers] = 1.0 / len(available_tickers)
        return w_series.to_numpy(dtype=float), None

    if strategy_key in {
        "walk_forward_min_variance",
        "walk_forward_max_sharpe",
        "walk_forward_risk_parity",
        "walk_forward_hrp",
    }:
        sub_returns = causal_prices[available_tickers].iloc[-(config.lookback_days + 1) :].pct_change(fill_method=None).iloc[1:].dropna(how="any")
        effective_cap = max(config.max_weight, 1.0 / max(len(available_tickers), 1) + 1e-6)
        opt_cfg = OptimizationConstraints(
            min_weight=0.0,
            max_weight=min(1.0, effective_cap),
            risk_free_rate=config.risk_free_rate,
        )
        if sub_returns.shape[0] >= 30 and len(available_tickers) >= 2:
            if strategy_key == "walk_forward_min_variance":
                opt_w = optimize_min_variance(sub_returns, opt_cfg).weights
            elif strategy_key == "walk_forward_max_sharpe":
                opt_w = optimize_max_sharpe(sub_returns, opt_cfg).weights
            elif strategy_key == "walk_forward_hrp":
                opt_w = compute_hrp_allocation(
                    sub_returns,
                    risk_free_rate=config.risk_free_rate,
                    min_weight=0.0,
                    max_weight=min(1.0, effective_cap),
                ).portfolio.weights
            else:
                opt_w = optimize_risk_parity(sub_returns, opt_cfg).weights
            full_w = pd.Series(0.0, index=tickers, dtype=float)
            full_w.loc[opt_w.index] = opt_w
            return (full_w / full_w.sum()).to_numpy(dtype=float), None
        w_series = pd.Series(0.0, index=tickers, dtype=float)
        w_series.loc[available_tickers] = 1.0 / len(available_tickers)
        return w_series.to_numpy(dtype=float), None

    snapshot = compute_factor_snapshot(
        prices=causal_prices,
        as_of_date=decision_date,
        fundamentals=fundamentals,
        factor_weights=config.factor_weights,
        momentum_lookback=config.lookback_days,
        volatility_window=config.volatility_window,
        allow_fundamental_proxies=config.allow_fundamental_proxies,
    )
    scores = _select_strategy_scores(snapshot, config.strategy).dropna()
    scores = scores.loc[scores.index.intersection(available_tickers)]
    if scores.empty:
        w_series = pd.Series(0.0, index=tickers, dtype=float)
        w_series.loc[available_tickers] = 1.0 / len(available_tickers)
        return w_series.to_numpy(dtype=float), snapshot

    n_select = min(config.top_n, len(scores))
    selected = scores.sort_values(ascending=False).iloc[:n_select]
    selected_tickers = list(selected.index)

    method = config.weighting_method.lower()
    effective_cap = max(config.max_weight, 1.0 / max(n_select, 1) + 1e-6)
    sub_weights = pd.Series(1.0 / n_select, index=selected_tickers, dtype=float)

    if method == "rank":
        ranks = np.arange(n_select, 0, -1, dtype=float)
        sub_weights = pd.Series(ranks / ranks.sum(), index=selected_tickers, dtype=float)
    elif method == "inverse_volatility":
        sub_returns = causal_prices[selected_tickers].iloc[-(config.volatility_window + 1) :].pct_change(fill_method=None).iloc[1:]
        vols = sub_returns.std(ddof=1).replace(0.0, np.nan)
        if vols.notna().all():
            inv = 1.0 / vols
            sub_weights = inv / inv.sum()
    elif method in {"max_sharpe", "min_variance", "risk_parity"}:
        sub_returns = causal_prices[selected_tickers].iloc[-(config.lookback_days + 1) :].pct_change(fill_method=None).iloc[1:].dropna(how="any")
        if sub_returns.shape[0] >= 30 and len(selected_tickers) >= 2:
            opt_cfg = OptimizationConstraints(
                min_weight=0.0,
                max_weight=min(1.0, effective_cap),
                risk_free_rate=config.risk_free_rate,
            )
            if method == "max_sharpe":
                sub_weights = optimize_max_sharpe(sub_returns, opt_cfg).weights
            elif method == "min_variance":
                sub_weights = optimize_min_variance(sub_returns, opt_cfg).weights
            else:
                sub_weights = optimize_risk_parity(sub_returns, opt_cfg).weights

    if float(sub_weights.max()) > effective_cap:
        arr = sub_weights.to_numpy(dtype=float)
        for _ in range(30):
            over = arr > effective_cap
            if not np.any(over):
                break
            excess = float(np.sum(arr[over] - effective_cap))
            arr[over] = effective_cap
            under = arr < effective_cap - 1e-12
            if not np.any(under):
                break
            arr[under] += excess * (arr[under] / arr[under].sum())
        sub_weights = pd.Series(arr / arr.sum(), index=selected_tickers, dtype=float)

    full_weights = pd.Series(0.0, index=tickers, dtype=float)
    full_weights.loc[selected_tickers] = sub_weights.loc[selected_tickers]
    total_w = float(full_weights.sum())
    if total_w > 0.0:
        full_weights = full_weights / total_w
    return full_weights.to_numpy(dtype=float), snapshot


def run_backtest(
    prices: pd.DataFrame,
    benchmark_prices: pd.Series | None = None,
    fundamentals: pd.DataFrame | None = None,
    config: BacktestConfig | None = None,
) -> BacktestResult:
    cfg = config or BacktestConfig()
    ordered_prices = prices.sort_index().ffill()
    warmup_idx = cfg.lookback_days + 1
    if ordered_prices.shape[0] <= warmup_idx + 5:
        raise ValueError(
            f"Price history ({ordered_prices.shape[0]} rows) must exceed lookback_days + 6 ({warmup_idx + 5})."
        )

    asset_returns = ordered_prices.pct_change(fill_method=None).fillna(0.0)
    dates = ordered_prices.index
    tickers = list(ordered_prices.columns)
    n_assets = len(tickers)

    rebalance_indices = _identify_rebalance_indices(dates, warmup_idx, cfg.rebalance_frequency)
    active_dates = dates[warmup_idx:]
    n_active = len(active_dates)

    gross_ret_arr = np.zeros(n_active, dtype=float)
    net_ret_arr = np.zeros(n_active, dtype=float)
    turnover_arr = np.zeros(n_active, dtype=float)
    cost_arr = np.zeros(n_active, dtype=float)
    exposure_arr = np.ones(n_active, dtype=float)
    weights_matrix = np.zeros((n_active, n_assets), dtype=float)

    current_weights = np.zeros(n_assets, dtype=float)
    rebalance_dates: list[pd.Timestamp] = []
    latest_snapshot: FactorSnapshot | None = None
    daily_rf = (1.0 + cfg.risk_free_rate) ** (1.0 / 252.0) - 1.0
    unscaled_equity_returns: list[float] = []

    for step, idx in enumerate(range(warmup_idx, len(dates))):
        current_date = pd.Timestamp(dates[idx])
        cost_today = 0.0
        turnover_today = 0.0

        if idx in rebalance_indices:
            decision_date = pd.Timestamp(dates[idx - 1])
            causal_prices = ordered_prices.iloc[:idx]
            target_weights, snapshot = _compute_target_weights(
                causal_prices=causal_prices,
                fundamentals=fundamentals,
                decision_date=decision_date,
                config=cfg,
            )
            turnover_today, cost_today = cfg.cost_model.compute_rebalance_cost(
                previous_weights=current_weights,
                target_weights=target_weights,
            )
            current_weights = target_weights
            rebalance_dates.append(current_date)
            if snapshot is not None:
                latest_snapshot = snapshot

        equity_exposure = 1.0
        if cfg.target_volatility is not None and cfg.target_volatility > 0.0:
            if len(unscaled_equity_returns) >= cfg.vol_target_window:
                trailing_vol = float(
                    np.std(unscaled_equity_returns[-cfg.vol_target_window :], ddof=1) * np.sqrt(252.0)
                )
            else:
                trailing_returns = asset_returns.iloc[max(1, idx - cfg.vol_target_window) : idx].to_numpy(dtype=float) @ current_weights
                trailing_vol = float(np.std(trailing_returns, ddof=1) * np.sqrt(252.0)) if trailing_returns.size > 1 else cfg.target_volatility
            if trailing_vol > 1e-12:
                equity_exposure = float(np.clip(cfg.target_volatility / trailing_vol, cfg.min_equity_exposure, 1.0))

        weights_matrix[step] = current_weights
        exposure_arr[step] = equity_exposure
        day_asset_ret = asset_returns.iloc[idx].to_numpy(dtype=float)
        raw_equity_r = float(current_weights @ day_asset_ret)
        unscaled_equity_returns.append(raw_equity_r)

        gross_r = equity_exposure * raw_equity_r + (1.0 - equity_exposure) * daily_rf
        net_r = (1.0 + gross_r) * (1.0 - equity_exposure * cost_today) - 1.0

        gross_ret_arr[step] = gross_r
        net_ret_arr[step] = net_r
        turnover_arr[step] = turnover_today * equity_exposure
        cost_arr[step] = cost_today * equity_exposure

        denom = 1.0 + raw_equity_r
        if denom > 1e-12:
            current_weights = current_weights * (1.0 + day_asset_ret) / denom

    gross_returns = pd.Series(gross_ret_arr, index=active_dates, name=f"{cfg.strategy}_gross")
    net_returns = pd.Series(net_ret_arr, index=active_dates, name=f"{cfg.strategy}_net")
    gross_equity = (1.0 + gross_returns).cumprod()
    net_equity = (1.0 + net_returns).cumprod()
    weights_history = pd.DataFrame(weights_matrix, index=active_dates, columns=tickers)
    exposure_series = pd.Series(exposure_arr, index=active_dates, name="equity_exposure")
    turnover_series = pd.Series(turnover_arr, index=active_dates, name="turnover")
    transaction_costs_series = pd.Series(cost_arr, index=active_dates, name="transaction_cost")

    bench_returns: pd.Series | None = None
    bench_equity: pd.Series | None = None
    bench_summary: PerformanceSummary | None = None
    if benchmark_prices is not None and not benchmark_prices.dropna().empty:
        aligned_bench = benchmark_prices.sort_index().reindex(ordered_prices.index).ffill()
        bench_returns = aligned_bench.pct_change(fill_method=None).reindex(active_dates).fillna(0.0)
        bench_returns.name = "Nifty 50"
        bench_equity = (1.0 + bench_returns).cumprod()
        bench_summary = compute_performance_summary(
            bench_returns,
            benchmark_returns=None,
            risk_free_rate=cfg.risk_free_rate,
        )

    gross_summary = compute_performance_summary(
        gross_returns,
        benchmark_returns=bench_returns,
        risk_free_rate=cfg.risk_free_rate,
    )
    net_summary = compute_performance_summary(
        net_returns,
        benchmark_returns=bench_returns,
        risk_free_rate=cfg.risk_free_rate,
    )

    return BacktestResult(
        strategy=cfg.strategy,
        gross_returns=gross_returns,
        net_returns=net_returns,
        gross_equity_curve=gross_equity,
        net_equity_curve=net_equity,
        benchmark_returns=bench_returns,
        benchmark_equity_curve=bench_equity,
        weights_history=weights_history,
        equity_exposure_series=exposure_series,
        rebalance_dates=rebalance_dates,
        turnover_series=turnover_series,
        transaction_costs_series=transaction_costs_series,
        gross_summary=gross_summary,
        net_summary=net_summary,
        benchmark_summary=bench_summary,
        latest_factor_snapshot=latest_snapshot,
    )


def compare_strategies(
    prices: pd.DataFrame,
    benchmark_prices: pd.Series | None = None,
    fundamentals: pd.DataFrame | None = None,
    strategies: tuple[str, ...] = (
        "multi_factor",
        "momentum",
        "low_volatility",
        "value",
        "quality",
        "equal_weight",
    ),
    base_config: BacktestConfig | None = None,
) -> dict[str, BacktestResult]:
    template = base_config or BacktestConfig()
    results: dict[str, BacktestResult] = {}
    for strat in strategies:
        cfg = BacktestConfig(
            strategy=strat,
            rebalance_frequency=template.rebalance_frequency,
            top_n=template.top_n,
            weighting_method=template.weighting_method,
            max_weight=template.max_weight,
            lookback_days=template.lookback_days,
            volatility_window=template.volatility_window,
            risk_free_rate=template.risk_free_rate,
            cost_model=template.cost_model,
            factor_weights=template.factor_weights,
            allow_fundamental_proxies=template.allow_fundamental_proxies,
            target_volatility=template.target_volatility,
            vol_target_window=template.vol_target_window,
            min_equity_exposure=template.min_equity_exposure,
        )
        results[strat] = run_backtest(
            prices=prices,
            benchmark_prices=benchmark_prices,
            fundamentals=fundamentals,
            config=cfg,
        )
    return results
