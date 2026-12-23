from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class FactorWeights:
    momentum: float = 0.25
    low_volatility: float = 0.25
    value: float = 0.25
    quality: float = 0.25

    def as_dict(self) -> dict[str, float]:
        return {
            "momentum": self.momentum,
            "low_volatility": self.low_volatility,
            "value": self.value,
            "quality": self.quality,
        }


@dataclass(frozen=True)
class FactorSnapshot:
    as_of_date: pd.Timestamp
    raw_factors: pd.DataFrame
    z_scores: pd.DataFrame
    percentile_ranks: pd.DataFrame
    composite_score: pd.Series


def cross_sectional_zscore(series: pd.Series, clip_limit: float = 3.0) -> pd.Series:
    valid = series.dropna()
    if valid.shape[0] < 2:
        return pd.Series(np.nan, index=series.index, dtype=float)
    std_val = float(valid.std(ddof=1))
    if std_val <= 1e-12:
        return pd.Series(0.0, index=series.index, dtype=float).where(series.notna())
    mean_val = float(valid.mean())
    z = (series - mean_val) / std_val
    return z.clip(lower=-clip_limit, upper=clip_limit)


def cross_sectional_rank(series: pd.Series) -> pd.Series:
    return series.rank(pct=True, ascending=True)


def compute_momentum_12_1(
    prices: pd.DataFrame,
    lookback_days: int = 252,
    skip_days: int = 21,
) -> pd.Series:
    if prices.shape[0] <= lookback_days or lookback_days <= skip_days:
        return pd.Series(np.nan, index=prices.columns, dtype=float)
    end_prices = prices.iloc[-(skip_days + 1)]
    start_prices = prices.iloc[-(lookback_days + 1)]
    valid = (start_prices > 0.0) & (end_prices > 0.0)
    momentum = (end_prices / start_prices) - 1.0
    return momentum.where(valid)


def compute_low_volatility(
    prices: pd.DataFrame,
    window_days: int = 126,
    trading_days: int = 252,
) -> pd.Series:
    if prices.shape[0] < window_days + 1:
        return pd.Series(np.nan, index=prices.columns, dtype=float)
    recent_returns = prices.iloc[-(window_days + 1) :].pct_change(fill_method=None).iloc[1:]
    min_obs = max(20, int(window_days * 0.7))
    counts = recent_returns.notna().sum()
    ann_vol = recent_returns.std(ddof=1) * np.sqrt(trading_days)
    ann_vol = ann_vol.where((counts >= min_obs) & (ann_vol > 0.0))
    return -ann_vol


def _latest_point_in_time_fundamentals(
    fundamentals: pd.DataFrame | None,
    tickers: pd.Index,
    as_of_date: pd.Timestamp,
) -> pd.DataFrame:
    if fundamentals is None or fundamentals.empty:
        return pd.DataFrame(index=tickers)
    eligible = fundamentals.copy()
    eligible["available_date"] = pd.to_datetime(eligible["available_date"])
    eligible = eligible[eligible["available_date"] <= as_of_date]
    if eligible.empty:
        return pd.DataFrame(index=tickers)
    latest = (
        eligible.sort_values(["ticker", "available_date"])
        .groupby("ticker", as_index=True)
        .last()
    )
    return latest.reindex(tickers)


def compute_value_earnings_yield(
    prices: pd.DataFrame,
    fundamentals: pd.DataFrame | None,
    as_of_date: pd.Timestamp,
    allow_price_proxy: bool = True,
) -> pd.Series:
    latest_prices = prices.iloc[-1]
    scores = pd.Series(np.nan, index=prices.columns, dtype=float)
    pit_fund = _latest_point_in_time_fundamentals(fundamentals, prices.columns, as_of_date)
    if not pit_fund.empty and "trailing_eps" in pit_fund.columns:
        eps = pd.to_numeric(pit_fund["trailing_eps"], errors="coerce")
        valid = eps.notna() & latest_prices.notna() & (latest_prices > 0.0)
        scores.loc[valid] = (eps / latest_prices).loc[valid]
    if allow_price_proxy and scores.isna().any() and prices.shape[0] > 252:
        proxy_window = min(756, prices.shape[0] - 1)
        past_prices = prices.iloc[-(proxy_window + 1)]
        ratio = latest_prices / past_prices
        proxy_value = -(ratio - 1.0)
        missing_mask = scores.isna() & ratio.notna() & (past_prices > 0.0)
        scores.loc[missing_mask] = proxy_value.loc[missing_mask]
    return scores


def compute_quality_roe(
    prices: pd.DataFrame,
    fundamentals: pd.DataFrame | None,
    as_of_date: pd.Timestamp,
    allow_return_stability_proxy: bool = True,
) -> pd.Series:
    scores = pd.Series(np.nan, index=prices.columns, dtype=float)
    pit_fund = _latest_point_in_time_fundamentals(fundamentals, prices.columns, as_of_date)
    if not pit_fund.empty and "roe" in pit_fund.columns:
        roe = pd.to_numeric(pit_fund["roe"], errors="coerce")
        scores.loc[roe.notna()] = roe.loc[roe.notna()]
    if allow_return_stability_proxy and scores.isna().any() and prices.shape[0] > 126:
        window = min(252, prices.shape[0] - 1)
        daily_ret = prices.iloc[-(window + 1) :].pct_change(fill_method=None).iloc[1:]
        mean_ret = daily_ret.mean()
        std_ret = daily_ret.std(ddof=1)
        stability = (mean_ret / std_ret.replace(0.0, np.nan)) * np.sqrt(252.0)
        missing_mask = scores.isna() & stability.notna()
        scores.loc[missing_mask] = stability.loc[missing_mask]
    return scores


def compute_factor_snapshot(
    prices: pd.DataFrame,
    as_of_date: pd.Timestamp | None = None,
    fundamentals: pd.DataFrame | None = None,
    factor_weights: FactorWeights | None = None,
    momentum_lookback: int = 252,
    momentum_skip: int = 21,
    volatility_window: int = 126,
    allow_fundamental_proxies: bool = True,
) -> FactorSnapshot:
    if prices.empty:
        raise ValueError("Price DataFrame cannot be empty.")
    cutoff = pd.Timestamp(as_of_date) if as_of_date is not None else pd.Timestamp(prices.index[-1])
    causal_prices = prices.loc[:cutoff].sort_index()
    if causal_prices.empty:
        raise ValueError(f"No price data available on or before {cutoff.date()}.")

    weights = factor_weights or FactorWeights()
    raw_factors = pd.DataFrame(
        {
            "momentum": compute_momentum_12_1(
                causal_prices,
                lookback_days=momentum_lookback,
                skip_days=momentum_skip,
            ),
            "low_volatility": compute_low_volatility(
                causal_prices,
                window_days=volatility_window,
            ),
            "value": compute_value_earnings_yield(
                causal_prices,
                fundamentals=fundamentals,
                as_of_date=cutoff,
                allow_price_proxy=allow_fundamental_proxies,
            ),
            "quality": compute_quality_roe(
                causal_prices,
                fundamentals=fundamentals,
                as_of_date=cutoff,
                allow_return_stability_proxy=allow_fundamental_proxies,
            ),
        },
        index=causal_prices.columns,
    )

    z_scores = pd.DataFrame(
        {col: cross_sectional_zscore(raw_factors[col]) for col in raw_factors.columns},
        index=raw_factors.index,
    )
    percentile_ranks = pd.DataFrame(
        {col: cross_sectional_rank(raw_factors[col]) for col in raw_factors.columns},
        index=raw_factors.index,
    )

    weight_series = pd.Series(weights.as_dict(), dtype=float)
    weighted_sum = pd.Series(0.0, index=z_scores.index, dtype=float)
    active_weight_sum = pd.Series(0.0, index=z_scores.index, dtype=float)
    for factor_name, factor_w in weight_series.items():
        if factor_w == 0.0 or factor_name not in z_scores.columns:
            continue
        col_z = z_scores[factor_name]
        valid = col_z.notna()
        weighted_sum.loc[valid] += col_z.loc[valid] * factor_w
        active_weight_sum.loc[valid] += abs(factor_w)

    composite = weighted_sum / active_weight_sum.replace(0.0, np.nan)
    composite.name = "composite_score"
    return FactorSnapshot(
        as_of_date=cutoff,
        raw_factors=raw_factors,
        z_scores=z_scores,
        percentile_ranks=percentile_ranks,
        composite_score=composite,
    )
