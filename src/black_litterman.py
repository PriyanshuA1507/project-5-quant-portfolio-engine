from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from src.factor_engine import FactorSnapshot
from src.optimizer import (
    OptimizationConstraints,
    OptimizationResult,
    _build_result,
    _estimate_moments,
    _validate_bounds,
)


@dataclass(frozen=True)
class InvestorView:
    long_asset: str
    expected_return: float
    confidence: float = 0.60
    short_asset: str | None = None
    label: str = ""

    @property
    def is_relative(self) -> bool:
        return self.short_asset is not None and len(self.short_asset.strip()) > 0


@dataclass(frozen=True)
class BlackLittermanConfig:
    risk_aversion: float = 2.5
    tau: float = 0.05
    risk_free_rate: float = 0.065
    min_weight: float = 0.0
    max_weight: float = 0.15
    trading_days: int = 252
    covariance_shrinkage: float | None = None


@dataclass(frozen=True)
class BlackLittermanResult:
    prior_weights: pd.Series
    implied_prior_returns: pd.Series
    posterior_returns: pd.Series
    posterior_covariance: pd.DataFrame
    optimized_portfolio: OptimizationResult
    active_tilts: pd.Series
    return_comparison: pd.DataFrame
    views_applied: list[InvestorView]
    shrinkage_intensity: float


def estimate_risk_aversion(
    benchmark_returns: pd.Series,
    risk_free_rate: float = 0.065,
    trading_days: int = 252,
    min_aversion: float = 1.0,
    max_aversion: float = 6.0,
) -> float:
    clean = benchmark_returns.dropna()
    if clean.shape[0] < 20:
        return 2.5
    ann_mean = float(clean.mean() * trading_days)
    ann_var = float(clean.var(ddof=1) * trading_days)
    if ann_var <= 1e-12:
        return 2.5
    raw_delta = (ann_mean - risk_free_rate) / ann_var
    return float(np.clip(raw_delta, min_aversion, max_aversion))


def compute_implied_equilibrium_returns(
    covariance: np.ndarray,
    prior_weights: np.ndarray,
    risk_aversion: float,
    risk_free_rate: float = 0.065,
) -> np.ndarray:
    excess_prior = risk_aversion * (covariance @ prior_weights)
    return excess_prior + risk_free_rate


def build_view_matrices(
    tickers: list[str],
    views: list[InvestorView],
    covariance: np.ndarray,
    tau: float,
    risk_free_rate: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[InvestorView]]:
    ticker_to_idx = {t: idx for idx, t in enumerate(tickers)}
    p_rows: list[np.ndarray] = []
    q_vals: list[float] = []
    omega_diag: list[float] = []
    valid_views: list[InvestorView] = []

    for view in views:
        if view.long_asset not in ticker_to_idx:
            continue
        if view.is_relative and (view.short_asset not in ticker_to_idx or view.short_asset == view.long_asset):
            continue
        conf = float(np.clip(view.confidence, 1e-3, 0.999))
        p_row = np.zeros(len(tickers), dtype=float)
        p_row[ticker_to_idx[view.long_asset]] = 1.0
        if view.is_relative and view.short_asset is not None:
            p_row[ticker_to_idx[view.short_asset]] = -1.0
            excess_q = float(view.expected_return)
        else:
            excess_q = float(view.expected_return) - risk_free_rate

        view_var = float(p_row @ (tau * covariance) @ p_row)
        uncertainty_scale = (1.0 - conf) / conf
        omega_k = max(view_var * uncertainty_scale, 1e-10)

        p_rows.append(p_row)
        q_vals.append(excess_q)
        omega_diag.append(omega_k)
        valid_views.append(view)

    if not p_rows:
        return (
            np.zeros((0, len(tickers)), dtype=float),
            np.zeros(0, dtype=float),
            np.zeros((0, 0), dtype=float),
            [],
        )
    return (
        np.vstack(p_rows),
        np.asarray(q_vals, dtype=float),
        np.diag(np.asarray(omega_diag, dtype=float)),
        valid_views,
    )


def generate_factor_views_from_snapshot(
    snapshot: FactorSnapshot,
    n_pairs: int = 3,
    alpha_spread_scale: float = 0.04,
    base_confidence: float = 0.65,
) -> list[InvestorView]:
    scores = snapshot.composite_score.dropna().sort_values(ascending=False)
    if scores.shape[0] < 2:
        return []
    max_pairs = min(n_pairs, scores.shape[0] // 2)
    views: list[InvestorView] = []
    for idx in range(max_pairs):
        long_ticker = str(scores.index[idx])
        short_ticker = str(scores.index[-(idx + 1)])
        z_gap = float(scores.iloc[idx] - scores.iloc[-(idx + 1)])
        expected_outperf = float(np.clip(z_gap * 0.5 * alpha_spread_scale, 0.01, 0.12))
        confidence = float(np.clip(base_confidence + 0.05 * min(z_gap, 2.0), 0.30, 0.85))
        views.append(
            InvestorView(
                long_asset=long_ticker,
                short_asset=short_ticker,
                expected_return=expected_outperf,
                confidence=confidence,
                label=f"Factor Tilt #{idx + 1}: {long_ticker.replace('.NS', '')} > {short_ticker.replace('.NS', '')}",
            )
        )
    return views


def compute_black_litterman(
    returns: pd.DataFrame,
    views: list[InvestorView] | None = None,
    prior_weights: pd.Series | None = None,
    config: BlackLittermanConfig | None = None,
) -> BlackLittermanResult:
    cfg = config or BlackLittermanConfig()
    if cfg.risk_aversion <= 0.0:
        raise ValueError("risk_aversion must be strictly positive.")
    if cfg.tau <= 0.0:
        raise ValueError("tau must be strictly positive.")

    hist_mu, cov, tickers, shrinkage = _estimate_moments(
        returns,
        trading_days=cfg.trading_days,
        covariance_shrinkage=cfg.covariance_shrinkage,
    )
    n = len(tickers)
    min_w, max_w = _validate_bounds(n, cfg.min_weight, cfg.max_weight)

    if prior_weights is not None:
        w_prior_series = prior_weights.reindex(tickers).fillna(0.0).clip(lower=0.0)
        if float(w_prior_series.sum()) <= 1e-12:
            w_prior_arr = np.full(n, 1.0 / n, dtype=float)
        else:
            w_prior_arr = (w_prior_series / float(w_prior_series.sum())).to_numpy(dtype=float)
    else:
        w_prior_arr = np.full(n, 1.0 / n, dtype=float)

    prior_total_returns = compute_implied_equilibrium_returns(
        covariance=cov,
        prior_weights=w_prior_arr,
        risk_aversion=cfg.risk_aversion,
        risk_free_rate=cfg.risk_free_rate,
    )
    pi_excess = prior_total_returns - cfg.risk_free_rate

    p_mat, q_vec, omega_mat, valid_views = build_view_matrices(
        tickers=tickers,
        views=views or [],
        covariance=cov,
        tau=cfg.tau,
        risk_free_rate=cfg.risk_free_rate,
    )

    tau_cov = cfg.tau * cov
    if valid_views:
        inv_tau_cov = np.linalg.inv(tau_cov)
        inv_omega = np.linalg.inv(omega_mat)
        posterior_precision = inv_tau_cov + p_mat.T @ inv_omega @ p_mat
        posterior_mean_cov = np.linalg.inv(posterior_precision)
        posterior_excess = posterior_mean_cov @ (inv_tau_cov @ pi_excess + p_mat.T @ inv_omega @ q_vec)
        posterior_cov = cov + posterior_mean_cov
    else:
        posterior_excess = pi_excess.copy()
        posterior_cov = cov + tau_cov

    posterior_cov = 0.5 * (posterior_cov + posterior_cov.T)
    posterior_total_returns = posterior_excess + cfg.risk_free_rate

    bounds = [(min_w, max_w)] * n
    eq_constraint = {"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}

    def neg_utility(w: np.ndarray) -> float:
        return -float(w @ posterior_excess - 0.5 * cfg.risk_aversion * (w @ posterior_cov @ w))

    def neg_utility_grad(w: np.ndarray) -> np.ndarray:
        return -(posterior_excess - cfg.risk_aversion * (posterior_cov @ w))

    res = minimize(
        neg_utility,
        w_prior_arr,
        jac=neg_utility_grad,
        method="SLSQP",
        bounds=bounds,
        constraints=[eq_constraint],
        options={"ftol": 1e-12, "maxiter": 1000},
    )
    opt_weights = res.x if res.success else w_prior_arr

    opt_result = _build_result(
        strategy="Black-Litterman Posterior",
        weights_arr=opt_weights,
        mu=posterior_total_returns,
        cov=posterior_cov,
        tickers=tickers,
        risk_free_rate=cfg.risk_free_rate,
        min_weight=min_w,
        max_weight=max_w,
        success=bool(res.success),
        message=str(res.message),
        shrinkage_intensity=shrinkage,
    )

    prior_weights_series = pd.Series(w_prior_arr, index=tickers, dtype=float, name="prior_weight")
    implied_series = pd.Series(prior_total_returns, index=tickers, dtype=float, name="implied_prior_return")
    posterior_series = pd.Series(posterior_total_returns, index=tickers, dtype=float, name="posterior_return")
    active_tilts = (opt_result.weights - prior_weights_series).rename("active_tilt")

    comparison_df = pd.DataFrame(
        {
            "Ticker": tickers,
            "Historical Mean": hist_mu,
            "Implied Prior Return": prior_total_returns,
            "BL Posterior Return": posterior_total_returns,
            "Return Shift": posterior_total_returns - prior_total_returns,
            "Prior Weight": w_prior_arr,
            "BL Weight": opt_result.weights.to_numpy(dtype=float),
            "Active Tilt": active_tilts.to_numpy(dtype=float),
        }
    )

    return BlackLittermanResult(
        prior_weights=prior_weights_series,
        implied_prior_returns=implied_series,
        posterior_returns=posterior_series,
        posterior_covariance=pd.DataFrame(posterior_cov, index=tickers, columns=tickers),
        optimized_portfolio=opt_result,
        active_tilts=active_tilts,
        return_comparison=comparison_df,
        views_applied=valid_views,
        shrinkage_intensity=shrinkage,
    )
