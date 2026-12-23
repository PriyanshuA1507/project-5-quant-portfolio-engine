from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize


@dataclass(frozen=True)
class OptimizationConstraints:
    min_weight: float = 0.0
    max_weight: float = 0.15
    risk_free_rate: float = 0.065
    trading_days: int = 252
    covariance_shrinkage: float | None = None


@dataclass(frozen=True)
class LedoitWolfEstimate:
    covariance: np.ndarray
    shrinkage_intensity: float
    sample_covariance: np.ndarray


@dataclass(frozen=True)
class OptimizationResult:
    strategy: str
    weights: pd.Series
    expected_return: float
    volatility: float
    sharpe_ratio: float
    risk_contributions: pd.Series
    success: bool
    message: str
    shrinkage_intensity: float = 0.0


@dataclass(frozen=True)
class EfficientFrontierResult:
    frontier_points: pd.DataFrame
    asset_metrics: pd.DataFrame
    min_variance: OptimizationResult
    max_sharpe: OptimizationResult
    risk_parity: OptimizationResult
    equal_weight: OptimizationResult
    shrinkage_intensity: float = 0.0


def estimate_ledoit_wolf_covariance(
    returns: pd.DataFrame,
    trading_days: int = 252,
) -> LedoitWolfEstimate:
    clean = returns.dropna(how="any")
    if clean.shape[0] < 2:
        raise ValueError("Insufficient observations for Ledoit-Wolf covariance estimation.")
    x = clean.to_numpy(dtype=float)
    n_obs, n_assets = x.shape
    centered = x - np.mean(x, axis=0, keepdims=True)
    sample_daily = (centered.T @ centered) / float(n_obs)
    sample_daily = 0.5 * (sample_daily + sample_daily.T)

    avg_var = float(np.trace(sample_daily) / n_assets)
    target = avg_var * np.eye(n_assets, dtype=float)

    x_sq = centered ** 2
    phi_mat = (x_sq.T @ x_sq) / float(n_obs) - sample_daily ** 2
    phi = float(np.sum(phi_mat))
    gamma = float(np.sum((sample_daily - target) ** 2))

    if gamma <= 1e-16:
        delta = 0.0
    else:
        kappa = phi / gamma
        delta = float(np.clip(kappa / float(n_obs), 0.0, 1.0))

    shrunk_daily = delta * target + (1.0 - delta) * sample_daily
    shrunk_ann = shrunk_daily * float(trading_days)
    sample_ann = (centered.T @ centered) / float(max(n_obs - 1, 1)) * float(trading_days)

    shrunk_ann = 0.5 * (shrunk_ann + shrunk_ann.T)
    min_eig = float(np.min(np.linalg.eigvalsh(shrunk_ann)))
    if min_eig < 1e-10:
        shrunk_ann = shrunk_ann + np.eye(n_assets) * (1e-10 - min_eig)

    return LedoitWolfEstimate(
        covariance=shrunk_ann,
        shrinkage_intensity=delta,
        sample_covariance=sample_ann,
    )


def _validate_bounds(n_assets: int, min_weight: float, max_weight: float) -> tuple[float, float]:
    if n_assets < 1:
        raise ValueError("At least one asset is required for optimization.")
    if min_weight < 0.0 or max_weight > 1.0 or min_weight > max_weight:
        raise ValueError("Invalid weight bounds: require 0 <= min_weight <= max_weight <= 1.")
    if n_assets * min_weight > 1.0 + 1e-9:
        raise ValueError(f"Infeasible min_weight={min_weight} for {n_assets} assets.")
    if n_assets * max_weight < 1.0 - 1e-9:
        raise ValueError(
            f"Infeasible max_weight={max_weight} for {n_assets} assets (sum of caps < 1.0)."
        )
    return min_weight, max_weight


def _estimate_moments(
    returns: pd.DataFrame,
    trading_days: int,
    covariance_shrinkage: float | None,
) -> tuple[np.ndarray, np.ndarray, list[str], float]:
    clean = returns.dropna(how="any")
    if clean.shape[0] < 2:
        raise ValueError("Insufficient overlapping return observations for optimization.")
    tickers = [str(col) for col in clean.columns]
    mu = clean.mean().to_numpy(dtype=float) * trading_days
    if covariance_shrinkage is None:
        lw = estimate_ledoit_wolf_covariance(clean, trading_days=trading_days)
        return mu, lw.covariance, tickers, lw.shrinkage_intensity

    sample_cov = clean.cov(ddof=1).to_numpy(dtype=float) * trading_days
    if covariance_shrinkage > 0.0:
        diag_target = np.diag(np.diag(sample_cov))
        cov = (1.0 - covariance_shrinkage) * sample_cov + covariance_shrinkage * diag_target
    else:
        cov = sample_cov
    cov = 0.5 * (cov + cov.T)
    min_eig = float(np.min(np.linalg.eigvalsh(cov)))
    if min_eig < 1e-10:
        cov = cov + np.eye(cov.shape[0]) * (1e-10 - min_eig)
    return mu, cov, tickers, float(covariance_shrinkage)


def _project_weights_onto_simplex_box(
    raw_weights: np.ndarray,
    min_weight: float,
    max_weight: float,
) -> np.ndarray:
    w = np.clip(np.asarray(raw_weights, dtype=float), min_weight, max_weight)
    for _ in range(50):
        diff = 1.0 - float(w.sum())
        if abs(diff) <= 1e-12:
            break
        if diff > 0.0:
            adjustable = w < max_weight - 1e-12
            if not np.any(adjustable):
                break
            room = max_weight - w[adjustable]
            w[adjustable] += diff * (room / room.sum())
        else:
            adjustable = w > min_weight + 1e-12
            if not np.any(adjustable):
                break
            room = w[adjustable] - min_weight
            w[adjustable] += diff * (room / room.sum())
        w = np.clip(w, min_weight, max_weight)
    return w


def _build_result(
    strategy: str,
    weights_arr: np.ndarray,
    mu: np.ndarray,
    cov: np.ndarray,
    tickers: list[str],
    risk_free_rate: float,
    min_weight: float,
    max_weight: float,
    success: bool,
    message: str,
    shrinkage_intensity: float,
) -> OptimizationResult:
    w = _project_weights_onto_simplex_box(weights_arr, min_weight, max_weight)
    exp_ret = float(w @ mu)
    port_var = float(max(w @ cov @ w, 0.0))
    port_vol = float(np.sqrt(port_var))
    sharpe = (exp_ret - risk_free_rate) / port_vol if port_vol > 1e-12 else 0.0
    if port_vol > 1e-12:
        marginal_contrib = (cov @ w) / port_vol
        risk_contrib = w * marginal_contrib
    else:
        risk_contrib = np.zeros_like(w)
    return OptimizationResult(
        strategy=strategy,
        weights=pd.Series(w, index=tickers, dtype=float, name=strategy),
        expected_return=exp_ret,
        volatility=port_vol,
        sharpe_ratio=float(sharpe),
        risk_contributions=pd.Series(risk_contrib, index=tickers, dtype=float, name="risk_contribution"),
        success=success,
        message=message,
        shrinkage_intensity=shrinkage_intensity,
    )


def optimize_min_variance(
    returns: pd.DataFrame,
    constraints: OptimizationConstraints | None = None,
) -> OptimizationResult:
    cfg = constraints or OptimizationConstraints()
    mu, cov, tickers, shrink = _estimate_moments(returns, cfg.trading_days, cfg.covariance_shrinkage)
    n = len(tickers)
    min_w, max_w = _validate_bounds(n, cfg.min_weight, cfg.max_weight)
    bounds = [(min_w, max_w)] * n
    eq_constraint = {"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}

    def objective(w: np.ndarray) -> float:
        return float(w @ cov @ w)

    def gradient(w: np.ndarray) -> np.ndarray:
        return 2.0 * (cov @ w)

    init_w = np.full(n, 1.0 / n, dtype=float)
    res = minimize(
        objective,
        init_w,
        jac=gradient,
        method="SLSQP",
        bounds=bounds,
        constraints=[eq_constraint],
        options={"ftol": 1e-12, "maxiter": 1000},
    )
    weights = res.x if res.success else init_w
    return _build_result(
        strategy="Minimum Variance",
        weights_arr=weights,
        mu=mu,
        cov=cov,
        tickers=tickers,
        risk_free_rate=cfg.risk_free_rate,
        min_weight=min_w,
        max_weight=max_w,
        success=bool(res.success),
        message=str(res.message),
        shrinkage_intensity=shrink,
    )


def optimize_max_sharpe(
    returns: pd.DataFrame,
    constraints: OptimizationConstraints | None = None,
) -> OptimizationResult:
    cfg = constraints or OptimizationConstraints()
    mu, cov, tickers, shrink = _estimate_moments(returns, cfg.trading_days, cfg.covariance_shrinkage)
    n = len(tickers)
    min_w, max_w = _validate_bounds(n, cfg.min_weight, cfg.max_weight)
    bounds = [(min_w, max_w)] * n
    eq_constraint = {"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}

    def neg_sharpe(w: np.ndarray) -> float:
        port_vol = float(np.sqrt(max(w @ cov @ w, 1e-16)))
        return -float((w @ mu - cfg.risk_free_rate) / port_vol)

    starts = [np.full(n, 1.0 / n, dtype=float)]
    inv_vol = 1.0 / np.sqrt(np.maximum(np.diag(cov), 1e-12))
    starts.append(_project_weights_onto_simplex_box(inv_vol / inv_vol.sum(), min_w, max_w))
    top_ret = np.zeros(n, dtype=float)
    order = np.argsort(mu)[::-1]
    remaining = 1.0 - n * min_w
    top_ret[:] = min_w
    for idx in order:
        add = min(max_w - min_w, remaining)
        top_ret[idx] += add
        remaining -= add
        if remaining <= 1e-12:
            break
    starts.append(_project_weights_onto_simplex_box(top_ret, min_w, max_w))

    best_res = None
    best_val = float("inf")
    for init_w in starts:
        res = minimize(
            neg_sharpe,
            init_w,
            method="SLSQP",
            bounds=bounds,
            constraints=[eq_constraint],
            options={"ftol": 1e-12, "maxiter": 1000},
        )
        if res.success and float(res.fun) < best_val:
            best_val = float(res.fun)
            best_res = res

    if best_res is None:
        return optimize_min_variance(returns, cfg)
    return _build_result(
        strategy="Maximum Sharpe",
        weights_arr=best_res.x,
        mu=mu,
        cov=cov,
        tickers=tickers,
        risk_free_rate=cfg.risk_free_rate,
        min_weight=min_w,
        max_weight=max_w,
        success=bool(best_res.success),
        message=str(best_res.message),
        shrinkage_intensity=shrink,
    )


def optimize_risk_parity(
    returns: pd.DataFrame,
    constraints: OptimizationConstraints | None = None,
) -> OptimizationResult:
    cfg = constraints or OptimizationConstraints()
    mu, cov, tickers, shrink = _estimate_moments(returns, cfg.trading_days, cfg.covariance_shrinkage)
    n = len(tickers)
    min_w, max_w = _validate_bounds(n, cfg.min_weight, cfg.max_weight)
    effective_min = max(min_w, 1e-5) if n * 1e-5 <= 1.0 else min_w
    bounds = [(effective_min, max_w)] * n
    eq_constraint = {"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}
    target_budget = np.full(n, 1.0 / n, dtype=float)

    def objective(w: np.ndarray) -> float:
        port_var = float(max(w @ cov @ w, 1e-16))
        marginal = cov @ w
        rc_frac = (w * marginal) / port_var
        return float(np.sum((rc_frac - target_budget) ** 2))

    inv_vol = 1.0 / np.sqrt(np.maximum(np.diag(cov), 1e-12))
    init_w = _project_weights_onto_simplex_box(inv_vol / inv_vol.sum(), effective_min, max_w)
    res = minimize(
        objective,
        init_w,
        method="SLSQP",
        bounds=bounds,
        constraints=[eq_constraint],
        options={"ftol": 1e-14, "maxiter": 1500},
    )
    weights = res.x if res.success else init_w
    return _build_result(
        strategy="Risk Parity",
        weights_arr=weights,
        mu=mu,
        cov=cov,
        tickers=tickers,
        risk_free_rate=cfg.risk_free_rate,
        min_weight=min_w,
        max_weight=max_w,
        success=bool(res.success),
        message=str(res.message),
        shrinkage_intensity=shrink,
    )


def optimize_target_return(
    returns: pd.DataFrame,
    target_return: float,
    constraints: OptimizationConstraints | None = None,
) -> OptimizationResult:
    cfg = constraints or OptimizationConstraints()
    mu, cov, tickers, shrink = _estimate_moments(returns, cfg.trading_days, cfg.covariance_shrinkage)
    n = len(tickers)
    min_w, max_w = _validate_bounds(n, cfg.min_weight, cfg.max_weight)
    bounds = [(min_w, max_w)] * n
    eq_constraints = [
        {"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)},
        {"type": "eq", "fun": lambda w: float(w @ mu - target_return)},
    ]

    def objective(w: np.ndarray) -> float:
        return float(w @ cov @ w)

    def gradient(w: np.ndarray) -> np.ndarray:
        return 2.0 * (cov @ w)

    init_w = np.full(n, 1.0 / n, dtype=float)
    res = minimize(
        objective,
        init_w,
        jac=gradient,
        method="SLSQP",
        bounds=bounds,
        constraints=eq_constraints,
        options={"ftol": 1e-12, "maxiter": 1000},
    )
    return _build_result(
        strategy=f"Target Return ({target_return:.2%})",
        weights_arr=res.x if res.success else init_w,
        mu=mu,
        cov=cov,
        tickers=tickers,
        risk_free_rate=cfg.risk_free_rate,
        min_weight=min_w,
        max_weight=max_w,
        success=bool(res.success),
        message=str(res.message),
        shrinkage_intensity=shrink,
    )


def compute_efficient_frontier(
    returns: pd.DataFrame,
    constraints: OptimizationConstraints | None = None,
    n_points: int = 35,
) -> EfficientFrontierResult:
    cfg = constraints or OptimizationConstraints()
    mu, cov, tickers, shrink = _estimate_moments(returns, cfg.trading_days, cfg.covariance_shrinkage)
    n = len(tickers)
    min_w, max_w = _validate_bounds(n, cfg.min_weight, cfg.max_weight)

    min_var = optimize_min_variance(returns, cfg)
    max_sharpe = optimize_max_sharpe(returns, cfg)
    risk_parity = optimize_risk_parity(returns, cfg)
    equal_w = _build_result(
        strategy="Equal Weight",
        weights_arr=np.full(n, 1.0 / n, dtype=float),
        mu=mu,
        cov=cov,
        tickers=tickers,
        risk_free_rate=cfg.risk_free_rate,
        min_weight=min_w,
        max_weight=max_w,
        success=True,
        message="Equal-weight benchmark portfolio.",
        shrinkage_intensity=shrink,
    )

    max_ret_res = minimize(
        lambda w: -float(w @ mu),
        np.full(n, 1.0 / n, dtype=float),
        method="SLSQP",
        bounds=[(min_w, max_w)] * n,
        constraints=[{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}],
        options={"ftol": 1e-12, "maxiter": 500},
    )
    max_feasible_ret = float(-max_ret_res.fun) if max_ret_res.success else float(np.max(mu))
    min_target = min_var.expected_return
    max_target = max(min_target + 1e-5, max_feasible_ret - 1e-5)

    target_grid = np.linspace(min_target, max_target, n_points)
    frontier_rows: list[dict[str, float]] = []
    for target_r in target_grid:
        pt = optimize_target_return(returns, float(target_r), cfg)
        if pt.success:
            frontier_rows.append(
                {
                    "expected_return": pt.expected_return,
                    "volatility": pt.volatility,
                    "sharpe_ratio": pt.sharpe_ratio,
                }
            )
    frontier_df = pd.DataFrame(frontier_rows)
    if not frontier_df.empty:
        frontier_df = frontier_df.sort_values("expected_return").reset_index(drop=True)

    asset_vols = np.sqrt(np.maximum(np.diag(cov), 0.0))
    asset_metrics = pd.DataFrame(
        {
            "ticker": tickers,
            "expected_return": mu,
            "volatility": asset_vols,
            "sharpe_ratio": np.where(
                asset_vols > 1e-12,
                (mu - cfg.risk_free_rate) / asset_vols,
                0.0,
            ),
        }
    )
    return EfficientFrontierResult(
        frontier_points=frontier_df,
        asset_metrics=asset_metrics,
        min_variance=min_var,
        max_sharpe=max_sharpe,
        risk_parity=risk_parity,
        equal_weight=equal_w,
        shrinkage_intensity=shrink,
    )
