from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import norm

INDIAN_STRESS_REGIMES: tuple[tuple[str, str, str], ...] = (
    ("COVID-19 Liquidity Crash", "2020-02-19", "2020-03-24"),
    ("2022 Global Rate-Hike Selloff", "2022-01-17", "2022-06-17"),
    ("2023 Adani & Banking Volatility", "2023-01-24", "2023-03-28"),
    ("2024 Election Volatility Window", "2024-05-27", "2024-06-05"),
    ("2024-25 FII Outflow Drawdown", "2024-09-26", "2025-03-04"),
)


@dataclass(frozen=True)
class DrawdownMetrics:
    max_drawdown: float
    peak_date: pd.Timestamp | None
    trough_date: pd.Timestamp | None
    recovery_date: pd.Timestamp | None
    recovery_days: int | None
    underwater_series: pd.Series


@dataclass(frozen=True)
class VaRMetrics:
    method: str
    confidence_level: float
    horizon_days: int
    var: float
    cvar: float


@dataclass(frozen=True)
class MonteCarloVaRResult:
    var_95: float
    cvar_95: float
    var_99: float
    cvar_99: float
    horizon_days: int
    n_simulations: int
    simulated_returns: np.ndarray
    cholesky_factor: np.ndarray
    distribution: str = "gaussian"
    degrees_of_freedom: float | None = None


@dataclass(frozen=True)
class StressScenarioResult:
    regime: str
    start_date: str
    end_date: str
    trading_days: int
    portfolio_return: float
    benchmark_return: float | None
    relative_outperformance: float | None
    portfolio_max_drawdown: float


@dataclass(frozen=True)
class PerformanceSummary:
    total_return: float
    cagr: float
    annualized_volatility: float
    sharpe_ratio: float
    sortino_ratio: float
    calmar_ratio: float
    max_drawdown: float
    recovery_days: int | None
    beta: float | None
    alpha: float | None
    tracking_error: float | None
    information_ratio: float | None
    win_rate: float
    var_95_hist: float
    cvar_95_hist: float
    var_99_hist: float
    cvar_99_hist: float


def compute_drawdown_metrics(returns: pd.Series) -> DrawdownMetrics:
    clean = returns.dropna()
    if clean.empty:
        return DrawdownMetrics(
            max_drawdown=0.0,
            peak_date=None,
            trough_date=None,
            recovery_date=None,
            recovery_days=None,
            underwater_series=pd.Series(dtype=float),
        )
    wealth = (1.0 + clean).cumprod()
    running_peak = wealth.cummax()
    underwater = (wealth / running_peak) - 1.0
    trough_date = pd.Timestamp(underwater.idxmin())
    max_dd = float(underwater.loc[trough_date])
    peak_window = wealth.loc[:trough_date]
    peak_date = pd.Timestamp(peak_window.idxmax())
    peak_level = float(wealth.loc[peak_date])
    post_trough = wealth.loc[trough_date:]
    recovered = post_trough[post_trough >= peak_level - 1e-12]
    if len(recovered) > 0 and pd.Timestamp(recovered.index[0]) >= trough_date:
        first_rec = pd.Timestamp(recovered.index[0])
        if first_rec == trough_date and max_dd < 0.0 and len(recovered) > 1:
            first_rec = pd.Timestamp(recovered.index[1])
        recovery_date = first_rec if max_dd < 0.0 else trough_date
        recovery_days = int((recovery_date - peak_date).days)
    else:
        recovery_date = None
        recovery_days = None
    return DrawdownMetrics(
        max_drawdown=max_dd,
        peak_date=peak_date,
        trough_date=trough_date,
        recovery_date=recovery_date,
        recovery_days=recovery_days,
        underwater_series=underwater,
    )


def compute_rolling_beta(
    portfolio_returns: pd.Series,
    benchmark_returns: pd.Series,
    window: int = 126,
) -> pd.Series:
    aligned = pd.concat(
        [portfolio_returns.rename("portfolio"), benchmark_returns.rename("benchmark")],
        axis=1,
    ).dropna()
    if aligned.shape[0] < window:
        return pd.Series(dtype=float, name="rolling_beta")
    rolling_cov = aligned["portfolio"].rolling(window=window).cov(aligned["benchmark"])
    rolling_var = aligned["benchmark"].rolling(window=window).var(ddof=1)
    beta = rolling_cov / rolling_var.replace(0.0, np.nan)
    beta.name = "rolling_beta"
    return beta.dropna()


def compute_rolling_volatility(
    returns: pd.Series,
    window: int = 63,
    trading_days: int = 252,
) -> pd.Series:
    clean = returns.dropna()
    vol = clean.rolling(window=window).std(ddof=1) * np.sqrt(trading_days)
    vol.name = "rolling_volatility"
    return vol.dropna()


def compute_monthly_return_matrix(returns: pd.Series) -> pd.DataFrame:
    clean = returns.dropna()
    if clean.empty:
        return pd.DataFrame()
    compounded = (1.0 + clean).groupby([clean.index.year, clean.index.month]).prod() - 1.0
    matrix = compounded.unstack(level=1)
    month_names = {
        1: "Jan",
        2: "Feb",
        3: "Mar",
        4: "Apr",
        5: "May",
        6: "Jun",
        7: "Jul",
        8: "Aug",
        9: "Sep",
        10: "Oct",
        11: "Nov",
        12: "Dec",
    }
    matrix = matrix.reindex(columns=range(1, 13)).rename(columns=month_names)
    annual = (1.0 + clean).groupby(clean.index.year).prod() - 1.0
    matrix["YTD"] = annual.reindex(matrix.index)
    return matrix


def compute_historical_stress_tests(
    portfolio_returns: pd.Series,
    benchmark_returns: pd.Series | None = None,
    regimes: tuple[tuple[str, str, str], ...] = INDIAN_STRESS_REGIMES,
) -> list[StressScenarioResult]:
    clean_p = portfolio_returns.dropna().sort_index()
    clean_b = benchmark_returns.dropna().sort_index() if benchmark_returns is not None else None
    results: list[StressScenarioResult] = []
    for name, start_str, end_str in regimes:
        sub_p = clean_p.loc[start_str:end_str]
        if sub_p.shape[0] < 3:
            continue
        p_ret = float((1.0 + sub_p).prod() - 1.0)
        dd_p = compute_drawdown_metrics(sub_p).max_drawdown
        b_ret: float | None = None
        rel: float | None = None
        if clean_b is not None:
            sub_b = clean_b.reindex(sub_p.index).dropna()
            if not sub_b.empty:
                b_ret = float((1.0 + sub_b).prod() - 1.0)
                rel = p_ret - b_ret
        results.append(
            StressScenarioResult(
                regime=name,
                start_date=sub_p.index[0].strftime("%Y-%m-%d"),
                end_date=sub_p.index[-1].strftime("%Y-%m-%d"),
                trading_days=int(sub_p.shape[0]),
                portfolio_return=p_ret,
                benchmark_return=b_ret,
                relative_outperformance=rel,
                portfolio_max_drawdown=dd_p,
            )
        )
    return results


def compute_historical_var_cvar(
    returns: pd.Series,
    confidence_level: float = 0.95,
    horizon_days: int = 1,
) -> VaRMetrics:
    if not 0.0 < confidence_level < 1.0:
        raise ValueError("confidence_level must lie strictly between 0 and 1.")
    if horizon_days < 1:
        raise ValueError("horizon_days must be at least 1.")
    clean = returns.dropna().to_numpy(dtype=float)
    if clean.size < horizon_days:
        raise ValueError("Insufficient return observations for historical VaR.")
    if horizon_days == 1:
        horizon_returns = clean
    else:
        log_ret = np.log1p(np.clip(clean, -0.999999, None))
        rolled_log = np.convolve(log_ret, np.ones(horizon_days), mode="valid")
        horizon_returns = np.expm1(rolled_log)
    losses = -horizon_returns
    var_val = float(np.quantile(losses, confidence_level, method="higher"))
    tail_losses = losses[losses >= var_val]
    cvar_val = float(np.mean(tail_losses)) if tail_losses.size > 0 else var_val
    return VaRMetrics(
        method="Historical",
        confidence_level=confidence_level,
        horizon_days=horizon_days,
        var=var_val,
        cvar=max(cvar_val, var_val),
    )


def compute_parametric_var_cvar(
    returns: pd.Series,
    confidence_level: float = 0.95,
    horizon_days: int = 1,
) -> VaRMetrics:
    if not 0.0 < confidence_level < 1.0:
        raise ValueError("confidence_level must lie strictly between 0 and 1.")
    if horizon_days < 1:
        raise ValueError("horizon_days must be at least 1.")
    clean = returns.dropna().to_numpy(dtype=float)
    if clean.size < 2:
        raise ValueError("At least two return observations are required for parametric VaR.")
    mu_h = float(np.mean(clean)) * horizon_days
    sigma_h = float(np.std(clean, ddof=1)) * np.sqrt(horizon_days)
    z_alpha = float(norm.ppf(confidence_level))
    var_val = float(-mu_h + z_alpha * sigma_h)
    tail_factor = float(norm.pdf(z_alpha) / (1.0 - confidence_level))
    cvar_val = float(-mu_h + sigma_h * tail_factor)
    return VaRMetrics(
        method="Parametric (Gaussian)",
        confidence_level=confidence_level,
        horizon_days=horizon_days,
        var=var_val,
        cvar=max(cvar_val, var_val),
    )


def _ensure_positive_definite_cholesky(cov_matrix: np.ndarray) -> np.ndarray:
    sym = 0.5 * (cov_matrix + cov_matrix.T)
    jitter = 1e-12
    for _ in range(10):
        try:
            return np.linalg.cholesky(sym)
        except np.linalg.LinAlgError:
            sym = sym + np.eye(sym.shape[0]) * jitter
            jitter *= 10.0
    eigvals, eigvecs = np.linalg.eigh(sym)
    clipped = np.maximum(eigvals, 1e-10)
    reconstructed = eigvecs @ np.diag(clipped) @ eigvecs.T
    return np.linalg.cholesky(reconstructed)


def compute_monte_carlo_var_cvar(
    asset_returns: pd.DataFrame,
    weights: pd.Series | np.ndarray,
    horizon_days: int = 1,
    n_simulations: int = 10000,
    seed: int = 42,
    distribution: str = "gaussian",
    degrees_of_freedom: float = 5.0,
) -> MonteCarloVaRResult:
    if horizon_days < 1:
        raise ValueError("horizon_days must be at least 1.")
    if n_simulations < 100:
        raise ValueError("n_simulations must be at least 100.")
    dist_key = distribution.strip().lower()
    if dist_key not in {"gaussian", "student_t"}:
        raise ValueError("distribution must be 'gaussian' or 'student_t'.")
    if dist_key == "student_t" and degrees_of_freedom <= 2.0:
        raise ValueError("degrees_of_freedom must exceed 2.0 for finite variance.")

    clean = asset_returns.dropna(how="any")
    if clean.shape[0] < 2:
        raise ValueError("Insufficient overlapping asset returns for Monte Carlo simulation.")
    if isinstance(weights, pd.Series):
        w = weights.reindex(clean.columns).fillna(0.0).to_numpy(dtype=float)
    else:
        w = np.asarray(weights, dtype=float)
    if w.shape[0] != clean.shape[1]:
        raise ValueError("Weight vector length must match number of asset return columns.")

    mu = clean.mean().to_numpy(dtype=float)
    cov = clean.cov(ddof=1).to_numpy(dtype=float)
    chol = _ensure_positive_definite_cholesky(cov)

    rng = np.random.default_rng(seed)
    n_assets = clean.shape[1]
    standard_normals = rng.standard_normal(size=(n_simulations, horizon_days, n_assets))

    if dist_key == "student_t":
        chi2_draws = rng.chisquare(df=degrees_of_freedom, size=(n_simulations, horizon_days, 1))
        variance_scale = np.sqrt((degrees_of_freedom - 2.0) / chi2_draws)
        shocks = (standard_normals @ chol.T) * variance_scale
        eff_df: float | None = float(degrees_of_freedom)
    else:
        shocks = standard_normals @ chol.T
        eff_df = None

    correlated_daily = shocks + mu
    daily_portfolio_returns = np.tensordot(correlated_daily, w, axes=([2], [0]))
    daily_portfolio_returns = np.clip(daily_portfolio_returns, -0.999999, None)
    horizon_portfolio_returns = np.prod(1.0 + daily_portfolio_returns, axis=1) - 1.0

    losses = -horizon_portfolio_returns
    var_95 = float(np.quantile(losses, 0.95, method="higher"))
    tail_95 = losses[losses >= var_95]
    cvar_95 = float(np.mean(tail_95)) if tail_95.size > 0 else var_95

    var_99 = float(np.quantile(losses, 0.99, method="higher"))
    tail_99 = losses[losses >= var_99]
    cvar_99 = float(np.mean(tail_99)) if tail_99.size > 0 else var_99

    return MonteCarloVaRResult(
        var_95=var_95,
        cvar_95=max(cvar_95, var_95),
        var_99=max(var_99, var_95),
        cvar_99=max(cvar_99, var_99, cvar_95),
        horizon_days=horizon_days,
        n_simulations=n_simulations,
        simulated_returns=horizon_portfolio_returns,
        cholesky_factor=chol,
        distribution=dist_key,
        degrees_of_freedom=eff_df,
    )


def compute_diversification_metrics(
    asset_returns: pd.DataFrame,
    weights: pd.Series | np.ndarray,
    trading_days: int = 252,
) -> dict[str, float]:
    clean = asset_returns.dropna(how="any")
    if isinstance(weights, pd.Series):
        w = weights.reindex(clean.columns).fillna(0.0).to_numpy(dtype=float)
    else:
        w = np.asarray(weights, dtype=float)
    cov = clean.cov(ddof=1).to_numpy(dtype=float) * trading_days
    asset_vols = np.sqrt(np.maximum(np.diag(cov), 0.0))
    weighted_avg_vol = float(np.abs(w) @ asset_vols)
    portfolio_vol = float(np.sqrt(max(w @ cov @ w, 0.0)))
    diversification_ratio = weighted_avg_vol / portfolio_vol if portfolio_vol > 1e-12 else 1.0
    return {
        "portfolio_volatility": portfolio_vol,
        "weighted_individual_volatility": weighted_avg_vol,
        "volatility_reduction": max(weighted_avg_vol - portfolio_vol, 0.0),
        "diversification_ratio": diversification_ratio,
    }


def compute_performance_summary(
    returns: pd.Series,
    benchmark_returns: pd.Series | None = None,
    risk_free_rate: float = 0.065,
    trading_days: int = 252,
) -> PerformanceSummary:
    clean = returns.dropna()
    if clean.empty:
        raise ValueError("Return series cannot be empty.")
    n_obs = clean.shape[0]
    total_return = float((1.0 + clean).prod() - 1.0)
    years = n_obs / float(trading_days)
    cagr = float((1.0 + total_return) ** (1.0 / years) - 1.0) if years > 0.0 and total_return > -1.0 else -1.0
    ann_vol = float(clean.std(ddof=1) * np.sqrt(trading_days)) if n_obs > 1 else 0.0

    daily_rf = (1.0 + risk_free_rate) ** (1.0 / trading_days) - 1.0
    excess_daily = clean - daily_rf
    ann_excess_mean = float(excess_daily.mean() * trading_days)
    sharpe = ann_excess_mean / ann_vol if ann_vol > 1e-12 else 0.0

    downside_diff = np.minimum(excess_daily.to_numpy(dtype=float), 0.0)
    downside_dev = float(np.sqrt(np.mean(downside_diff ** 2)) * np.sqrt(trading_days))
    sortino = ann_excess_mean / downside_dev if downside_dev > 1e-12 else 0.0

    dd = compute_drawdown_metrics(clean)
    calmar = cagr / abs(dd.max_drawdown) if dd.max_drawdown < -1e-12 else 0.0

    beta_val: float | None = None
    alpha_val: float | None = None
    tracking_error_val: float | None = None
    info_ratio_val: float | None = None
    if benchmark_returns is not None:
        aligned = pd.concat(
            [clean.rename("p"), benchmark_returns.rename("b")],
            axis=1,
        ).dropna()
        if aligned.shape[0] > 2:
            cov_pb = float(aligned["p"].cov(aligned["b"]))
            var_b = float(aligned["b"].var(ddof=1))
            if var_b > 1e-12:
                beta_val = cov_pb / var_b
                p_ann = float(aligned["p"].mean() * trading_days)
                b_ann = float(aligned["b"].mean() * trading_days)
                alpha_val = (p_ann - risk_free_rate) - beta_val * (b_ann - risk_free_rate)
            active = aligned["p"] - aligned["b"]
            te = float(active.std(ddof=1) * np.sqrt(trading_days))
            tracking_error_val = te
            info_ratio_val = float((active.mean() * trading_days) / te) if te > 1e-12 else 0.0

    var95 = compute_historical_var_cvar(clean, confidence_level=0.95, horizon_days=1)
    var99 = compute_historical_var_cvar(clean, confidence_level=0.99, horizon_days=1)
    win_rate = float((clean > 0.0).mean())

    return PerformanceSummary(
        total_return=total_return,
        cagr=cagr,
        annualized_volatility=ann_vol,
        sharpe_ratio=float(sharpe),
        sortino_ratio=float(sortino),
        calmar_ratio=float(calmar),
        max_drawdown=dd.max_drawdown,
        recovery_days=dd.recovery_days,
        beta=beta_val,
        alpha=alpha_val,
        tracking_error=tracking_error_val,
        information_ratio=info_ratio_val,
        win_rate=win_rate,
        var_95_hist=var95.var,
        cvar_95_hist=var95.cvar,
        var_99_hist=var99.var,
        cvar_99_hist=var99.cvar,
    )
