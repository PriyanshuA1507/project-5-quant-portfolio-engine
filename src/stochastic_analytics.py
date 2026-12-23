from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import jarque_bera, kurtosis, norm, skew


@dataclass(frozen=True)
class GARCH11Result:
    omega: float
    alpha: float
    beta: float
    persistence: float
    long_run_volatility: float
    current_volatility: float
    half_life_days: float | None
    log_likelihood: float
    conditional_volatility: pd.Series
    forecast_volatility: pd.Series
    converged: bool


@dataclass(frozen=True)
class HurstResult:
    hurst_exponent: float
    regime_label: str
    r_squared: float
    lags: np.ndarray
    rs_values: np.ndarray
    variance_ratio_5d: float
    variance_ratio_21d: float


@dataclass(frozen=True)
class OrnsteinUhlenbeckResult:
    theta: float
    equilibrium_intercept: float
    sigma: float
    half_life_days: float | None
    trend_slope_annualized: float
    current_zscore: float
    is_mean_reverting: bool


@dataclass(frozen=True)
class KalmanTrendResult:
    filtered_price: pd.Series
    annualized_drift: pd.Series
    standardized_innovations: pd.Series
    current_annualized_drift: float


@dataclass(frozen=True)
class VolatilityRegimeResult:
    stress_probability: pd.Series
    regime_labels: pd.Series
    calm_annualized_vol: float
    stress_annualized_vol: float
    stress_fraction: float
    transition_matrix: np.ndarray


@dataclass(frozen=True)
class StockStochasticProfile:
    ticker: str
    observations: int
    latest_price: float
    return_1m: float | None
    return_3m: float | None
    return_6m: float | None
    return_1y: float | None
    cagr_3y: float | None
    cagr_full: float
    sma_50: float | None
    sma_200: float | None
    trend_signal: str
    distance_from_52w_high: float | None
    skewness: float
    excess_kurtosis: float
    jarque_bera_pvalue: float
    garch: GARCH11Result
    hurst: HurstResult
    ou: OrnsteinUhlenbeckResult
    kalman: KalmanTrendResult
    regimes: VolatilityRegimeResult


def fit_garch11_mle(
    returns: pd.Series,
    forecast_horizon: int = 21,
    trading_days: int = 252,
) -> GARCH11Result:
    clean = returns.dropna().sort_index()
    if clean.shape[0] < 60:
        raise ValueError("At least 60 return observations are required to fit GARCH(1,1).")

    eps = (clean - float(clean.mean())).to_numpy(dtype=float) * 100.0
    n = eps.shape[0]
    sample_var = float(np.var(eps, ddof=1))
    if sample_var <= 1e-12:
        sample_var = 1e-6

    def conditional_variances(params: np.ndarray) -> np.ndarray:
        omega, alpha, beta = float(params[0]), float(params[1]), float(params[2])
        h = np.empty(n, dtype=float)
        h[0] = sample_var
        for t in range(1, n):
            h[t] = max(omega + alpha * (eps[t - 1] ** 2) + beta * h[t - 1], 1e-10)
        return h

    def neg_log_likelihood(params: np.ndarray) -> float:
        omega, alpha, beta = float(params[0]), float(params[1]), float(params[2])
        if omega <= 1e-10 or alpha < 0.0 or beta < 0.0 or alpha + beta >= 0.998:
            return 1e12
        h = conditional_variances(params)
        return float(0.5 * np.sum(np.log(2.0 * np.pi) + np.log(h) + (eps ** 2) / h))

    init_params = np.array([sample_var * 0.05, 0.08, 0.87], dtype=float)
    bounds = [(1e-8, sample_var * 2.0), (1e-5, 0.50), (0.10, 0.995)]
    stationarity_constraint = {
        "type": "ineq",
        "fun": lambda p: 0.997 - float(p[1] + p[2]),
    }
    res = minimize(
        neg_log_likelihood,
        init_params,
        method="SLSQP",
        bounds=bounds,
        constraints=[stationarity_constraint],
        options={"ftol": 1e-9, "maxiter": 500},
    )

    best_params = res.x if res.success and np.all(np.isfinite(res.x)) else init_params
    omega_pct = float(max(best_params[0], 1e-8))
    alpha = float(np.clip(best_params[1], 0.0, 0.50))
    beta = float(np.clip(best_params[2], 0.0, 0.997 - alpha))
    persistence = alpha + beta

    h_pct = conditional_variances(np.array([omega_pct, alpha, beta]))
    cond_vol_ann = pd.Series(
        (np.sqrt(h_pct) / 100.0) * np.sqrt(trading_days),
        index=clean.index,
        name="garch_volatility",
    )

    uncond_var_pct = omega_pct / max(1.0 - persistence, 1e-6)
    long_run_vol = float((np.sqrt(uncond_var_pct) / 100.0) * np.sqrt(trading_days))
    current_vol = float(cond_vol_ann.iloc[-1])

    forecast_vals = np.empty(forecast_horizon, dtype=float)
    h_next = omega_pct + alpha * (eps[-1] ** 2) + beta * h_pct[-1]
    for step in range(forecast_horizon):
        if step == 0:
            h_step = h_next
        else:
            h_step = uncond_var_pct + (persistence ** step) * (h_next - uncond_var_pct)
        forecast_vals[step] = (np.sqrt(max(h_step, 1e-10)) / 100.0) * np.sqrt(trading_days)

    forecast_idx = pd.RangeIndex(start=1, stop=forecast_horizon + 1, name="horizon_day")
    forecast_series = pd.Series(forecast_vals, index=forecast_idx, name="garch_forecast_vol")

    half_life = (
        float(np.log(0.5) / np.log(persistence))
        if 1e-6 < persistence < 0.9999
        else None
    )
    ll = -float(neg_log_likelihood(np.array([omega_pct, alpha, beta])))

    return GARCH11Result(
        omega=omega_pct / 10000.0,
        alpha=alpha,
        beta=beta,
        persistence=persistence,
        long_run_volatility=long_run_vol,
        current_volatility=current_vol,
        half_life_days=half_life,
        log_likelihood=ll,
        conditional_volatility=cond_vol_ann,
        forecast_volatility=forecast_series,
        converged=bool(res.success),
    )


def _variance_ratio(log_returns: np.ndarray, lag: int) -> float:
    n = log_returns.shape[0]
    if n <= lag * 2:
        return 1.0
    var_1 = float(np.var(log_returns, ddof=1))
    if var_1 <= 1e-14:
        return 1.0
    q_returns = np.convolve(log_returns, np.ones(lag), mode="valid")
    var_q = float(np.var(q_returns, ddof=1))
    return float(var_q / (lag * var_1))


def compute_hurst_exponent(prices: pd.Series) -> HurstResult:
    clean = prices.dropna().sort_index()
    clean = clean[clean > 0.0]
    if clean.shape[0] < 80:
        raise ValueError("At least 80 positive price observations are required for Hurst estimation.")

    log_returns = np.diff(np.log(clean.to_numpy(dtype=float)))
    n = log_returns.shape[0]
    max_window = max(24, n // 4)
    raw_lags = np.unique(np.geomspace(10, max_window, num=16).astype(int))
    valid_lags: list[int] = []
    rs_means: list[float] = []

    for lag in raw_lags:
        n_chunks = n // int(lag)
        if n_chunks < 2:
            continue
        chunks = log_returns[: n_chunks * int(lag)].reshape(n_chunks, int(lag))
        means = np.mean(chunks, axis=1, keepdims=True)
        deviations = np.cumsum(chunks - means, axis=1)
        r_vals = np.max(deviations, axis=1) - np.min(deviations, axis=1)
        s_vals = np.std(chunks, axis=1, ddof=1)
        valid = s_vals > 1e-12
        if np.any(valid):
            valid_lags.append(int(lag))
            rs_means.append(float(np.mean(r_vals[valid] / s_vals[valid])))

    lags_arr = np.asarray(valid_lags, dtype=float)
    rs_arr = np.asarray(rs_means, dtype=float)
    log_x = np.log(lags_arr)
    log_y = np.log(np.maximum(rs_arr, 1e-12))

    slope, intercept = np.polyfit(log_x, log_y, 1)
    y_pred = slope * log_x + intercept
    ss_res = float(np.sum((log_y - y_pred) ** 2))
    ss_tot = float(np.sum((log_y - np.mean(log_y)) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else 0.0
    hurst = float(np.clip(slope, 0.05, 0.99))

    if hurst >= 0.55:
        label = "Trending (Persistent)"
    elif hurst <= 0.45:
        label = "Mean-Reverting (Anti-Persistent)"
    else:
        label = "Random Walk (Brownian)"

    return HurstResult(
        hurst_exponent=hurst,
        regime_label=label,
        r_squared=r2,
        lags=lags_arr,
        rs_values=rs_arr,
        variance_ratio_5d=_variance_ratio(log_returns, 5),
        variance_ratio_21d=_variance_ratio(log_returns, 21),
    )


def fit_ornstein_uhlenbeck(prices: pd.Series, trading_days: int = 252) -> OrnsteinUhlenbeckResult:
    clean = prices.dropna().sort_index()
    clean = clean[clean > 0.0]
    if clean.shape[0] < 40:
        raise ValueError("At least 40 positive prices are required for Ornstein-Uhlenbeck fit.")

    log_p = np.log(clean.to_numpy(dtype=float))
    t = np.arange(log_p.shape[0], dtype=float)
    slope, intercept = np.polyfit(t, log_p, 1)
    detrended = log_p - (slope * t + intercept)

    x_lag = detrended[:-1]
    x_next = detrended[1:]
    design = np.column_stack([np.ones_like(x_lag), x_lag])
    coef, _, _, _ = np.linalg.lstsq(design, x_next, rcond=None)
    alpha_ar, phi_ar = float(coef[0]), float(coef[1])
    resid = x_next - (alpha_ar + phi_ar * x_lag)
    resid_std = float(np.std(resid, ddof=1))

    is_mr = 0.0 < phi_ar < 0.9999
    if is_mr:
        theta = float(-np.log(phi_ar))
        half_life: float | None = float(np.log(2.0) / theta)
        sigma = float(resid_std * np.sqrt(2.0 * theta / max(1.0 - phi_ar ** 2, 1e-12)))
    else:
        theta = 0.0
        half_life = None
        sigma = resid_std

    detrend_std = float(np.std(detrended, ddof=1))
    current_z = float(detrended[-1] / detrend_std) if detrend_std > 1e-12 else 0.0

    return OrnsteinUhlenbeckResult(
        theta=theta,
        equilibrium_intercept=float(intercept),
        sigma=sigma,
        half_life_days=half_life,
        trend_slope_annualized=float(np.expm1(slope * trading_days)),
        current_zscore=current_z,
        is_mean_reverting=is_mr,
    )


def run_kalman_trend_filter(
    prices: pd.Series,
    process_noise_level: float = 1e-4,
    process_noise_drift: float = 1e-7,
    observation_noise: float = 1e-3,
    trading_days: int = 252,
) -> KalmanTrendResult:
    clean = prices.dropna().sort_index()
    clean = clean[clean > 0.0]
    if clean.shape[0] < 20:
        raise ValueError("At least 20 positive price observations are required for Kalman filter.")

    y = np.log(clean.to_numpy(dtype=float))
    n = y.shape[0]
    f_mat = np.array([[1.0, 1.0], [0.0, 1.0]], dtype=float)
    h_vec = np.array([1.0, 0.0], dtype=float)
    q_mat = np.diag([process_noise_level, process_noise_drift])
    r_val = float(observation_noise)

    x_state = np.array([y[0], 0.0], dtype=float)
    p_cov = np.diag([1e-2, 1e-4])

    filtered_levels = np.empty(n, dtype=float)
    filtered_drifts = np.empty(n, dtype=float)
    std_innovs = np.empty(n, dtype=float)

    for idx in range(n):
        x_pred = f_mat @ x_state
        p_pred = f_mat @ p_cov @ f_mat.T + q_mat
        innov = float(y[idx] - h_vec @ x_pred)
        s_val = float(h_vec @ p_pred @ h_vec + r_val)
        k_gain = (p_pred @ h_vec) / max(s_val, 1e-12)
        x_state = x_pred + k_gain * innov
        p_cov = (np.eye(2) - np.outer(k_gain, h_vec)) @ p_pred

        filtered_levels[idx] = x_state[0]
        filtered_drifts[idx] = x_state[1]
        std_innovs[idx] = innov / np.sqrt(max(s_val, 1e-12))

    filtered_price = pd.Series(np.exp(filtered_levels), index=clean.index, name="kalman_trend_price")
    ann_drift = pd.Series(np.expm1(filtered_drifts * trading_days), index=clean.index, name="kalman_annualized_drift")
    innov_series = pd.Series(std_innovs, index=clean.index, name="kalman_standardized_innovation")

    return KalmanTrendResult(
        filtered_price=filtered_price,
        annualized_drift=ann_drift,
        standardized_innovations=innov_series,
        current_annualized_drift=float(ann_drift.iloc[-1]),
    )


def classify_volatility_regimes(
    returns: pd.Series,
    rolling_window: int = 21,
    trading_days: int = 252,
    max_iter: int = 100,
) -> VolatilityRegimeResult:
    clean = returns.dropna().sort_index()
    if clean.shape[0] < rolling_window + 20:
        raise ValueError("Insufficient returns for volatility regime classification.")

    rolling_vol = (clean.rolling(window=rolling_window).std(ddof=1) * np.sqrt(trading_days)).dropna()
    log_vol = np.log(np.maximum(rolling_vol.to_numpy(dtype=float), 1e-6))
    n = log_vol.shape[0]

    mu_0 = float(np.quantile(log_vol, 0.30))
    mu_1 = float(np.quantile(log_vol, 0.80))
    if abs(mu_1 - mu_0) < 1e-6:
        mu_1 = mu_0 + 0.1
    base_std = max(float(np.std(log_vol, ddof=1)), 0.05)
    sig_0 = base_std * 0.7
    sig_1 = base_std * 1.1
    pi_1 = 0.25

    gamma_1 = np.full(n, pi_1, dtype=float)
    for _ in range(max_iter):
        p0 = (1.0 - pi_1) * norm.pdf(log_vol, loc=mu_0, scale=max(sig_0, 1e-3))
        p1 = pi_1 * norm.pdf(log_vol, loc=mu_1, scale=max(sig_1, 1e-3))
        denom = np.maximum(p0 + p1, 1e-18)
        new_gamma_1 = p1 / denom
        new_gamma_0 = 1.0 - new_gamma_1

        w0 = float(np.sum(new_gamma_0))
        w1 = float(np.sum(new_gamma_1))
        if w0 < 1e-6 or w1 < 1e-6:
            break
        new_mu_0 = float(np.sum(new_gamma_0 * log_vol) / w0)
        new_mu_1 = float(np.sum(new_gamma_1 * log_vol) / w1)
        new_sig_0 = float(np.sqrt(np.sum(new_gamma_0 * (log_vol - new_mu_0) ** 2) / w0))
        new_sig_1 = float(np.sqrt(np.sum(new_gamma_1 * (log_vol - new_mu_1) ** 2) / w1))
        new_pi_1 = float(np.clip(w1 / n, 0.02, 0.98))

        if max(abs(new_mu_0 - mu_0), abs(new_mu_1 - mu_1)) < 1e-6:
            gamma_1 = new_gamma_1
            mu_0, mu_1, sig_0, sig_1, pi_1 = new_mu_0, new_mu_1, new_sig_0, new_sig_1, new_pi_1
            break
        gamma_1 = new_gamma_1
        mu_0, mu_1, sig_0, sig_1, pi_1 = new_mu_0, new_mu_1, new_sig_0, new_sig_1, new_pi_1

    if mu_0 > mu_1:
        mu_0, mu_1 = mu_1, mu_0
        gamma_1 = 1.0 - gamma_1

    states = (gamma_1 >= 0.5).astype(int)
    trans = np.zeros((2, 2), dtype=float)
    for idx in range(len(states) - 1):
        trans[states[idx], states[idx + 1]] += 1.0
    row_sums = trans.sum(axis=1, keepdims=True)
    trans = np.divide(trans, np.maximum(row_sums, 1.0))

    stress_prob = pd.Series(gamma_1, index=rolling_vol.index, name="stress_regime_probability")
    labels = pd.Series(
        np.where(states == 1, "High-Vol Stress", "Low-Vol Calm"),
        index=rolling_vol.index,
        name="volatility_regime",
    )

    return VolatilityRegimeResult(
        stress_probability=stress_prob,
        regime_labels=labels,
        calm_annualized_vol=float(np.exp(mu_0)),
        stress_annualized_vol=float(np.exp(mu_1)),
        stress_fraction=float(np.mean(states == 1)),
        transition_matrix=trans,
    )


def _trailing_return(prices: pd.Series, days: int) -> float | None:
    if prices.shape[0] <= days:
        return None
    past = float(prices.iloc[-(days + 1)])
    curr = float(prices.iloc[-1])
    if past <= 0.0:
        return None
    return (curr / past) - 1.0


def analyze_stock_stochastics(
    prices: pd.Series,
    ticker: str,
    trading_days: int = 252,
) -> StockStochasticProfile:
    clean = prices.dropna().sort_index()
    clean = clean[clean > 0.0]
    if clean.shape[0] < 80:
        raise ValueError(f"Insufficient price history for {ticker}.")

    returns = clean.pct_change(fill_method=None).dropna()
    n_obs = clean.shape[0]
    latest_price = float(clean.iloc[-1])

    years_full = max((n_obs - 1) / float(trading_days), 1e-6)
    cagr_full = float((latest_price / float(clean.iloc[0])) ** (1.0 / years_full) - 1.0)
    ret_3y = _trailing_return(clean, 756)
    cagr_3y = float((1.0 + ret_3y) ** (1.0 / 3.0) - 1.0) if ret_3y is not None and ret_3y > -1.0 else None

    sma_50 = float(clean.iloc[-50:].mean()) if n_obs >= 50 else None
    sma_200 = float(clean.iloc[-200:].mean()) if n_obs >= 200 else None
    if sma_50 is not None and sma_200 is not None:
        if latest_price > sma_50 > sma_200:
            trend_signal = "Strong Uptrend"
        elif sma_50 > sma_200:
            trend_signal = "Bullish Pullback"
        elif latest_price < sma_50 < sma_200:
            trend_signal = "Strong Downtrend"
        else:
            trend_signal = "Bearish Recovery"
    else:
        trend_signal = "Insufficient History"

    high_52w = float(clean.iloc[-min(252, n_obs) :].max())
    dist_52w = (latest_price / high_52w) - 1.0 if high_52w > 0.0 else None

    ret_arr = returns.to_numpy(dtype=float)
    jb_stat = jarque_bera(ret_arr)

    garch = fit_garch11_mle(returns, forecast_horizon=21, trading_days=trading_days)
    hurst = compute_hurst_exponent(clean)
    ou = fit_ornstein_uhlenbeck(clean, trading_days=trading_days)
    kalman = run_kalman_trend_filter(clean, trading_days=trading_days)
    regimes = classify_volatility_regimes(returns, rolling_window=21, trading_days=trading_days)

    return StockStochasticProfile(
        ticker=ticker,
        observations=n_obs,
        latest_price=latest_price,
        return_1m=_trailing_return(clean, 21),
        return_3m=_trailing_return(clean, 63),
        return_6m=_trailing_return(clean, 126),
        return_1y=_trailing_return(clean, 252),
        cagr_3y=cagr_3y,
        cagr_full=cagr_full,
        sma_50=sma_50,
        sma_200=sma_200,
        trend_signal=trend_signal,
        distance_from_52w_high=dist_52w,
        skewness=float(skew(ret_arr, bias=False)),
        excess_kurtosis=float(kurtosis(ret_arr, fisher=True, bias=False)),
        jarque_bera_pvalue=float(jb_stat.pvalue),
        garch=garch,
        hurst=hurst,
        ou=ou,
        kalman=kalman,
        regimes=regimes,
    )


def analyze_universe_stochastics(prices: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, StockStochasticProfile]]:
    profiles: dict[str, StockStochasticProfile] = {}
    rows: list[dict[str, object]] = []
    for col in prices.columns:
        series = prices[col].dropna()
        if series.shape[0] < 80:
            continue
        prof = analyze_stock_stochastics(series, ticker=str(col))
        profiles[str(col)] = prof
        rows.append(
            {
                "Ticker": str(col).replace(".NS", ""),
                "Latest Price": prof.latest_price,
                "1Y Return": prof.return_1y,
                "3Y CAGR": prof.cagr_3y,
                "Full CAGR": prof.cagr_full,
                "Trend Signal": prof.trend_signal,
                "Kalman Drift": prof.kalman.current_annualized_drift,
                "Hurst (H)": prof.hurst.hurst_exponent,
                "Fractal Regime": prof.hurst.regime_label,
                "GARCH Vol": prof.garch.current_volatility,
                "Long-Run Vol": prof.garch.long_run_volatility,
                "GARCH Persistence": prof.garch.persistence,
                "OU Half-Life (D)": prof.ou.half_life_days,
                "Trend Z-Score": prof.ou.current_zscore,
                "Excess Kurtosis": prof.excess_kurtosis,
                "Stress Prob": float(prof.regimes.stress_probability.iloc[-1]),
            }
        )
    summary_df = pd.DataFrame(rows)
    if not summary_df.empty:
        summary_df = summary_df.sort_values("Hurst (H)", ascending=False).reset_index(drop=True)
    return summary_df, profiles
