from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.backtester import IndianTransactionCostModel
from src.data_loader import SECTOR_MAP
from src.risk_analytics import PerformanceSummary, compute_performance_summary


@dataclass(frozen=True)
class ADFTestResult:
    adf_statistic: float
    critical_1pct: float
    critical_5pct: float
    critical_10pct: float
    approx_p_value: float
    lags_used: int
    is_stationary_5pct: bool


@dataclass(frozen=True)
class PairCointegrationCandidate:
    ticker_y: str
    ticker_x: str
    sector: str
    correlation: float
    ols_hedge_ratio: float
    adf_statistic: float
    approx_p_value: float
    is_cointegrated_5pct: bool
    spread_half_life_days: float | None
    current_zscore: float


@dataclass(frozen=True)
class KalmanPairBacktestResult:
    ticker_y: str
    ticker_x: str
    hedge_ratio_series: pd.Series
    spread_series: pd.Series
    zscore_series: pd.Series
    position_series: pd.Series
    gross_returns: pd.Series
    net_returns: pd.Series
    equity_curve: pd.Series
    n_trades: int
    summary: PerformanceSummary


def _approx_adf_p_value(stat: float, is_coint: bool = False) -> float:
    if is_coint:
        grid_t = np.array([-4.35, -3.90, -3.34, -3.04, -2.50, -1.80, -0.50])
        grid_p = np.array([0.002, 0.01, 0.05, 0.10, 0.25, 0.55, 0.95])
    else:
        grid_t = np.array([-3.96, -3.43, -2.86, -2.57, -2.00, -1.25, 0.0])
        grid_p = np.array([0.002, 0.01, 0.05, 0.10, 0.28, 0.65, 0.96])
    return float(np.interp(stat, grid_t, grid_p))


def augmented_dickey_fuller_test(
    series: pd.Series | np.ndarray,
    max_lags: int | None = None,
    is_cointegration_residual: bool = False,
) -> ADFTestResult:
    arr = np.asarray(series, dtype=float)
    arr = arr[np.isfinite(arr)]
    n = arr.shape[0]
    if n < 30:
        raise ValueError("At least 30 finite observations are required for ADF test.")

    lags = max_lags if max_lags is not None else max(1, min(8, int(np.floor(12.0 * ((n / 100.0) ** 0.25)))))
    dy = np.diff(arr)
    y_lag = arr[:-1]

    start = lags
    target = dy[start:]
    cols = [np.ones_like(target), y_lag[start:]]
    for lag in range(1, lags + 1):
        cols.append(dy[start - lag : dy.shape[0] - lag])
    x_mat = np.column_stack(cols)

    xtx_inv = np.linalg.pinv(x_mat.T @ x_mat)
    beta = xtx_inv @ (x_mat.T @ target)
    resid = target - x_mat @ beta
    dof = max(target.shape[0] - x_mat.shape[1], 1)
    sigma2 = float(np.sum(resid ** 2) / dof)
    se_gamma = float(np.sqrt(max(sigma2 * xtx_inv[1, 1], 1e-18)))
    t_stat = float(beta[1] / se_gamma)

    if is_cointegration_residual:
        c1, c5, c10 = -3.90, -3.34, -3.04
    else:
        c1, c5, c10 = -3.43, -2.86, -2.57

    return ADFTestResult(
        adf_statistic=t_stat,
        critical_1pct=c1,
        critical_5pct=c5,
        critical_10pct=c10,
        approx_p_value=_approx_adf_p_value(t_stat, is_coint=is_cointegration_residual),
        lags_used=lags,
        is_stationary_5pct=t_stat < c5,
    )


def _spread_half_life(spread: np.ndarray) -> float | None:
    if spread.shape[0] < 20:
        return None
    x_lag = spread[:-1]
    dx = np.diff(spread)
    design = np.column_stack([np.ones_like(x_lag), x_lag])
    coef, _, _, _ = np.linalg.lstsq(design, dx, rcond=None)
    lam = float(coef[1])
    if lam >= -1e-6:
        return None
    return float(-np.log(2.0) / lam)


def estimate_kalman_hedge_ratio(
    price_y: pd.Series,
    price_x: pd.Series,
    delta: float = 1e-4,
    obs_variance: float = 1e-3,
) -> tuple[pd.Series, pd.Series]:
    aligned = pd.concat([price_y.rename("y"), price_x.rename("x")], axis=1).dropna()
    log_y = np.log(aligned["y"].to_numpy(dtype=float))
    log_x = np.log(aligned["x"].to_numpy(dtype=float))
    n = aligned.shape[0]

    q_cov = (delta / max(1.0 - delta, 1e-6)) * np.eye(2, dtype=float)
    theta = np.array([0.0, 1.0], dtype=float)
    p_cov = np.eye(2, dtype=float) * 1.0

    betas = np.empty(n, dtype=float)
    spreads = np.empty(n, dtype=float)

    for t in range(n):
        f_vec = np.array([1.0, log_x[t]], dtype=float)
        p_pred = p_cov + q_cov
        y_hat = float(f_vec @ theta)
        err = float(log_y[t] - y_hat)
        s_val = float(f_vec @ p_pred @ f_vec + obs_variance)
        k_gain = (p_pred @ f_vec) / max(s_val, 1e-12)
        theta = theta + k_gain * err
        p_cov = p_pred - np.outer(k_gain, f_vec) @ p_pred

        betas[t] = theta[1]
        spreads[t] = err

    return (
        pd.Series(betas, index=aligned.index, name="kalman_hedge_ratio"),
        pd.Series(spreads, index=aligned.index, name="kalman_spread"),
    )


def scan_cointegrated_pairs(
    prices: pd.DataFrame,
    sector_map: dict[str, str] | None = None,
    same_sector_only: bool = True,
    min_observations: int = 250,
) -> list[PairCointegrationCandidate]:
    sec_lookup = sector_map if sector_map is not None else SECTOR_MAP
    tickers = list(prices.columns)
    candidates: list[PairCointegrationCandidate] = []

    for i in range(len(tickers)):
        for j in range(i + 1, len(tickers)):
            t_y, t_x = str(tickers[i]), str(tickers[j])
            sec_y = sec_lookup.get(t_y, "Other")
            sec_x = sec_lookup.get(t_x, "Other")
            if same_sector_only and (sec_y != sec_x or sec_y in {"Other", "Gold ETF", "Liquid Debt"}):
                continue

            pair = pd.concat([prices[t_y].rename("y"), prices[t_x].rename("x")], axis=1).dropna()
            pair = pair[(pair["y"] > 0.0) & (pair["x"] > 0.0)]
            if pair.shape[0] < min_observations:
                continue

            log_y = np.log(pair["y"].to_numpy(dtype=float))
            log_x = np.log(pair["x"].to_numpy(dtype=float))
            corr = float(pair["y"].pct_change().corr(pair["x"].pct_change()))

            design = np.column_stack([np.ones_like(log_x), log_x])
            coef, _, _, _ = np.linalg.lstsq(design, log_y, rcond=None)
            hedge_beta = float(coef[1])
            resid = log_y - (coef[0] + hedge_beta * log_x)

            adf = augmented_dickey_fuller_test(resid, is_cointegration_residual=True)
            hl = _spread_half_life(resid)

            recent_std = float(np.std(resid[-63:], ddof=1)) if resid.shape[0] >= 63 else float(np.std(resid, ddof=1))
            recent_mean = float(np.mean(resid[-63:])) if resid.shape[0] >= 63 else float(np.mean(resid))
            curr_z = float((resid[-1] - recent_mean) / recent_std) if recent_std > 1e-12 else 0.0

            candidates.append(
                PairCointegrationCandidate(
                    ticker_y=t_y,
                    ticker_x=t_x,
                    sector=sec_y if sec_y == sec_x else f"{sec_y}/{sec_x}",
                    correlation=corr,
                    ols_hedge_ratio=hedge_beta,
                    adf_statistic=adf.adf_statistic,
                    approx_p_value=adf.approx_p_value,
                    is_cointegrated_5pct=adf.is_stationary_5pct,
                    spread_half_life_days=hl,
                    current_zscore=curr_z,
                )
            )

    candidates.sort(key=lambda item: item.adf_statistic)
    return candidates


def backtest_kalman_pair(
    price_y: pd.Series,
    price_x: pd.Series,
    ticker_y: str,
    ticker_x: str,
    entry_z: float = 2.0,
    exit_z: float = 0.5,
    z_window: int = 42,
    risk_free_rate: float = 0.065,
    cost_model: IndianTransactionCostModel | None = None,
) -> KalmanPairBacktestResult:
    aligned = pd.concat([price_y.rename("y"), price_x.rename("x")], axis=1).dropna()
    if aligned.shape[0] < z_window + 30:
        raise ValueError("Insufficient overlapping prices for Kalman pair backtest.")

    costs = cost_model or IndianTransactionCostModel()
    hedge_beta, spread = estimate_kalman_hedge_ratio(aligned["y"], aligned["x"])
    roll_mean = spread.rolling(z_window).mean()
    roll_std = spread.rolling(z_window).std(ddof=1).replace(0.0, np.nan)
    zscore = ((spread - roll_mean) / roll_std).fillna(0.0)

    ret_y = aligned["y"].pct_change(fill_method=None).fillna(0.0).to_numpy(dtype=float)
    ret_x = aligned["x"].pct_change(fill_method=None).fillna(0.0).to_numpy(dtype=float)
    beta_arr = hedge_beta.to_numpy(dtype=float)
    z_arr = zscore.to_numpy(dtype=float)

    n = aligned.shape[0]
    positions = np.zeros(n, dtype=float)
    gross_ret = np.zeros(n, dtype=float)
    net_ret = np.zeros(n, dtype=float)

    curr_pos = 0.0
    trades = 0
    one_way_rate = 0.5 * (costs.buy_cost_rate + costs.sell_cost_rate)

    for t in range(z_window + 1, n):
        signal_z = z_arr[t - 1]
        prev_beta = float(np.clip(abs(beta_arr[t - 1]), 0.25, 3.0))
        new_pos = curr_pos
        if curr_pos == 0.0:
            if signal_z <= -entry_z:
                new_pos = 1.0
            elif signal_z >= entry_z:
                new_pos = -1.0
        else:
            if abs(signal_z) <= exit_z:
                new_pos = 0.0

        pos_change = abs(new_pos - curr_pos)
        if pos_change > 0.0:
            trades += 1
        curr_pos = new_pos
        positions[t] = curr_pos

        norm_denom = 1.0 + prev_beta
        leg_y_w = curr_pos / norm_denom
        leg_x_w = -(curr_pos * prev_beta) / norm_denom
        g_r = leg_y_w * ret_y[t] + leg_x_w * ret_x[t]
        tx_cost = pos_change * one_way_rate
        gross_ret[t] = g_r
        net_ret[t] = g_r - tx_cost

    active_slice = slice(z_window + 1, n)
    idx_active = aligned.index[active_slice]
    gross_s = pd.Series(gross_ret[active_slice], index=idx_active, name="pair_gross")
    net_s = pd.Series(net_ret[active_slice], index=idx_active, name="pair_net")
    eq_curve = (1.0 + net_s).cumprod()
    summary = compute_performance_summary(net_s, risk_free_rate=risk_free_rate)

    return KalmanPairBacktestResult(
        ticker_y=ticker_y,
        ticker_x=ticker_x,
        hedge_ratio_series=hedge_beta.iloc[active_slice],
        spread_series=spread.iloc[active_slice],
        zscore_series=zscore.iloc[active_slice],
        position_series=pd.Series(positions[active_slice], index=idx_active, name="position"),
        gross_returns=gross_s,
        net_returns=net_s,
        equity_curve=eq_curve,
        n_trades=trades,
        summary=summary,
    )
