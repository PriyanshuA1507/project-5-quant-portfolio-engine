from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import norm

from src.backtester import BacktestConfig, IndianTransactionCostModel, compare_strategies
from src.optimizer import _estimate_moments, _project_weights_onto_simplex_box


@dataclass(frozen=True)
class MultiFactorRegressionResult:
    annualized_alpha: float
    alpha_hac_t_stat: float
    alpha_p_value: float
    r_squared: float
    adjusted_r_squared: float
    observations: int
    factor_loadings: pd.DataFrame
    rolling_betas: pd.DataFrame


@dataclass(frozen=True)
class KellyAllocationResult:
    kelly_fraction: float
    weights: pd.Series
    expected_return: float
    volatility: float
    sharpe_ratio: float
    geometric_growth_rate: float
    gross_leverage: float
    comparison_table: pd.DataFrame


def build_long_short_factor_returns(
    prices: pd.DataFrame,
    benchmark_prices: pd.Series,
    fundamentals: pd.DataFrame | None = None,
    risk_free_rate: float = 0.065,
) -> pd.DataFrame:
    zero_costs = IndianTransactionCostModel(
        brokerage_bps=0.0,
        stt_bps=0.0,
        exchange_sebi_gst_bps=0.0,
        stamp_duty_buy_bps=0.0,
        slippage_bps=0.0,
    )
    cfg = BacktestConfig(
        rebalance_frequency="Q",
        top_n=max(4, prices.shape[1] // 3),
        risk_free_rate=risk_free_rate,
        cost_model=zero_costs,
    )
    res = compare_strategies(
        prices=prices,
        benchmark_prices=benchmark_prices,
        fundamentals=fundamentals,
        strategies=("momentum", "low_volatility", "value", "quality", "equal_weight"),
        base_config=cfg,
    )
    daily_rf = (1.0 + risk_free_rate) ** (1.0 / 252.0) - 1.0
    ew = res["equal_weight"].gross_returns
    mkt_ret = res["equal_weight"].benchmark_returns
    if mkt_ret is None:
        mkt_ret = ew

    factors = pd.DataFrame(
        {
            "MKT_RF": mkt_ret - daily_rf,
            "MOM": res["momentum"].gross_returns - ew,
            "LOW_VOL": res["low_volatility"].gross_returns - ew,
            "VALUE": res["value"].gross_returns - ew,
            "QUALITY": res["quality"].gross_returns - ew,
        }
    ).dropna()
    return factors


def run_multifactor_style_regression(
    portfolio_returns: pd.Series,
    factor_returns: pd.DataFrame,
    risk_free_rate: float = 0.065,
    trading_days: int = 252,
    rolling_window: int = 126,
) -> MultiFactorRegressionResult:
    aligned = pd.concat([portfolio_returns.rename("port"), factor_returns], axis=1).dropna()
    n = aligned.shape[0]
    factor_cols = list(factor_returns.columns)
    k = len(factor_cols)
    if n <= k + 15:
        raise ValueError("Insufficient overlapping observations for multi-factor regression.")

    daily_rf = (1.0 + risk_free_rate) ** (1.0 / float(trading_days)) - 1.0
    y = (aligned["port"] - daily_rf).to_numpy(dtype=float)
    x_factors = aligned[factor_cols].to_numpy(dtype=float)
    x_mat = np.column_stack([np.ones(n, dtype=float), x_factors])

    xtx_inv = np.linalg.pinv(x_mat.T @ x_mat)
    params = xtx_inv @ (x_mat.T @ y)
    fitted = x_mat @ params
    resid = y - fitted

    ss_res = float(np.sum(resid ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 1e-14 else 0.0
    adj_r2 = float(1.0 - (1.0 - r2) * (n - 1) / max(n - k - 1, 1))

    lags = max(1, int(np.floor(4.0 * ((n / 100.0) ** (2.0 / 9.0)))))
    scores = x_mat * resid[:, None]
    s_hat = scores.T @ scores
    for lag in range(1, min(lags, n - 1) + 1):
        weight = 1.0 - (float(lag) / float(lags + 1))
        gamma_l = scores[lag:].T @ scores[:-lag]
        s_hat = s_hat + weight * (gamma_l + gamma_l.T)

    cov_hac = xtx_inv @ s_hat @ xtx_inv
    se_vec = np.sqrt(np.maximum(np.diag(cov_hac), 1e-18))
    t_stats = params / se_vec
    p_vals = 2.0 * (1.0 - norm.cdf(np.abs(t_stats)))

    corr_f = np.corrcoef(x_factors, rowvar=False)
    if k == 1:
        vifs = np.array([1.0], dtype=float)
    else:
        vifs = np.diag(np.linalg.pinv(corr_f))

    loading_rows: list[dict[str, object]] = []
    for idx, fname in enumerate(factor_cols):
        loading_rows.append(
            {
                "Factor": fname,
                "Beta Exposure": float(params[idx + 1]),
                "HAC t-Stat": float(t_stats[idx + 1]),
                "p-Value": float(p_vals[idx + 1]),
                "VIF": float(max(vifs[idx], 1.0)),
                "Significant (95%)": bool(p_vals[idx + 1] < 0.05),
            }
        )
    loadings_df = pd.DataFrame(loading_rows)

    rolling_rows: list[dict[str, float]] = []
    rolling_dates: list[pd.Timestamp] = []
    step = 5
    for end_i in range(rolling_window, n + 1, step):
        sub_y = y[end_i - rolling_window : end_i]
        sub_x = x_mat[end_i - rolling_window : end_i]
        sub_b = np.linalg.pinv(sub_x.T @ sub_x) @ (sub_x.T @ sub_y)
        rolling_dates.append(pd.Timestamp(aligned.index[end_i - 1]))
        rolling_rows.append({fname: float(sub_b[idx + 1]) for idx, fname in enumerate(factor_cols)})

    rolling_df = pd.DataFrame(rolling_rows, index=rolling_dates) if rolling_rows else pd.DataFrame(columns=factor_cols)

    return MultiFactorRegressionResult(
        annualized_alpha=float(params[0] * trading_days),
        alpha_hac_t_stat=float(t_stats[0]),
        alpha_p_value=float(p_vals[0]),
        r_squared=r2,
        adjusted_r_squared=adj_r2,
        observations=n,
        factor_loadings=loadings_df,
        rolling_betas=rolling_df,
    )


def compute_fractional_kelly_allocation(
    returns: pd.DataFrame,
    kelly_fraction: float = 0.5,
    risk_free_rate: float = 0.065,
    max_weight: float = 0.20,
    trading_days: int = 252,
) -> KellyAllocationResult:
    if not 0.05 <= kelly_fraction <= 1.0:
        raise ValueError("kelly_fraction must lie in [0.05, 1.0].")
    mu, cov, tickers, _ = _estimate_moments(returns, trading_days=trading_days, covariance_shrinkage=None)
    n = len(tickers)
    excess_mu = mu - risk_free_rate
    raw_full_kelly = np.linalg.solve(cov, excess_mu)
    long_only_full = np.maximum(raw_full_kelly, 0.0)
    if float(long_only_full.sum()) <= 1e-12:
        long_only_full = np.full(n, 1.0 / n, dtype=float)

    def evaluate_fraction(frac: float) -> tuple[np.ndarray, float, float, float, float, float]:
        scaled = long_only_full * frac
        raw_lev = float(np.sum(scaled))
        effective_cap = max(max_weight, 1.0 / max(n, 1) + 1e-6)
        if raw_lev > 1.0:
            w_arr = _project_weights_onto_simplex_box(scaled / raw_lev, 0.0, min(1.0, effective_cap))
            cash_w = 0.0
        else:
            w_arr = np.minimum(scaled, min(1.0, effective_cap))
            cash_w = max(1.0 - float(np.sum(w_arr)), 0.0)
        exp_r = float(w_arr @ mu + cash_w * risk_free_rate)
        vol = float(np.sqrt(max(w_arr @ cov @ w_arr, 0.0)))
        sharpe = (exp_r - risk_free_rate) / vol if vol > 1e-12 else 0.0
        geom_g = exp_r - 0.5 * (vol ** 2)
        return w_arr, exp_r, vol, sharpe, geom_g, float(np.sum(w_arr))

    comp_rows: list[dict[str, object]] = []
    for label, f_val in [("Quarter Kelly (0.25x)", 0.25), ("Half Kelly (0.50x)", 0.50), ("Three-Quarter Kelly (0.75x)", 0.75), ("Full Kelly (1.00x)", 1.00)]:
        _, er, vl, sh, gg, lv = evaluate_fraction(f_val)
        comp_rows.append(
            {
                "Kelly Profile": label,
                "Equity Exposure": lv,
                "Expected Return": er,
                "Annual Volatility": vl,
                "Sharpe Ratio": sh,
                "Geometric Growth Rate": gg,
            }
        )

    chosen_w, chosen_er, chosen_vol, chosen_sh, chosen_gg, chosen_lev = evaluate_fraction(kelly_fraction)
    return KellyAllocationResult(
        kelly_fraction=kelly_fraction,
        weights=pd.Series(chosen_w, index=tickers, dtype=float, name=f"Kelly ({kelly_fraction:.2f}x)"),
        expected_return=chosen_er,
        volatility=chosen_vol,
        sharpe_ratio=chosen_sh,
        geometric_growth_rate=chosen_gg,
        gross_leverage=chosen_lev,
        comparison_table=pd.DataFrame(comp_rows),
    )
