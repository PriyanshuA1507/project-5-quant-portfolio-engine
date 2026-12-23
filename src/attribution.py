from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import norm

from src.backtester import IndianTransactionCostModel
from src.data_loader import SECTOR_MAP


@dataclass(frozen=True)
class BrinsonAttributionResult:
    sector_table: pd.DataFrame
    portfolio_return: float
    benchmark_return: float
    total_active_return: float
    total_allocation_effect: float
    total_selection_effect: float
    total_interaction_effect: float
    reconciliation_error: float


@dataclass(frozen=True)
class NeweyWestAlphaResult:
    annualized_alpha: float
    beta: float
    r_squared: float
    hac_t_stat: float
    p_value: float
    hac_lags: int
    observations: int
    is_significant_95: bool
    is_significant_90: bool


@dataclass(frozen=True)
class INRTradeBlotterResult:
    total_capital: float
    invested_capital: float
    residual_cash: float
    deployment_ratio: float
    estimated_total_costs: float
    estimated_brokerage: float
    estimated_stt: float
    estimated_stamp_and_exchange: float
    estimated_slippage: float
    active_positions: int
    orders_table: pd.DataFrame


def compute_brinson_attribution(
    prices: pd.DataFrame,
    portfolio_weights: pd.Series,
    benchmark_weights: pd.Series | None = None,
    sector_map: dict[str, str] | None = None,
    lookback_days: int = 252,
) -> BrinsonAttributionResult:
    ordered = prices.sort_index().ffill().dropna(how="all")
    if ordered.shape[0] < 3:
        raise ValueError("At least 3 price observations are required for Brinson attribution.")

    effective_window = min(lookback_days, ordered.shape[0] - 1)
    start_prices = ordered.iloc[-(effective_window + 1)]
    end_prices = ordered.iloc[-1]
    valid_tickers = [
        str(col)
        for col in ordered.columns
        if pd.notna(start_prices[col]) and pd.notna(end_prices[col]) and float(start_prices[col]) > 0.0
    ]
    if not valid_tickers:
        raise ValueError("No valid tickers with positive start and end prices for attribution.")

    stock_returns = (end_prices[valid_tickers] / start_prices[valid_tickers]) - 1.0

    w_p = portfolio_weights.reindex(valid_tickers).fillna(0.0).clip(lower=0.0)
    if float(w_p.sum()) <= 1e-12:
        w_p = pd.Series(1.0 / len(valid_tickers), index=valid_tickers, dtype=float)
    else:
        w_p = w_p / float(w_p.sum())

    if benchmark_weights is not None:
        w_b = benchmark_weights.reindex(valid_tickers).fillna(0.0).clip(lower=0.0)
        if float(w_b.sum()) <= 1e-12:
            w_b = pd.Series(1.0 / len(valid_tickers), index=valid_tickers, dtype=float)
        else:
            w_b = w_b / float(w_b.sum())
    else:
        w_b = pd.Series(1.0 / len(valid_tickers), index=valid_tickers, dtype=float)

    sec_lookup = sector_map if sector_map is not None else SECTOR_MAP
    sectors = pd.Series({t: sec_lookup.get(t, "Other") for t in valid_tickers})

    unique_sectors = sorted(sectors.unique())
    rows: list[dict[str, object]] = []

    for sector in unique_sectors:
        members = [t for t in valid_tickers if sectors[t] == sector]
        wp_s = float(w_p.loc[members].sum())
        wb_s = float(w_b.loc[members].sum())

        rp_s = (
            float((w_p.loc[members] * stock_returns.loc[members]).sum() / wp_s)
            if wp_s > 1e-12
            else 0.0
        )
        rb_s = (
            float((w_b.loc[members] * stock_returns.loc[members]).sum() / wb_s)
            if wb_s > 1e-12
            else 0.0
        )

        allocation = (wp_s - wb_s) * rb_s
        selection = wb_s * (rp_s - rb_s)
        interaction = (wp_s - wb_s) * (rp_s - rb_s)
        total_effect = allocation + selection + interaction

        rows.append(
            {
                "Sector": sector,
                "Portfolio Weight": wp_s,
                "Benchmark Weight": wb_s,
                "Active Weight": wp_s - wb_s,
                "Portfolio Sector Return": rp_s,
                "Benchmark Sector Return": rb_s,
                "Allocation Effect": allocation,
                "Selection Effect": selection,
                "Interaction Effect": interaction,
                "Total Active Effect": total_effect,
            }
        )

    sector_df = pd.DataFrame(rows).sort_values("Total Active Effect", ascending=False).reset_index(drop=True)

    port_ret = float((w_p * stock_returns).sum())
    bench_ret = float((w_b * stock_returns).sum())
    active_ret = port_ret - bench_ret
    tot_alloc = float(sector_df["Allocation Effect"].sum())
    tot_sel = float(sector_df["Selection Effect"].sum())
    tot_inter = float(sector_df["Interaction Effect"].sum())
    recon_err = abs((tot_alloc + tot_sel + tot_inter) - active_ret)

    return BrinsonAttributionResult(
        sector_table=sector_df,
        portfolio_return=port_ret,
        benchmark_return=bench_ret,
        total_active_return=active_ret,
        total_allocation_effect=tot_alloc,
        total_selection_effect=tot_sel,
        total_interaction_effect=tot_inter,
        reconciliation_error=recon_err,
    )


def compute_newey_west_alpha_test(
    portfolio_returns: pd.Series,
    benchmark_returns: pd.Series,
    risk_free_rate: float = 0.065,
    trading_days: int = 252,
    max_lags: int | None = None,
) -> NeweyWestAlphaResult:
    aligned = pd.concat(
        [portfolio_returns.rename("p"), benchmark_returns.rename("b")],
        axis=1,
    ).dropna()
    n = aligned.shape[0]
    if n < 30:
        raise ValueError("At least 30 overlapping observations are required for Newey-West alpha test.")

    daily_rf = (1.0 + risk_free_rate) ** (1.0 / float(trading_days)) - 1.0
    y = (aligned["p"] - daily_rf).to_numpy(dtype=float)
    x_mkt = (aligned["b"] - daily_rf).to_numpy(dtype=float)
    x_mat = np.column_stack([np.ones(n, dtype=float), x_mkt])

    xtx_inv = np.linalg.inv(x_mat.T @ x_mat)
    params = xtx_inv @ (x_mat.T @ y)
    alpha_daily = float(params[0])
    beta_val = float(params[1])

    fitted = x_mat @ params
    resid = y - fitted
    ss_res = float(np.sum(resid ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 1e-14 else 0.0

    lags = max_lags if max_lags is not None else max(1, int(np.floor(4.0 * ((n / 100.0) ** (2.0 / 9.0)))))
    scores = x_mat * resid[:, None]
    s_hat = scores.T @ scores
    for lag in range(1, min(lags, n - 1) + 1):
        weight = 1.0 - (float(lag) / float(lags + 1))
        gamma_l = scores[lag:].T @ scores[:-lag]
        s_hat = s_hat + weight * (gamma_l + gamma_l.T)

    cov_hac = xtx_inv @ s_hat @ xtx_inv
    se_alpha_daily = float(np.sqrt(max(cov_hac[0, 0], 1e-18)))
    t_stat = alpha_daily / se_alpha_daily if se_alpha_daily > 1e-14 else 0.0
    p_val = float(2.0 * (1.0 - norm.cdf(abs(t_stat))))

    return NeweyWestAlphaResult(
        annualized_alpha=alpha_daily * float(trading_days),
        beta=beta_val,
        r_squared=r2,
        hac_t_stat=float(t_stat),
        p_value=p_val,
        hac_lags=lags,
        observations=n,
        is_significant_95=p_val < 0.05,
        is_significant_90=p_val < 0.10,
    )


def generate_inr_trade_blotter(
    latest_prices: pd.Series,
    target_weights: pd.Series,
    total_capital: float = 1_000_000.0,
    cost_model: IndianTransactionCostModel | None = None,
    sector_map: dict[str, str] | None = None,
    min_weight_threshold: float = 1e-4,
) -> INRTradeBlotterResult:
    if total_capital <= 0.0:
        raise ValueError("total_capital must be strictly positive.")
    costs = cost_model or IndianTransactionCostModel()
    sec_lookup = sector_map if sector_map is not None else SECTOR_MAP

    valid_idx = [
        str(t)
        for t in target_weights.index
        if t in latest_prices.index
        and pd.notna(latest_prices[t])
        and float(latest_prices[t]) > 0.0
        and float(target_weights[t]) >= min_weight_threshold
    ]
    if not valid_idx:
        return INRTradeBlotterResult(
            total_capital=total_capital,
            invested_capital=0.0,
            residual_cash=total_capital,
            deployment_ratio=0.0,
            estimated_total_costs=0.0,
            estimated_brokerage=0.0,
            estimated_stt=0.0,
            estimated_stamp_and_exchange=0.0,
            estimated_slippage=0.0,
            active_positions=0,
            orders_table=pd.DataFrame(),
        )

    weights_clean = target_weights.loc[valid_idx].clip(lower=0.0)
    weights_clean = weights_clean / float(weights_clean.sum())

    rows: list[dict[str, object]] = []
    invested_total = 0.0

    for ticker in valid_idx:
        ltp = float(latest_prices[ticker])
        w_target = float(weights_clean[ticker])
        target_inr = total_capital * w_target
        qty = int(np.floor(target_inr / ltp))
        order_val = float(qty * ltp)
        invested_total += order_val

        brokerage = order_val * (costs.brokerage_bps / 10000.0)
        stt = order_val * (costs.stt_bps / 10000.0)
        stamp_exch = order_val * ((costs.exchange_sebi_gst_bps + costs.stamp_duty_buy_bps) / 10000.0)
        slippage = order_val * (costs.slippage_bps / 10000.0)
        est_cost = brokerage + stt + stamp_exch + slippage

        rows.append(
            {
                "Stock": ticker.replace(".NS", ""),
                "Ticker": ticker,
                "Sector": sec_lookup.get(ticker, "Other"),
                "LTP (₹)": ltp,
                "Target Weight": w_target,
                "Qty (Shares)": qty,
                "Order Value (₹)": order_val,
                "Actual Weight": order_val / total_capital,
                "Weight Drift": (order_val / total_capital) - w_target,
                "Est. Taxes & Slippage (₹)": est_cost,
            }
        )

    orders_df = pd.DataFrame(rows).sort_values("Order Value (₹)", ascending=False).reset_index(drop=True)
    residual_cash = max(total_capital - invested_total, 0.0)
    tot_brok = invested_total * (costs.brokerage_bps / 10000.0)
    tot_stt = invested_total * (costs.stt_bps / 10000.0)
    tot_stamp_exch = invested_total * ((costs.exchange_sebi_gst_bps + costs.stamp_duty_buy_bps) / 10000.0)
    tot_slip = invested_total * (costs.slippage_bps / 10000.0)
    tot_costs = tot_brok + tot_stt + tot_stamp_exch + tot_slip
    active_count = int((orders_df["Qty (Shares)"] > 0).sum())

    return INRTradeBlotterResult(
        total_capital=total_capital,
        invested_capital=invested_total,
        residual_cash=residual_cash,
        deployment_ratio=invested_total / total_capital,
        estimated_total_costs=tot_costs,
        estimated_brokerage=tot_brok,
        estimated_stt=tot_stt,
        estimated_stamp_and_exchange=tot_stamp_exch,
        estimated_slippage=tot_slip,
        active_positions=active_count,
        orders_table=orders_df,
    )
