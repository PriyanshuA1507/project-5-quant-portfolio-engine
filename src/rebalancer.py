from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from src.backtester import IndianTransactionCostModel
from src.data_loader import SECTOR_MAP
from src.optimizer import (
    OptimizationResult,
    _build_result,
    _estimate_moments,
    _validate_bounds,
)


@dataclass(frozen=True)
class HoldingPosition:
    ticker: str
    quantity: int
    avg_buy_price: float
    holding_days: int = 400


@dataclass(frozen=True)
class IndianTaxRules:
    stcg_rate: float = 0.20
    ltcg_rate: float = 0.125
    ltcg_annual_exemption_inr: float = 125_000.0
    ltcg_holding_threshold_days: int = 365


@dataclass(frozen=True)
class TurnoverPenalizedResult:
    portfolio: OptimizationResult
    one_way_turnover: float
    turnover_penalty_lambda: float


@dataclass(frozen=True)
class TaxAwareRebalanceResult:
    current_equity_value: float
    cash_infusion: float
    total_portfolio_value: float
    total_buy_value: float
    total_sell_value: float
    realized_stcg: float
    realized_ltcg: float
    taxable_ltcg: float
    estimated_stcg_tax: float
    estimated_ltcg_tax: float
    estimated_total_tax: float
    estimated_transaction_costs: float
    post_rebalance_cash: float
    one_way_turnover: float
    delta_orders: pd.DataFrame


def optimize_turnover_penalized_portfolio(
    returns: pd.DataFrame,
    current_weights: pd.Series,
    turnover_penalty: float = 0.015,
    risk_aversion: float = 2.5,
    risk_free_rate: float = 0.065,
    min_weight: float = 0.0,
    max_weight: float = 0.15,
    trading_days: int = 252,
) -> TurnoverPenalizedResult:
    mu, cov, tickers, shrink = _estimate_moments(
        returns,
        trading_days=trading_days,
        covariance_shrinkage=None,
    )
    n = len(tickers)
    min_w, max_w = _validate_bounds(n, min_weight, max_weight)
    w_curr = current_weights.reindex(tickers).fillna(0.0).clip(lower=0.0).to_numpy(dtype=float)
    if float(w_curr.sum()) > 1e-12:
        w_curr = w_curr / float(w_curr.sum())
    else:
        w_curr = np.full(n, 1.0 / n, dtype=float)

    excess_mu = mu - risk_free_rate
    lam = float(max(turnover_penalty, 0.0))

    def objective(z: np.ndarray) -> float:
        w = z[:n]
        u = z[n : 2 * n]
        v = z[2 * n :]
        utility_loss = 0.5 * risk_aversion * float(w @ cov @ w) - float(w @ excess_mu)
        l1_turnover = 0.5 * float(np.sum(u + v))
        return utility_loss + lam * l1_turnover

    def gradient(z: np.ndarray) -> np.ndarray:
        w = z[:n]
        grad_w = risk_aversion * (cov @ w) - excess_mu
        grad_uv = np.full(2 * n, 0.5 * lam, dtype=float)
        return np.concatenate([grad_w, grad_uv])

    z0 = np.concatenate([w_curr, np.zeros(n, dtype=float), np.zeros(n, dtype=float)])
    bounds = [(min_w, max_w)] * n + [(0.0, 1.0)] * (2 * n)
    constraints = [
        {"type": "eq", "fun": lambda z: float(np.sum(z[:n]) - 1.0)},
        {"type": "eq", "fun": lambda z: z[:n] - w_curr - z[n : 2 * n] + z[2 * n :]},
    ]

    res = minimize(
        objective,
        z0,
        jac=gradient,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"ftol": 1e-11, "maxiter": 1000},
    )
    opt_w = res.x[:n] if res.success else w_curr
    port = _build_result(
        strategy=f"Turnover-Penalized (λ={lam:.3f})",
        weights_arr=opt_w,
        mu=mu,
        cov=cov,
        tickers=tickers,
        risk_free_rate=risk_free_rate,
        min_weight=min_w,
        max_weight=max_w,
        success=bool(res.success),
        message=str(res.message),
        shrinkage_intensity=shrink,
    )
    one_way_to = 0.5 * float(np.sum(np.abs(port.weights.to_numpy(dtype=float) - w_curr)))
    return TurnoverPenalizedResult(
        portfolio=port,
        one_way_turnover=one_way_to,
        turnover_penalty_lambda=lam,
    )


def compute_tax_aware_rebalance_plan(
    latest_prices: pd.Series,
    current_holdings: list[HoldingPosition],
    target_weights: pd.Series,
    cash_infusion: float = 0.0,
    cost_model: IndianTransactionCostModel | None = None,
    tax_rules: IndianTaxRules | None = None,
    sector_map: dict[str, str] | None = None,
) -> TaxAwareRebalanceResult:
    costs = cost_model or IndianTransactionCostModel()
    taxes = tax_rules or IndianTaxRules()
    sec_lookup = sector_map if sector_map is not None else SECTOR_MAP

    holdings_map: dict[str, HoldingPosition] = {pos.ticker: pos for pos in current_holdings}
    universe = sorted(
        {
            str(t)
            for t in [*holdings_map.keys(), *target_weights.index]
            if t in latest_prices.index and pd.notna(latest_prices[t]) and float(latest_prices[t]) > 0.0
        }
    )

    current_equity_val = sum(
        float(pos.quantity) * float(latest_prices[t])
        for t, pos in holdings_map.items()
        if t in latest_prices.index and pd.notna(latest_prices[t])
    )
    total_val = current_equity_val + float(cash_infusion)
    if total_val <= 0.0 or not universe:
        return TaxAwareRebalanceResult(
            current_equity_value=current_equity_val,
            cash_infusion=float(cash_infusion),
            total_portfolio_value=total_val,
            total_buy_value=0.0,
            total_sell_value=0.0,
            realized_stcg=0.0,
            realized_ltcg=0.0,
            taxable_ltcg=0.0,
            estimated_stcg_tax=0.0,
            estimated_ltcg_tax=0.0,
            estimated_total_tax=0.0,
            estimated_transaction_costs=0.0,
            post_rebalance_cash=max(total_val, 0.0),
            one_way_turnover=0.0,
            delta_orders=pd.DataFrame(),
        )

    w_target = target_weights.reindex(universe).fillna(0.0).clip(lower=0.0)
    if float(w_target.sum()) > 1e-12:
        w_target = w_target / float(w_target.sum())

    rows: list[dict[str, object]] = []
    tot_buy = 0.0
    tot_sell = 0.0
    tot_stcg = 0.0
    tot_ltcg = 0.0
    tot_tx_cost = 0.0

    for ticker in universe:
        ltp = float(latest_prices[ticker])
        pos = holdings_map.get(ticker)
        curr_qty = int(pos.quantity) if pos is not None else 0
        avg_cost = float(pos.avg_buy_price) if pos is not None else ltp
        hold_days = int(pos.holding_days) if pos is not None else 0

        curr_val = float(curr_qty) * ltp
        tgt_w = float(w_target[ticker])
        target_qty = int(np.floor((total_val * tgt_w) / ltp))
        delta_qty = target_qty - curr_qty
        trade_val = abs(delta_qty) * ltp

        realized_gain = 0.0
        tax_bucket = "None"
        tx_cost = 0.0
        action = "HOLD"

        if delta_qty > 0:
            action = "BUY"
            tot_buy += trade_val
            tx_cost = trade_val * costs.buy_cost_rate
        elif delta_qty < 0:
            action = "SELL"
            tot_sell += trade_val
            tx_cost = trade_val * costs.sell_cost_rate
            realized_gain = float(-delta_qty) * (ltp - avg_cost)
            if hold_days >= taxes.ltcg_holding_threshold_days:
                tax_bucket = "LTCG (12.5%)"
                tot_ltcg += realized_gain
            else:
                tax_bucket = "STCG (20%)"
                tot_stcg += realized_gain

        tot_tx_cost += tx_cost
        rows.append(
            {
                "Stock": ticker.replace(".NS", ""),
                "Sector": sec_lookup.get(ticker, "Other"),
                "Action": action,
                "LTP (₹)": ltp,
                "Current Qty": curr_qty,
                "Target Qty": target_qty,
                "Delta Qty": delta_qty,
                "Trade Value (₹)": trade_val if action == "BUY" else (-trade_val if action == "SELL" else 0.0),
                "Realized P&L (₹)": realized_gain,
                "Tax Bucket": tax_bucket,
                "Est. Fees (₹)": tx_cost,
                "Target Weight": tgt_w,
            }
        )

    stcg_tax = max(tot_stcg, 0.0) * taxes.stcg_rate
    taxable_ltcg = max(tot_ltcg - taxes.ltcg_annual_exemption_inr, 0.0)
    ltcg_tax = taxable_ltcg * taxes.ltcg_rate
    total_tax = stcg_tax + ltcg_tax

    post_cash = float(cash_infusion) + tot_sell - tot_buy - tot_tx_cost - total_tax
    turnover = 0.5 * (tot_buy + tot_sell) / max(total_val, 1.0)

    orders_df = pd.DataFrame(rows)
    orders_df["abs_trade"] = orders_df["Trade Value (₹)"].abs()
    orders_df = orders_df.sort_values("abs_trade", ascending=False).drop(columns=["abs_trade"]).reset_index(drop=True)

    return TaxAwareRebalanceResult(
        current_equity_value=current_equity_val,
        cash_infusion=float(cash_infusion),
        total_portfolio_value=total_val,
        total_buy_value=tot_buy,
        total_sell_value=tot_sell,
        realized_stcg=tot_stcg,
        realized_ltcg=tot_ltcg,
        taxable_ltcg=taxable_ltcg,
        estimated_stcg_tax=stcg_tax,
        estimated_ltcg_tax=ltcg_tax,
        estimated_total_tax=total_tax,
        estimated_transaction_costs=tot_tx_cost,
        post_rebalance_cash=post_cash,
        one_way_turnover=turnover,
        delta_orders=orders_df,
    )
