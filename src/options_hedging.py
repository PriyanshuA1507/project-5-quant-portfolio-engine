from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import norm

from src.risk_analytics import PerformanceSummary, compute_performance_summary


@dataclass(frozen=True)
class OptionGreeksResult:
    option_type: str
    spot: float
    strike: float
    time_to_expiry_years: float
    risk_free_rate: float
    volatility: float
    price: float
    delta: float
    gamma: float
    vega_per_1pct: float
    theta_per_day: float
    rho_per_1pct: float


@dataclass(frozen=True)
class OptionsHedgeOverlayResult:
    unhedged_equity: pd.Series
    protective_put_equity: pd.Series
    zero_cost_collar_equity: pd.Series
    unhedged_summary: PerformanceSummary
    protective_put_summary: PerformanceSummary
    zero_cost_collar_summary: PerformanceSummary
    average_monthly_put_cost: float
    average_collar_call_cap: float
    put_payout_months: int
    total_months: int


def black_scholes_price_and_greeks(
    spot: float,
    strike: float,
    time_to_expiry_years: float,
    risk_free_rate: float,
    volatility: float,
    option_type: str = "put",
) -> OptionGreeksResult:
    if spot <= 0.0 or strike <= 0.0:
        raise ValueError("Spot and strike must be strictly positive.")
    opt = option_type.strip().lower()
    if opt not in {"call", "put"}:
        raise ValueError("option_type must be 'call' or 'put'.")

    t = max(float(time_to_expiry_years), 1e-8)
    vol = max(float(volatility), 1e-6)
    r = float(risk_free_rate)
    sqrt_t = np.sqrt(t)

    d1 = (np.log(spot / strike) + (r + 0.5 * vol ** 2) * t) / (vol * sqrt_t)
    d2 = d1 - vol * sqrt_t
    disc = np.exp(-r * t)
    pdf_d1 = float(norm.pdf(d1))

    if opt == "call":
        price = float(spot * norm.cdf(d1) - strike * disc * norm.cdf(d2))
        delta = float(norm.cdf(d1))
        theta_ann = float(-(spot * pdf_d1 * vol) / (2.0 * sqrt_t) - r * strike * disc * norm.cdf(d2))
        rho = float(strike * t * disc * norm.cdf(d2))
    else:
        price = float(strike * disc * norm.cdf(-d2) - spot * norm.cdf(-d1))
        delta = float(norm.cdf(d1) - 1.0)
        theta_ann = float(-(spot * pdf_d1 * vol) / (2.0 * sqrt_t) + r * strike * disc * norm.cdf(-d2))
        rho = float(-strike * t * disc * norm.cdf(-d2))

    gamma = float(pdf_d1 / (spot * vol * sqrt_t))
    vega = float(spot * pdf_d1 * sqrt_t)

    return OptionGreeksResult(
        option_type=opt,
        spot=float(spot),
        strike=float(strike),
        time_to_expiry_years=t,
        risk_free_rate=r,
        volatility=vol,
        price=max(price, 0.0),
        delta=delta,
        gamma=gamma,
        vega_per_1pct=vega * 0.01,
        theta_per_day=theta_ann / 365.0,
        rho_per_1pct=rho * 0.01,
    )


def solve_zero_cost_collar_call_strike(
    spot: float,
    put_strike: float,
    time_to_expiry_years: float,
    risk_free_rate: float,
    volatility: float,
) -> float:
    put_price = black_scholes_price_and_greeks(
        spot=spot,
        strike=put_strike,
        time_to_expiry_years=time_to_expiry_years,
        risk_free_rate=risk_free_rate,
        volatility=volatility,
        option_type="put",
    ).price
    if put_price <= 1e-8:
        return spot * 1.15

    def diff(k_call: float) -> float:
        call_price = black_scholes_price_and_greeks(
            spot=spot,
            strike=k_call,
            time_to_expiry_years=time_to_expiry_years,
            risk_free_rate=risk_free_rate,
            volatility=volatility,
            option_type="call",
        ).price
        return call_price - put_price

    low_k = spot * 1.001
    high_k = spot * 1.60
    if diff(low_k) < 0.0:
        return low_k
    if diff(high_k) > 0.0:
        return high_k
    return float(brentq(diff, low_k, high_k, xtol=1e-6))


def compute_option_chain_surface(
    spot: float,
    risk_free_rate: float,
    volatility: float,
    option_type: str = "put",
) -> pd.DataFrame:
    moneyness_grid = [0.85, 0.90, 0.95, 1.00, 1.05, 1.10, 1.15]
    expiry_days_grid = [7, 21, 30, 60, 90]
    rows: list[dict[str, object]] = []
    for days in expiry_days_grid:
        t_yr = days / 365.0
        for mult in moneyness_grid:
            strike = spot * mult
            g = black_scholes_price_and_greeks(
                spot=spot,
                strike=strike,
                time_to_expiry_years=t_yr,
                risk_free_rate=risk_free_rate,
                volatility=volatility,
                option_type=option_type,
            )
            rows.append(
                {
                    "Expiry (Days)": days,
                    "Moneyness": f"{mult * 100.0:.0f}%",
                    "Strike (₹)": strike,
                    "Premium (₹)": g.price,
                    "Premium (% Spot)": g.price / spot,
                    "Delta": g.delta,
                    "Gamma": g.gamma,
                    "Vega (1% Vol)": g.vega_per_1pct,
                    "Theta (Daily ₹)": g.theta_per_day,
                }
            )
    return pd.DataFrame(rows)


def simulate_options_hedge_overlay(
    portfolio_returns: pd.Series,
    put_otm_pct: float = 0.05,
    risk_free_rate: float = 0.065,
    vol_lookback_days: int = 42,
    implied_vol_premium: float = 1.10,
) -> OptionsHedgeOverlayResult:
    clean = portfolio_returns.dropna().sort_index()
    if clean.shape[0] < vol_lookback_days + 40:
        raise ValueError("Insufficient return observations for options hedge overlay simulation.")

    dates = clean.index
    start_idx = vol_lookback_days
    active_dates = dates[start_idx:]
    active_ret = clean.iloc[start_idx:]

    month_keys = [(dt.year, dt.month) for dt in active_dates]
    month_boundaries: list[tuple[int, int]] = []
    seg_start = 0
    for idx in range(1, len(month_keys)):
        if month_keys[idx] != month_keys[seg_start]:
            month_boundaries.append((seg_start, idx))
            seg_start = idx
    month_boundaries.append((seg_start, len(month_keys)))

    unhedged_daily = active_ret.to_numpy(dtype=float).copy()
    put_daily = active_ret.to_numpy(dtype=float).copy()
    collar_daily = active_ret.to_numpy(dtype=float).copy()

    put_costs: list[float] = []
    call_caps: list[float] = []
    put_payout_count = 0

    for seg_s, seg_e in month_boundaries:
        global_start = start_idx + seg_s
        trailing_slice = clean.iloc[global_start - vol_lookback_days : global_start]
        realized_vol = float(trailing_slice.std(ddof=1) * np.sqrt(252.0))
        iv = float(np.clip(realized_vol * implied_vol_premium, 0.08, 0.90))
        n_days_month = seg_e - seg_s
        t_yr = max(n_days_month / 252.0, 1.0 / 252.0)

        spot = 100.0
        k_put = spot * (1.0 - put_otm_pct)
        put_prem_pct = black_scholes_price_and_greeks(
            spot=spot,
            strike=k_put,
            time_to_expiry_years=t_yr,
            risk_free_rate=risk_free_rate,
            volatility=iv,
            option_type="put",
        ).price / spot
        k_call = solve_zero_cost_collar_call_strike(
            spot=spot,
            put_strike=k_put,
            time_to_expiry_years=t_yr,
            risk_free_rate=risk_free_rate,
            volatility=iv,
        )
        call_cap_pct = (k_call / spot) - 1.0
        put_costs.append(put_prem_pct)
        call_caps.append(call_cap_pct)

        month_ret = float(np.prod(1.0 + unhedged_daily[seg_s:seg_e]) - 1.0)
        put_payoff = max(-put_otm_pct - month_ret, 0.0)
        call_drag = max(month_ret - call_cap_pct, 0.0)
        if put_payoff > 1e-8:
            put_payout_count += 1

        put_daily[seg_s] = (1.0 + put_daily[seg_s]) * (1.0 - put_prem_pct) - 1.0
        if put_payoff > 0.0:
            put_daily[seg_e - 1] += put_payoff / max(1.0 + month_ret, 0.25)

        net_collar_adj = put_payoff - call_drag
        if abs(net_collar_adj) > 1e-12:
            collar_daily[seg_e - 1] += net_collar_adj / max(1.0 + month_ret, 0.25)

    unhedged_s = pd.Series(unhedged_daily, index=active_dates, name="unhedged")
    put_s = pd.Series(put_daily, index=active_dates, name="protective_put")
    collar_s = pd.Series(collar_daily, index=active_dates, name="zero_cost_collar")

    return OptionsHedgeOverlayResult(
        unhedged_equity=(1.0 + unhedged_s).cumprod(),
        protective_put_equity=(1.0 + put_s).cumprod(),
        zero_cost_collar_equity=(1.0 + collar_s).cumprod(),
        unhedged_summary=compute_performance_summary(unhedged_s, risk_free_rate=risk_free_rate),
        protective_put_summary=compute_performance_summary(put_s, risk_free_rate=risk_free_rate),
        zero_cost_collar_summary=compute_performance_summary(collar_s, risk_free_rate=risk_free_rate),
        average_monthly_put_cost=float(np.mean(put_costs)),
        average_collar_call_cap=float(np.mean(call_caps)),
        put_payout_months=put_payout_count,
        total_months=len(month_boundaries),
    )
