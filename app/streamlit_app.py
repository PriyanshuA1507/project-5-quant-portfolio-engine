from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from app.ui_theme import (
    GROWW_AMBER,
    GROWW_CORAL,
    GROWW_INDIGO,
    GROWW_MINT,
    GROWW_MUTED,
    GROWW_PURPLE,
    GROWW_SKY,
    KPICardData,
    WatchlistItem,
    apply_groww_plotly_theme,
    get_active_palette,
    inject_groww_styles,
    render_glossary_expander,
    render_hero_header,
    render_insight_callout,
    render_kpi_grid,
    render_market_pulse_strip,
    render_section_header,
    render_sidebar_header,
    render_sidebar_summary,
    render_stock_header_card,
    render_watchlist_grid,
)
from src.attribution import (
    compute_brinson_attribution,
    compute_newey_west_alpha_test,
    generate_inr_trade_blotter,
)
from src.backtester import (
    BacktestConfig,
    IndianTransactionCostModel,
    compare_strategies,
)
from src.black_litterman import (
    BlackLittermanConfig,
    InvestorView,
    compute_black_litterman,
    estimate_risk_aversion,
    generate_factor_views_from_snapshot,
)
from src.data_loader import (
    BENCHMARK_TICKER,
    DEFAULT_NSE_UNIVERSE,
    MULTI_ASSET_ETFS,
    SECTOR_MAP,
    SURVIVORSHIP_BIAS_NOTICE,
    MarketDataCache,
    audit_price_series,
    default_date_window,
    normalize_ticker,
)
from src.factor_engine import FactorWeights, compute_factor_ic_report
from src.factor_regression import (
    build_long_short_factor_returns,
    compute_fractional_kelly_allocation,
    run_multifactor_style_regression,
)
from src.hrp_allocator import compute_hrp_allocation, marchenko_pastur_pdf
from src.optimizer import OptimizationConstraints, compute_efficient_frontier
from src.options_hedging import (
    compute_option_chain_surface,
    simulate_options_hedge_overlay,
)
from src.pairs_trading import backtest_kalman_pair, scan_cointegrated_pairs
from src.pdf_report import generate_fund_factsheet_pdf
from src.rebalancer import (
    HoldingPosition,
    compute_tax_aware_rebalance_plan,
    optimize_turnover_penalized_portfolio,
)
from src.risk_analytics import (
    compute_diversification_metrics,
    compute_drawdown_metrics,
    compute_historical_stress_tests,
    compute_historical_var_cvar,
    compute_monte_carlo_var_cvar,
    compute_monthly_return_matrix,
    compute_parametric_var_cvar,
    compute_rolling_beta,
    compute_rolling_volatility,
)
from src.stochastic_analytics import analyze_universe_stochastics

DB_PATH = ROOT_DIR / "data" / "nse_market_cache.sqlite"

STRATEGY_LABELS: dict[str, str] = {
    "multi_factor": "Multi-Factor Composite",
    "momentum": "12-1M Momentum",
    "low_volatility": "Low Volatility",
    "value": "Value (Earnings Yield)",
    "quality": "Quality (ROE)",
    "equal_weight": "Equal Weight Universe",
    "walk_forward_min_variance": "Walk-Forward Min Variance",
    "walk_forward_risk_parity": "Walk-Forward Risk Parity",
    "walk_forward_hrp": "Walk-Forward HRP (RMT)",
    "walk_forward_max_sharpe": "Walk-Forward Max Sharpe",
}


@st.cache_data(ttl=3600, show_spinner=False)
def cached_universe_stochastics(stock_prices: pd.DataFrame):
    return analyze_universe_stochastics(stock_prices)


@st.cache_data(ttl=3600, show_spinner=False)
def cached_cointegrated_pairs(stock_prices: pd.DataFrame):
    return scan_cointegrated_pairs(stock_prices, same_sector_only=True)


@st.cache_data(ttl=3600, show_spinner=False)
def cached_factor_returns(
    stock_prices: pd.DataFrame,
    benchmark_prices: pd.Series,
    fundamentals: pd.DataFrame,
    risk_free_rate: float,
) -> pd.DataFrame:
    return build_long_short_factor_returns(
        prices=stock_prices,
        benchmark_prices=benchmark_prices,
        fundamentals=fundamentals if not fundamentals.empty else None,
        risk_free_rate=risk_free_rate,
    )


@st.cache_data(ttl=3600, show_spinner=False)
def load_market_dataset(
    tickers: tuple[str, ...],
    start_date: str,
    end_date: str,
    force_refresh: bool = False,
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.DataFrame]:
    cache = MarketDataCache(db_path=DB_PATH)
    all_symbols = [*tickers, BENCHMARK_TICKER]
    prices_all = cache.fetch_and_cache_prices(
        tickers=all_symbols,
        start_date=start_date,
        end_date=end_date,
        force_refresh=force_refresh,
    )
    benchmark = (
        prices_all[BENCHMARK_TICKER].dropna()
        if BENCHMARK_TICKER in prices_all.columns
        else pd.Series(dtype=float)
    )
    stock_cols = [t for t in tickers if t in prices_all.columns]
    stock_prices = prices_all[stock_cols].dropna(how="all")
    fundamentals = cache.fetch_and_cache_fundamentals(
        tickers=stock_cols,
        force_refresh=force_refresh,
    )
    status_df = cache.cache_status()
    return stock_prices, benchmark, fundamentals, status_df


@st.cache_data(ttl=3600, show_spinner=False)
def cached_base_optimized_weights(
    stock_prices: pd.DataFrame,
    max_weight: float,
    risk_free_rate: float,
    use_ledoit_wolf: bool,
) -> dict[str, pd.Series]:
    returns = stock_prices.pct_change(fill_method=None).dropna(how="any")
    n_assets = returns.shape[1]
    effective_cap = max(max_weight, 1.0 / max(n_assets, 1) + 0.01)
    constraints = OptimizationConstraints(
        min_weight=0.0,
        max_weight=min(1.0, effective_cap),
        risk_free_rate=risk_free_rate,
        covariance_shrinkage=None if use_ledoit_wolf else 0.0,
    )
    ef = compute_efficient_frontier(returns=returns, constraints=constraints, n_points=12)
    hrp = compute_hrp_allocation(
        returns=returns,
        risk_free_rate=risk_free_rate,
        min_weight=0.0,
        max_weight=min(1.0, effective_cap),
    )
    bl = compute_black_litterman(
        returns=returns,
        views=[],
        config=BlackLittermanConfig(
            risk_free_rate=risk_free_rate,
            min_weight=0.0,
            max_weight=min(1.0, effective_cap),
            covariance_shrinkage=None if use_ledoit_wolf else 0.0,
        ),
    )
    return {
        "Maximum Sharpe": ef.max_sharpe.weights,
        "Minimum Variance": ef.min_variance.weights,
        "Risk Parity": ef.risk_parity.weights,
        "Equal Weight": ef.equal_weight.weights,
        "Hierarchical Risk Parity (HRP)": hrp.portfolio.weights,
        "Black-Litterman Posterior": bl.optimized_portfolio.weights,
    }


def _signed_cell_style(val: object, pos_color: str, neg_color: str) -> str:
    if isinstance(val, (int, float, np.floating)) and not pd.isna(val):
        if float(val) > 1e-9:
            return f"color: {pos_color}; font-weight: 600;"
        if float(val) < -1e-9:
            return f"color: {neg_color}; font-weight: 600;"
    return ""


def _safe_style_table(df: pd.DataFrame, formatters: dict[str, str]):
    cleaned = df.copy()
    signed_cols: list[str] = []
    for col, fmt in formatters.items():
        if col in cleaned.columns:
            cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")
            if "+" in fmt or any(
                key in col for key in ("CAGR", "Return", "Alpha", "Drawdown", "Tilt", "Effect", "P&L", "Drift")
            ):
                signed_cols.append(col)
    styler = cleaned.style.format(formatters, na_rep="N/A")
    if signed_cols:
        pal = get_active_palette()
        styler = styler.map(
            lambda v: _signed_cell_style(v, pal.mint, pal.coral),
            subset=signed_cols,
        )
    return styler


def _format_pct(value: float | None, signed: bool = False) -> str:
    if value is None or pd.isna(value):
        return "N/A"
    fmt = "{:+.2f}%" if signed else "{:.2f}%"
    return fmt.format(value * 100.0)


def _format_num(value: float | None, digits: int = 2) -> str:
    if value is None or pd.isna(value):
        return "N/A"
    return f"{value:.{digits}f}"


def _build_strategy_summary_table(results: dict, bench_summary) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for key, res in results.items():
        net_s = res.net_summary
        gross_s = res.gross_summary
        ann_turnover = float(res.turnover_series.sum() / max(len(res.net_returns) / 252.0, 1e-6))
        rows.append(
            {
                "Strategy": STRATEGY_LABELS.get(key, key),
                "Net CAGR": net_s.cagr,
                "Gross CAGR": gross_s.cagr,
                "Cost Drag": gross_s.cagr - net_s.cagr,
                "Ann. Volatility": net_s.annualized_volatility,
                "Sharpe Ratio": net_s.sharpe_ratio,
                "Sortino Ratio": net_s.sortino_ratio,
                "Calmar Ratio": net_s.calmar_ratio,
                "Max Drawdown": net_s.max_drawdown,
                "Beta vs Nifty 50": net_s.beta,
                "Info Ratio": net_s.information_ratio,
                "Ann. Turnover": ann_turnover,
            }
        )
    if bench_summary is not None:
        rows.append(
            {
                "Strategy": "Nifty 50 (^NSEI)",
                "Net CAGR": bench_summary.cagr,
                "Gross CAGR": bench_summary.cagr,
                "Cost Drag": 0.0,
                "Ann. Volatility": bench_summary.annualized_volatility,
                "Sharpe Ratio": bench_summary.sharpe_ratio,
                "Sortino Ratio": bench_summary.sortino_ratio,
                "Calmar Ratio": bench_summary.calmar_ratio,
                "Max Drawdown": bench_summary.max_drawdown,
                "Beta vs Nifty 50": 1.0,
                "Info Ratio": 0.0,
                "Ann. Turnover": 0.0,
            }
        )
    return pd.DataFrame(rows)


def _dataframe_to_markdown(df: pd.DataFrame) -> str:
    headers = [str(col) for col in df.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for _, row in df.iterrows():
        cells: list[str] = []
        for col, val in row.items():
            if isinstance(val, (float, np.floating)):
                if pd.isna(val):
                    cells.append("N/A")
                elif any(token in str(col) for token in ("CAGR", "Drag", "Volatility", "Drawdown", "Turnover")):
                    cells.append(f"{float(val):.2%}")
                else:
                    cells.append(f"{float(val):.2f}")
            else:
                cells.append(str(val))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _build_markdown_tearsheet(primary_label: str, primary, summary_df: pd.DataFrame) -> str:
    ns = primary.net_summary
    gs = primary.gross_summary
    lines = [
        f"# NSE Quantitative Portfolio Tear Sheet — {primary_label}",
        "",
        f"- **Backtest Period:** {primary.net_returns.index.min().date()} to {primary.net_returns.index.max().date()}",
        f"- **Net CAGR:** {ns.cagr:.2%} (Gross CAGR: {gs.cagr:.2%})",
        f"- **Annualized Volatility:** {ns.annualized_volatility:.2%}",
        f"- **Sharpe Ratio:** {ns.sharpe_ratio:.2f} | **Sortino Ratio:** {ns.sortino_ratio:.2f} | **Calmar Ratio:** {ns.calmar_ratio:.2f}",
        f"- **Max Drawdown:** {ns.max_drawdown:.2%} | **Recovery Days:** {ns.recovery_days}",
        f"- **Historical 1-Day VaR 95% / 99%:** {ns.var_95_hist:.2%} / {ns.var_99_hist:.2%}",
        f"- **Average Equity Exposure:** {primary.equity_exposure_series.mean():.1%}",
        "",
        "## Strategy Comparison Summary",
        "",
        _dataframe_to_markdown(summary_df),
        "",
        "## Disclosure",
        SURVIVORSHIP_BIAS_NOTICE,
    ]
    return "\n".join(lines)


def _build_market_pulse_cards(
    stock_prices: pd.DataFrame,
    benchmark_prices: pd.Series,
    strategy_results: dict,
) -> list[dict[str, str]]:
    pulse: list[dict[str, str]] = []
    if stock_prices.shape[0] > 252:
        ret_1y = (stock_prices.iloc[-1] / stock_prices.iloc[-253]) - 1.0
        ret_1y = ret_1y.dropna()
        if not ret_1y.empty:
            top_ticker = str(ret_1y.idxmax())
            top_ret = float(ret_1y.loc[top_ticker])
            pulse.append(
                {
                    "tag": "Top 1Y NSE Leader",
                    "badge": _format_pct(top_ret, signed=True),
                    "tone": "pos" if top_ret >= 0.0 else "neg",
                    "title": top_ticker.replace(".NS", ""),
                    "value": f"₹{float(stock_prices[top_ticker].iloc[-1]):,.2f}",
                    "sub": f"Sector: {SECTOR_MAP.get(top_ticker, 'NSE Equity')}",
                }
            )

    ann_vol = stock_prices.pct_change(fill_method=None).iloc[-252:].std(ddof=1) * np.sqrt(252.0)
    ann_vol = ann_vol.dropna()
    if not ann_vol.empty:
        calm_ticker = str(ann_vol.idxmin())
        calm_v = float(ann_vol.loc[calm_ticker])
        pulse.append(
            {
                "tag": "Most Defensive (1Y Vol)",
                "badge": f"{calm_v * 100.0:.1f}% Vol",
                "tone": "neutral",
                "title": calm_ticker.replace(".NS", ""),
                "value": f"₹{float(stock_prices[calm_ticker].iloc[-1]):,.2f}",
                "sub": f"Sector: {SECTOR_MAP.get(calm_ticker, 'NSE Equity')}",
            }
        )

    best_key = max(strategy_results.keys(), key=lambda k: strategy_results[k].net_summary.sharpe_ratio)
    best_res = strategy_results[best_key]
    pulse.append(
        {
            "tag": "Highest Risk-Adjusted",
            "badge": f"Sharpe {best_res.net_summary.sharpe_ratio:.2f}",
            "tone": "pos",
            "title": STRATEGY_LABELS.get(best_key, best_key),
            "value": f"{best_res.net_summary.cagr * 100.0:.2f}% CAGR",
            "sub": f"Max DD: {best_res.net_summary.max_drawdown * 100.0:.1f}% (Net of costs)",
        }
    )

    if not benchmark_prices.empty:
        bench_1y = (
            float(benchmark_prices.iloc[-1] / benchmark_prices.iloc[-253] - 1.0)
            if benchmark_prices.shape[0] > 252
            else None
        )
        pulse.append(
            {
                "tag": "Benchmark Index",
                "badge": _format_pct(bench_1y, signed=True) + " (1Y)" if bench_1y is not None else "Live",
                "tone": "pos" if (bench_1y or 0.0) >= 0.0 else "neg",
                "title": "Nifty 50 (^NSEI)",
                "value": f"{float(benchmark_prices.iloc[-1]):,.1f}",
                "sub": "Indian large-cap market baseline",
            }
        )
    return pulse


def _render_overview_tab(
    stock_prices: pd.DataFrame,
    benchmark_prices: pd.Series,
    strategy_results: dict,
    primary_strategy: str,
    risk_free_rate: float,
) -> None:
    primary = strategy_results[primary_strategy]
    strat_name = STRATEGY_LABELS.get(primary_strategy, primary_strategy)
    ns = primary.net_summary
    bs = primary.benchmark_summary

    asset_returns = stock_prices.pct_change(fill_method=None).dropna(how="any")
    latest_w = primary.weights_history.iloc[-1].reindex(asset_returns.columns).fillna(0.0)
    mc_g = compute_monte_carlo_var_cvar(asset_returns, latest_w, horizon_days=1, n_simulations=5000, seed=42, distribution="gaussian")
    mc_t = compute_monte_carlo_var_cvar(asset_returns, latest_w, horizon_days=1, n_simulations=5000, seed=42, distribution="student_t", degrees_of_freedom=5.0)
    bhb = compute_brinson_attribution(stock_prices, latest_w, lookback_days=252)
    hac = (
        compute_newey_west_alpha_test(primary.net_returns, primary.benchmark_returns, risk_free_rate=risk_free_rate)
        if primary.benchmark_returns is not None
        else None
    )

    outperf_text = (
        f"outperforming Nifty 50 ({bs.cagr:.2%}) by {ns.cagr - bs.cagr:+.2%}/yr"
        if bs is not None
        else ""
    )
    hac_note = (
        f" Newey-West HAC CAPM Alpha is {hac.annualized_alpha:+.2%}/yr (t = {hac.hac_t_stat:+.2f}, p = {hac.p_value:.4f})."
        if hac is not None
        else ""
    )
    render_insight_callout(
        title=f"30-Second Executive Summary — {strat_name}",
        body=(
            f"Over {len(primary.net_returns):,} active NSE trading days, {strat_name} compounded at {ns.cagr:.2%} net of Indian delivery taxes & slippage "
            f"({outperf_text}), achieving a {ns.sharpe_ratio:.2f} Sharpe Ratio and {ns.max_drawdown:.2%} max drawdown.{hac_note}"
        ),
        tone="mint",
    )

    render_kpi_grid(
        [
            KPICardData(
                label="Net Strategy CAGR",
                value=_format_pct(ns.cagr),
                delta=f"vs Nifty {_format_pct(bs.cagr)}" if bs is not None else "",
                delta_tone="pos" if (bs is None or ns.cagr >= bs.cagr) else "neg",
                subtitle="Compounded annual return after Indian statutory taxes & slippage.",
            ),
            KPICardData(
                label="Risk-Adjusted Sharpe",
                value=_format_num(ns.sharpe_ratio),
                delta=f"Sortino {_format_num(ns.sortino_ratio)}",
                delta_tone="pos" if ns.sharpe_ratio >= 0.65 else "neutral",
                subtitle="Return per unit of risk above India's risk-free rate.",
            ),
            KPICardData(
                label="Student-t 99% 1D CVaR",
                value=_format_pct(mc_t.cvar_99),
                delta=f"Gauss {_format_pct(mc_g.cvar_99)}",
                delta_tone="neg",
                subtitle="Fat-tail expected loss in a 1-in-100 market crash day.",
            ),
            KPICardData(
                label="Newey-West HAC Alpha",
                value=_format_pct(hac.annualized_alpha, signed=True) if hac is not None else "N/A",
                delta=f"t = {hac.hac_t_stat:+.2f}" if hac is not None else "",
                delta_tone="pos" if (hac is not None and hac.is_significant_95) else "neutral",
                subtitle="Heteroskedasticity & autocorrelation robust CAPM alpha.",
            ),
        ]
    )

    ov_left, ov_right = st.columns([1.45, 1.0])
    with ov_left:
        ov_fig = go.Figure()
        ov_fig.add_trace(
            go.Scatter(
                x=primary.net_equity_curve.index,
                y=primary.net_equity_curve * 100.0,
                mode="lines",
                fill="tozeroy",
                fillcolor="rgba(0, 208, 156, 0.10)",
                name=f"{strat_name} (Net)",
                line={"color": GROWW_MINT, "width": 2.8},
            )
        )
        if primary.benchmark_equity_curve is not None:
            ov_fig.add_trace(
                go.Scatter(
                    x=primary.benchmark_equity_curve.index,
                    y=primary.benchmark_equity_curve * 100.0,
                    mode="lines",
                    name="Nifty 50 (^NSEI)",
                    line={"color": GROWW_AMBER, "width": 2.2, "dash": "dash"},
                )
            )
        apply_groww_plotly_theme(
            ov_fig,
            title=f"Growth of ₹100 — {strat_name} vs. Nifty 50",
            xaxis_title="Date",
            yaxis_title="Portfolio Value (₹)",
            height=380,
            show_range_selector=True,
        )
        st.plotly_chart(ov_fig, width="stretch", theme=None)

    with ov_right:
        active_w = latest_w[latest_w > 1e-4].sort_values(ascending=True)
        hold_fig = go.Figure(
            go.Bar(
                x=active_w.values * 100.0,
                y=[t.replace(".NS", "") for t in active_w.index],
                orientation="h",
                marker_color=GROWW_INDIGO,
            )
        )
        apply_groww_plotly_theme(
            hold_fig,
            title="Current Active Holdings (%)",
            xaxis_title="Weight (%)",
            height=380,
        )
        hold_fig.update_layout(hovermode="closest")
        st.plotly_chart(hold_fig, width="stretch", theme=None)

    render_section_header(
        "Active NSE Portfolio Watchlist",
        "Live Groww-style snapshot of top portfolio constituents with ₹ LTP, 1-year change, portfolio weight, and 52-week range position.",
    )
    watch_tickers = list(latest_w[latest_w > 1e-4].sort_values(ascending=False).index[:8])
    if not watch_tickers:
        watch_tickers = list(stock_prices.columns[:8])
    watch_items: list[WatchlistItem] = []
    for sym in watch_tickers:
        s_clean = stock_prices[sym].dropna()
        if s_clean.empty:
            continue
        ltp = float(s_clean.iloc[-1])
        ret_1y = float(ltp / float(s_clean.iloc[-253]) - 1.0) if s_clean.shape[0] > 252 else None
        recent_w = s_clean.iloc[-min(252, s_clean.shape[0]) :]
        watch_items.append(
            WatchlistItem(
                ticker=str(sym),
                sector=SECTOR_MAP.get(str(sym), "NSE Equity"),
                price=ltp,
                return_1y=ret_1y,
                low_52w=float(recent_w.min()),
                high_52w=float(recent_w.max()),
                weight=float(latest_w.get(sym, 0.0)),
            )
        )
    render_watchlist_grid(watch_items)

    render_section_header(
        "Institutional Report Exports",
        "Download a publication-grade 2-page AMC-style PDF Fund Fact Sheet or Markdown Tear Sheet for MBA interview folders and Placecomm verification.",
    )
    pdf_bytes = generate_fund_factsheet_pdf(
        strategy_name=strat_name,
        backtest_result=primary,
        mc_gaussian=mc_g,
        mc_student_t=mc_t,
        brinson=bhb,
        hac_alpha=hac,
    )
    summary_df = _build_strategy_summary_table(strategy_results, bs)
    tearsheet_md = _build_markdown_tearsheet(strat_name, primary, summary_df)
    exp1, exp2 = st.columns(2)
    exp1.download_button(
        label="Download 2-Page Institutional PDF Fact Sheet",
        data=pdf_bytes,
        file_name=f"nse_quantpulse_{primary_strategy}_factsheet.pdf",
        mime="application/pdf",
        width="stretch",
    )
    exp2.download_button(
        label="Download Executive Tear Sheet (Markdown)",
        data=tearsheet_md.encode("utf-8"),
        file_name=f"nse_quantpulse_{primary_strategy}_tearsheet.md",
        mime="text/markdown",
        width="stretch",
    )


def _render_backtest_tab(
    results: dict,
    primary_strategy: str,
) -> None:
    primary = results[primary_strategy]
    net_s = primary.net_summary
    gross_s = primary.gross_summary
    bench_s = primary.benchmark_summary
    strat_name = STRATEGY_LABELS.get(primary_strategy, primary_strategy)

    if bench_s is not None:
        spread = net_s.cagr - bench_s.cagr
        verdict = "outperformed" if spread >= 0.0 else "trailed"
        tone = "mint" if spread >= 0.0 else "coral"
        render_insight_callout(
            title=f"Plain-English Takeaway — {strat_name}",
            body=(
                f"{strat_name} delivered {net_s.cagr:.2%} annualized return after Indian delivery taxes & slippage, "
                f"which {verdict} Nifty 50 ({bench_s.cagr:.2%}) by {spread:+.2%}/yr. "
                f"Its risk-adjusted Sharpe Ratio is {net_s.sharpe_ratio:.2f} (vs. {bench_s.sharpe_ratio:.2f} for Nifty 50) "
                f"with a worst peak-to-trough drop of {net_s.max_drawdown:.2%} and market sensitivity (Beta) of {_format_num(net_s.beta)}."
            ),
            tone=tone,
        )

    render_kpi_grid(
        [
            KPICardData(
                label="Net Annual Return (CAGR)",
                value=_format_pct(net_s.cagr),
                delta=f"Gross {_format_pct(gross_s.cagr)}",
                delta_tone="pos" if net_s.cagr >= 0.0 else "neg",
                subtitle="Compounded yearly return after brokerage, STT, stamp duty & slippage.",
            ),
            KPICardData(
                label="Sharpe / Sortino",
                value=_format_num(net_s.sharpe_ratio),
                delta=f"Sortino {_format_num(net_s.sortino_ratio)}",
                delta_tone="pos" if net_s.sharpe_ratio >= 0.6 else "neutral",
                subtitle="Excess return above India T-Bill per unit of total (or downside) risk.",
            ),
            KPICardData(
                label="Max Drawdown",
                value=_format_pct(net_s.max_drawdown),
                delta=f"Calmar {_format_num(net_s.calmar_ratio)}",
                delta_tone="neg",
                subtitle="Largest historical peak-to-trough decline experienced by the portfolio.",
            ),
            KPICardData(
                label="Beta & Annual Alpha",
                value=_format_num(net_s.beta),
                delta=f"Alpha {_format_pct(net_s.alpha, signed=True)}",
                delta_tone="pos" if (net_s.alpha or 0.0) >= 0.0 else "neg",
                subtitle="Beta < 1 means smoother swings than Nifty 50; positive Alpha is stock-selection edge.",
            ),
            KPICardData(
                label="Cost Drag & Exposure",
                value=_format_pct(gross_s.cagr - net_s.cagr),
                delta=f"Eq {float(primary.equity_exposure_series.mean()) * 100.0:.0f}%",
                delta_tone="neutral",
                subtitle=f"Annual trading drag across {len(primary.rebalance_dates)} causal rebalances.",
            ),
        ]
    )

    render_section_header(
        "Growth of ₹100 Invested (Cumulative Wealth Curve)",
        "Compare how ₹100 grows across each quantitative factor strategy versus Nifty 50, strictly preventing look-ahead bias.",
    )
    eq_fig = go.Figure()
    for key, res in results.items():
        is_primary = key == primary_strategy
        line_cfg: dict[str, object] = {"width": 3.2 if is_primary else 1.7}
        if is_primary:
            line_cfg["color"] = GROWW_MINT
        eq_fig.add_trace(
            go.Scatter(
                x=res.net_equity_curve.index,
                y=res.net_equity_curve * 100.0,
                mode="lines",
                name=f"{STRATEGY_LABELS.get(key, key)} (Net)",
                line=line_cfg,
            )
        )
    eq_fig.add_trace(
        go.Scatter(
            x=primary.gross_equity_curve.index,
            y=primary.gross_equity_curve * 100.0,
            mode="lines",
            name=f"{strat_name} (Before Costs)",
            line={"width": 1.6, "dash": "dot", "color": GROWW_SKY},
        )
    )
    if primary.benchmark_equity_curve is not None:
        eq_fig.add_trace(
            go.Scatter(
                x=primary.benchmark_equity_curve.index,
                y=primary.benchmark_equity_curve * 100.0,
                mode="lines",
                name="Nifty 50 (^NSEI)",
                line={"width": 2.4, "color": GROWW_AMBER, "dash": "dash"},
            )
        )
    apply_groww_plotly_theme(
        eq_fig,
        title="Cumulative Wealth Index (₹100 Base, Net of Indian Delivery Costs)",
        xaxis_title="Date",
        yaxis_title="Portfolio Value (₹)",
        height=470,
        show_range_selector=True,
    )
    st.plotly_chart(eq_fig, width="stretch", theme=None)

    left_col, right_col = st.columns(2)
    with left_col:
        dd_primary = compute_drawdown_metrics(primary.net_returns)
        dd_fig = go.Figure()
        dd_fig.add_trace(
            go.Scatter(
                x=dd_primary.underwater_series.index,
                y=dd_primary.underwater_series * 100.0,
                fill="tozeroy",
                fillcolor="rgba(235, 91, 60, 0.18)",
                name=strat_name,
                line={"color": GROWW_CORAL, "width": 2.0},
            )
        )
        if primary.benchmark_returns is not None:
            dd_bench = compute_drawdown_metrics(primary.benchmark_returns)
            dd_fig.add_trace(
                go.Scatter(
                    x=dd_bench.underwater_series.index,
                    y=dd_bench.underwater_series * 100.0,
                    mode="lines",
                    name="Nifty 50 (^NSEI)",
                    line={"color": GROWW_AMBER, "dash": "dash", "width": 1.8},
                )
            )
        apply_groww_plotly_theme(
            dd_fig,
            title="Pain Chart — Underwater Drawdown (% Below Peak)",
            xaxis_title="Date",
            yaxis_title="Drawdown (%)",
            height=360,
        )
        st.plotly_chart(dd_fig, width="stretch", theme=None)

    with right_col:
        annual_strat = (1.0 + primary.net_returns).groupby(primary.net_returns.index.year).prod() - 1.0
        cal_df = pd.DataFrame(
            {
                "Year": annual_strat.index.astype(str),
                strat_name: annual_strat.values * 100.0,
            }
        )
        if primary.benchmark_returns is not None:
            annual_bench = (1.0 + primary.benchmark_returns).groupby(primary.benchmark_returns.index.year).prod() - 1.0
            cal_df["Nifty 50 (^NSEI)"] = annual_bench.reindex(annual_strat.index).values * 100.0
        cal_melted = cal_df.melt(id_vars="Year", var_name="Series", value_name="Return (%)")
        cal_fig = px.bar(
            cal_melted,
            x="Year",
            y="Return (%)",
            color="Series",
            barmode="group",
            color_discrete_sequence=[GROWW_MINT, GROWW_AMBER],
        )
        apply_groww_plotly_theme(
            cal_fig,
            title="Year-by-Year Calendar Performance (%)",
            xaxis_title="Calendar Year",
            yaxis_title="Annual Return (%)",
            height=360,
        )
        st.plotly_chart(cal_fig, width="stretch", theme=None)

    monthly_matrix = compute_monthly_return_matrix(primary.net_returns)
    if not monthly_matrix.empty:
        render_section_header(
            "Monthly Return Consistency Calendar",
            "Green cells show profitable months, red cells show drawdowns, and the right column shows full-year YTD returns.",
        )
        heat_fig = px.imshow(
            monthly_matrix.to_numpy() * 100.0,
            x=list(monthly_matrix.columns),
            y=[str(yr) for yr in monthly_matrix.index],
            color_continuous_scale=[[0.0, "#B91C1C"], [0.45, "#2A3038"], [1.0, "#00D09C"]],
            color_continuous_midpoint=0.0,
            text_auto=".1f",
        )
        apply_groww_plotly_theme(
            heat_fig,
            title=f"{strat_name} — Monthly & YTD Return Heatmap (%)",
            xaxis_title="Month",
            yaxis_title="Year",
            height=340,
        )
        heat_fig.update_layout(hovermode="closest")
        st.plotly_chart(heat_fig, width="stretch", theme=None)

    if float(primary.equity_exposure_series.min()) < 0.999:
        exp_fig = go.Figure()
        exp_fig.add_trace(
            go.Scatter(
                x=primary.equity_exposure_series.index,
                y=primary.equity_exposure_series.values * 100.0,
                fill="tozeroy",
                fillcolor="rgba(0, 208, 156, 0.16)",
                name="Equity Exposure (%)",
                line={"color": GROWW_MINT, "width": 2.0},
            )
        )
        apply_groww_plotly_theme(
            exp_fig,
            title="Causal Volatility-Targeting Dynamic Equity Exposure (%)",
            xaxis_title="Date",
            yaxis_title="Equity Allocation (%)",
            height=290,
        )
        exp_fig.update_yaxes(range=[0, 105])
        st.plotly_chart(exp_fig, width="stretch", theme=None)

    render_section_header(
        "Complete Strategy Scorecard",
        "Side-by-side comparison of return, volatility, risk-adjusted ratios, drawdown depth, and portfolio turnover.",
    )
    summary_df = _build_strategy_summary_table(results, primary.benchmark_summary)
    st.dataframe(
        _safe_style_table(
            summary_df,
            {
                "Net CAGR": "{:.2%}",
                "Gross CAGR": "{:.2%}",
                "Cost Drag": "{:.2%}",
                "Ann. Volatility": "{:.2%}",
                "Sharpe Ratio": "{:.2f}",
                "Sortino Ratio": "{:.2f}",
                "Calmar Ratio": "{:.2f}",
                "Max Drawdown": "{:.2%}",
                "Beta vs Nifty 50": "{:.2f}",
                "Info Ratio": "{:.2f}",
                "Ann. Turnover": "{:.1%}",
            },
        ),
        width="stretch",
        hide_index=True,
    )

    dl1, dl2 = st.columns(2)
    export_returns = pd.DataFrame(
        {
            "gross_return": primary.gross_returns,
            "net_return": primary.net_returns,
            "net_equity_index": primary.net_equity_curve * 100.0,
            "equity_exposure": primary.equity_exposure_series,
            "turnover": primary.turnover_series,
            "transaction_cost": primary.transaction_costs_series,
        }
    )
    if primary.benchmark_returns is not None:
        export_returns["nifty50_return"] = primary.benchmark_returns
    dl1.download_button(
        label="Export Backtest Daily Series (CSV)",
        data=export_returns.to_csv().encode("utf-8"),
        file_name=f"nse_{primary_strategy}_backtest.csv",
        mime="text/csv",
        width="stretch",
    )
    tearsheet_md = _build_markdown_tearsheet(strat_name, primary, summary_df)
    dl2.download_button(
        label="Export Executive Tear Sheet (Markdown)",
        data=tearsheet_md.encode("utf-8"),
        file_name=f"nse_{primary_strategy}_tearsheet.md",
        mime="text/markdown",
        width="stretch",
    )

    if primary.latest_factor_snapshot is not None:
        render_section_header(
            f"Current Active Portfolio & Factor Z-Scores (As of {primary.latest_factor_snapshot.as_of_date.date()})",
            "Positive z-scores (+1.0 to +3.0) mean a stock ranks strongly above the NSE universe average on that factor.",
        )
        latest_w = primary.weights_history.iloc[-1]
        snap_df = primary.latest_factor_snapshot.z_scores.copy()
        snap_df["composite_score"] = primary.latest_factor_snapshot.composite_score
        snap_df["active_weight"] = latest_w.reindex(snap_df.index).fillna(0.0)
        snap_df["sector"] = [SECTOR_MAP.get(t, "Other") for t in snap_df.index]
        snap_df.index = [t.replace(".NS", "") for t in snap_df.index]
        snap_df = snap_df.sort_values("active_weight", ascending=False)
        st.dataframe(
            _safe_style_table(
                snap_df,
                {
                    "momentum": "{:+.2f}",
                    "low_volatility": "{:+.2f}",
                    "value": "{:+.2f}",
                    "quality": "{:+.2f}",
                    "composite_score": "{:+.2f}",
                    "active_weight": "{:.2%}",
                },
            ),
            width="stretch",
        )

    render_glossary_expander(
        "Plain-English Guide — How to Read Factor Backtesting Metrics",
        [
            ("12-1M Momentum", "Measures 12-month price strength while skipping the most recent month to avoid short-term profit-taking reversals."),
            ("Low Volatility", "Favors stocks with calmer daily swings, which historically protect capital better during market selloffs."),
            ("Value (Earnings Yield)", "Computes EPS / Price using 90-day lagged annual financial statements to find cheaper earnings streams without look-ahead bias."),
            ("Quality (ROE)", "Targets profitable businesses generating high Return on Equity from lagged income statements and balance sheets."),
            ("Sharpe & Sortino Ratios", "Measures return above India's 6.5% risk-free rate per unit of risk. Above 0.7 is strong; above 1.0 is institutional-grade."),
        ],
    )


def _render_optimizer_tab(
    stock_prices: pd.DataFrame,
    benchmark_prices: pd.Series,
    max_weight: float,
    risk_free_rate: float,
    use_ledoit_wolf: bool,
    base_cfg: BacktestConfig,
) -> dict[str, pd.Series]:
    returns = stock_prices.pct_change(fill_method=None).dropna(how="any")
    n_assets = returns.shape[1]
    effective_cap = max(max_weight, 1.0 / max(n_assets, 1) + 0.01)

    constraints = OptimizationConstraints(
        min_weight=0.0,
        max_weight=min(1.0, effective_cap),
        risk_free_rate=risk_free_rate,
        covariance_shrinkage=None if use_ledoit_wolf else 0.0,
    )
    ef = compute_efficient_frontier(returns=returns, constraints=constraints, n_points=35)

    cov_desc = (
        f"Analytical Ledoit-Wolf shrinkage (intensity {ef.shrinkage_intensity:.3f})"
        if use_ledoit_wolf
        else "unshrunk sample covariance"
    )
    render_insight_callout(
        title="Portfolio Construction Insight — Why Diversification Beats Picking One Stock",
        body=(
            f"Using {cov_desc} with a {constraints.max_weight:.0%} maximum per-stock cap, the Maximum Sharpe portfolio achieves "
            f"{ef.max_sharpe.expected_return:.2%} expected return at {ef.max_sharpe.volatility:.2%} volatility (Sharpe {ef.max_sharpe.sharpe_ratio:.2f}), "
            f"while Minimum Variance trims risk to {ef.min_variance.volatility:.2%}. Below the frontier, check the Walk-Forward Backtest to see how each optimizer performs strictly out-of-sample."
        ),
        tone="indigo",
    )

    ef_fig = go.Figure()
    if not ef.frontier_points.empty:
        ef_fig.add_trace(
            go.Scatter(
                x=ef.frontier_points["volatility"] * 100.0,
                y=ef.frontier_points["expected_return"] * 100.0,
                mode="lines",
                name="Efficient Frontier",
                line={"color": GROWW_MINT, "width": 3.2},
            )
        )
    ef_fig.add_trace(
        go.Scatter(
            x=ef.asset_metrics["volatility"] * 100.0,
            y=ef.asset_metrics["expected_return"] * 100.0,
            mode="markers+text",
            text=[t.replace(".NS", "") for t in ef.asset_metrics["ticker"]],
            textposition="top center",
            textfont={"size": 9, "color": GROWW_MUTED},
            name="Individual NSE Stocks",
            marker={"size": 7, "color": "#64748B", "opacity": 0.8},
        )
    )
    special_portfolios = [
        (ef.max_sharpe, GROWW_MINT, "star", 16),
        (ef.min_variance, GROWW_AMBER, "diamond", 13),
        (ef.risk_parity, GROWW_PURPLE, "triangle-up", 13),
        (ef.equal_weight, GROWW_INDIGO, "circle", 11),
    ]
    for port, color, symbol, size in special_portfolios:
        ef_fig.add_trace(
            go.Scatter(
                x=[port.volatility * 100.0],
                y=[port.expected_return * 100.0],
                mode="markers",
                name=f"{port.strategy} (Sharpe {port.sharpe_ratio:.2f})",
                marker={"size": size, "color": color, "symbol": symbol, "line": {"width": 1.5, "color": "#FFFFFF"}},
            )
        )
    apply_groww_plotly_theme(
        ef_fig,
        title="Markowitz Efficient Frontier — Best Possible Return for Every Risk Level",
        xaxis_title="Annualized Volatility / Risk (%)",
        yaxis_title="Expected Annualized Return (%)",
        height=470,
    )
    ef_fig.update_layout(hovermode="closest")
    st.plotly_chart(ef_fig, width="stretch", theme=None)

    portfolios = {
        "Maximum Sharpe": ef.max_sharpe,
        "Minimum Variance": ef.min_variance,
        "Risk Parity": ef.risk_parity,
        "Equal Weight": ef.equal_weight,
    }
    selected_name = st.selectbox("Select Portfolio Blueprint to Inspect Holdings & Risk Share", list(portfolios.keys()))
    chosen = portfolios[selected_name]
    div_metrics = compute_diversification_metrics(returns, chosen.weights)

    render_kpi_grid(
        [
            KPICardData(
                label="Expected Return",
                value=_format_pct(chosen.expected_return),
                delta_tone="pos",
                subtitle="Annualized historical return estimate for this weight mix.",
            ),
            KPICardData(
                label="Portfolio Volatility",
                value=_format_pct(chosen.volatility),
                delta=f"-{_format_pct(div_metrics['volatility_reduction'])} saved",
                delta_tone="pos",
                subtitle="Risk saved purely from combining uncorrelated NSE sectors.",
            ),
            KPICardData(
                label="Sharpe Ratio",
                value=_format_num(chosen.sharpe_ratio),
                delta_tone="pos" if chosen.sharpe_ratio >= 0.7 else "neutral",
                subtitle="Reward-to-risk score above the India risk-free rate.",
            ),
            KPICardData(
                label="Diversification Ratio",
                value=f"{div_metrics['diversification_ratio']:.2f}x",
                delta=f"Cap {constraints.max_weight:.0%}",
                delta_tone="neutral",
                subtitle="Values above 1.0x confirm true cross-stock risk diversification.",
            ),
        ]
    )

    active_weights = chosen.weights[chosen.weights > 1e-4].sort_values(ascending=True)
    w_col, s_col = st.columns(2)
    with w_col:
        w_fig = go.Figure(
            go.Bar(
                x=active_weights.values * 100.0,
                y=[t.replace(".NS", "") for t in active_weights.index],
                orientation="h",
                marker_color=GROWW_MINT,
            )
        )
        apply_groww_plotly_theme(
            w_fig,
            title=f"{selected_name} — Stock Capital Allocation (%)",
            xaxis_title="Portfolio Weight (%)",
            height=380,
        )
        w_fig.update_layout(hovermode="closest")
        st.plotly_chart(w_fig, width="stretch", theme=None)

    with s_col:
        sector_series = pd.Series({t: SECTOR_MAP.get(t, "Other") for t in chosen.weights.index})
        sector_weights = chosen.weights.groupby(sector_series).sum()
        sector_weights = sector_weights[sector_weights > 1e-4].sort_values(ascending=False)
        s_fig = px.pie(
            names=sector_weights.index,
            values=sector_weights.values * 100.0,
            hole=0.52,
            color_discrete_sequence=[GROWW_MINT, GROWW_INDIGO, GROWW_AMBER, GROWW_PURPLE, GROWW_SKY, GROWW_CORAL],
        )
        apply_groww_plotly_theme(
            s_fig,
            title=f"{selected_name} — Sector Exposure Mix (%)",
            height=380,
            is_cartesian=False,
        )
        st.plotly_chart(s_fig, width="stretch", theme=None)

    rc_pct = (chosen.risk_contributions / max(chosen.risk_contributions.sum(), 1e-12)) * 100.0
    compare_rc = pd.DataFrame(
        {
            "Ticker": [t.replace(".NS", "") for t in chosen.weights.index],
            "Capital Weight (%)": chosen.weights.values * 100.0,
            "Risk Contribution (%)": rc_pct.values,
        }
    )
    compare_rc = compare_rc[compare_rc["Capital Weight (%)"] > 0.1].sort_values(
        "Risk Contribution (%)", ascending=False
    )
    rc_melted = compare_rc.melt(id_vars="Ticker", var_name="Metric", value_name="Share (%)")
    rc_fig = px.bar(
        rc_melted,
        x="Ticker",
        y="Share (%)",
        color="Metric",
        barmode="group",
        color_discrete_sequence=[GROWW_INDIGO, GROWW_MINT],
    )
    apply_groww_plotly_theme(
        rc_fig,
        title=f"{selected_name} — Capital Weight vs. True Risk Contribution (%)",
        xaxis_title="Stock",
        yaxis_title="Share of Total (%)",
        height=350,
    )
    st.plotly_chart(rc_fig, width="stretch", theme=None)

    st.download_button(
        label=f"Export {selected_name} Weights & Risk Contributions (CSV)",
        data=compare_rc.to_csv(index=False).encode("utf-8"),
        file_name=f"nse_{selected_name.lower().replace(' ', '_')}_weights.csv",
        mime="text/csv",
    )

    render_section_header(
        "Out-of-Sample Walk-Forward Optimizer Backtest",
        "Eliminates hindsight bias by re-fitting Ledoit-Wolf covariance, HRP, Risk Parity, Min Variance, and Max Sharpe strictly on trailing 252-day data at every rebalance.",
    )
    wf_results = compare_strategies(
        prices=stock_prices,
        benchmark_prices=benchmark_prices if not benchmark_prices.empty else None,
        strategies=(
            "walk_forward_min_variance",
            "walk_forward_risk_parity",
            "walk_forward_hrp",
            "walk_forward_max_sharpe",
            "equal_weight",
        ),
        base_config=base_cfg,
    )
    wf_fig = go.Figure()
    for key, res in wf_results.items():
        wf_fig.add_trace(
            go.Scatter(
                x=res.net_equity_curve.index,
                y=res.net_equity_curve * 100.0,
                mode="lines",
                name=STRATEGY_LABELS.get(key, key),
                line={"width": 2.4},
            )
        )
    bench_eq = wf_results["equal_weight"].benchmark_equity_curve
    if bench_eq is not None:
        wf_fig.add_trace(
            go.Scatter(
                x=bench_eq.index,
                y=bench_eq * 100.0,
                mode="lines",
                name="Nifty 50 (^NSEI)",
                line={"width": 2.3, "color": GROWW_AMBER, "dash": "dash"},
            )
        )
    apply_groww_plotly_theme(
        wf_fig,
        title="Walk-Forward Out-of-Sample Wealth Growth (₹100 Base, Net of Costs)",
        xaxis_title="Date",
        yaxis_title="Portfolio Value (₹)",
        height=390,
        show_range_selector=True,
    )
    st.plotly_chart(wf_fig, width="stretch", theme=None)

    wf_table = _build_strategy_summary_table(wf_results, wf_results["equal_weight"].benchmark_summary)
    st.dataframe(
        _safe_style_table(
            wf_table,
            {
                "Net CAGR": "{:.2%}",
                "Gross CAGR": "{:.2%}",
                "Cost Drag": "{:.2%}",
                "Ann. Volatility": "{:.2%}",
                "Sharpe Ratio": "{:.2f}",
                "Sortino Ratio": "{:.2f}",
                "Calmar Ratio": "{:.2f}",
                "Max Drawdown": "{:.2%}",
                "Beta vs Nifty 50": "{:.2f}",
                "Info Ratio": "{:.2f}",
                "Ann. Turnover": "{:.1%}",
            },
        ),
        width="stretch",
        hide_index=True,
    )

    render_glossary_expander(
        "Plain-English Guide — Markowitz, Ledoit-Wolf & Risk Parity",
        [
            ("Efficient Frontier", "The top curve of portfolios offering the highest return for every possible level of risk — any stock below the curve is less efficient."),
            ("Ledoit-Wolf Shrinkage", "Mathematically pulls noisy sample correlations toward a stable target so the optimizer doesn't overfit historical quirks."),
            ("Risk Parity", "Instead of putting equal money in each stock, it sizes holdings so every stock contributes an equal slice of total portfolio volatility."),
            ("Walk-Forward Testing", "Proves whether an optimizer actually works live by recalculating weights using only past data at every rebalance date."),
        ],
    )
    return {name: obj.weights for name, obj in portfolios.items()}


def _render_black_litterman_tab(
    stock_prices: pd.DataFrame,
    benchmark_prices: pd.Series,
    latest_snapshot,
    max_weight: float,
    risk_free_rate: float,
    use_ledoit_wolf: bool,
) -> pd.Series:
    returns = stock_prices.pct_change(fill_method=None).dropna(how="any")
    tickers = list(returns.columns)
    n_assets = len(tickers)
    effective_cap = max(max_weight, 1.0 / max(n_assets, 1) + 0.01)

    bench_ret = benchmark_prices.pct_change(fill_method=None).dropna() if not benchmark_prices.empty else pd.Series(dtype=float)
    default_delta = round(estimate_risk_aversion(bench_ret, risk_free_rate=risk_free_rate), 2)

    render_insight_callout(
        title="Why Portfolio Managers Love Black-Litterman",
        body=(
            "Standard Markowitz often makes extreme all-or-nothing bets on whichever stock happened to rally last year. "
            "Black-Litterman starts from calm market-equilibrium returns (Π = δΣw) and smoothly tilts your portfolio ONLY where you express high-confidence views — either from our quantitative factor model or your own fundamental research."
        ),
        tone="indigo",
    )

    p_col1, p_col2, p_col3 = st.columns(3)
    risk_aversion = p_col1.slider(
        "Market Risk Aversion (δ)",
        min_value=1.0,
        max_value=6.0,
        value=float(default_delta),
        step=0.1,
        help="Higher δ means investors demand more return per unit of market risk.",
    )
    tau = p_col2.slider(
        "Prior Uncertainty Scalar (τ)",
        min_value=0.01,
        max_value=0.20,
        value=0.05,
        step=0.01,
        help="Controls how strongly your views move the equilibrium prior (typically 0.025–0.05).",
    )
    include_factor_views = p_col3.checkbox("Auto-Include Quant Factor Relative Views", value=True)

    views: list[InvestorView] = []
    if include_factor_views and latest_snapshot is not None:
        views.extend(generate_factor_views_from_snapshot(latest_snapshot, n_pairs=3))

    with st.expander("Customize Your Own Discretionary Stock Views (Optional)", expanded=True):
        v_left, v_right = st.columns(2)
        with v_left:
            enable_abs = st.checkbox("Absolute Return View (Single Stock)", value=True)
            abs_asset = st.selectbox("Select Stock", options=tickers, index=0, key="bl_abs_asset")
            abs_ret = st.slider("Expected Annual Return (%)", min_value=0, max_value=40, value=20, key="bl_abs_ret") / 100.0
            abs_conf = st.slider("Confidence Level (%)", min_value=10, max_value=95, value=65, key="bl_abs_conf") / 100.0
            if enable_abs:
                views.append(
                    InvestorView(
                        long_asset=abs_asset,
                        expected_return=abs_ret,
                        confidence=abs_conf,
                        label=f"Absolute: {abs_asset.replace('.NS', '')} expected to return {abs_ret:.0%}",
                    )
                )
        with v_right:
            enable_rel = st.checkbox("Relative Pair View (Stock A beats Stock B)", value=True)
            rel_long = st.selectbox("Outperformer (Long)", options=tickers, index=min(1, n_assets - 1), key="bl_rel_long")
            rel_short = st.selectbox("Underperformer (Short)", options=tickers, index=min(2, n_assets - 1), key="bl_rel_short")
            rel_spread = st.slider("Expected Outperformance Spread (%)", min_value=1, max_value=20, value=4, key="bl_rel_spread") / 100.0
            rel_conf = st.slider("Relative Confidence (%)", min_value=10, max_value=95, value=70, key="bl_rel_conf") / 100.0
            if enable_rel and rel_long != rel_short:
                views.append(
                    InvestorView(
                        long_asset=rel_long,
                        short_asset=rel_short,
                        expected_return=rel_spread,
                        confidence=rel_conf,
                        label=f"Relative: {rel_long.replace('.NS', '')} outperforms {rel_short.replace('.NS', '')} by +{rel_spread:.0%}",
                    )
                )

    bl_cfg = BlackLittermanConfig(
        risk_aversion=float(risk_aversion),
        tau=float(tau),
        risk_free_rate=risk_free_rate,
        min_weight=0.0,
        max_weight=min(1.0, effective_cap),
        covariance_shrinkage=None if use_ledoit_wolf else 0.0,
    )
    bl_res = compute_black_litterman(returns=returns, views=views, config=bl_cfg)
    port = bl_res.optimized_portfolio

    render_kpi_grid(
        [
            KPICardData(
                label="Posterior Expected Return",
                value=_format_pct(port.expected_return),
                delta_tone="pos",
                subtitle="Bayesian blended return combining market prior + your active views.",
            ),
            KPICardData(
                label="Posterior Volatility",
                value=_format_pct(port.volatility),
                subtitle="Expected annualized portfolio risk including estimation uncertainty.",
            ),
            KPICardData(
                label="Posterior Sharpe Ratio",
                value=_format_num(port.sharpe_ratio),
                delta_tone="pos" if port.sharpe_ratio >= 0.7 else "neutral",
                subtitle="Risk-adjusted return of the final Black-Litterman portfolio.",
            ),
            KPICardData(
                label="Active Views & Max Tilt",
                value=str(len(bl_res.views_applied)),
                delta=f"Max Tilt {_format_pct(float(bl_res.active_tilts.abs().max()))}",
                delta_tone="neutral",
                subtitle="Largest overweight/underweight move away from the neutral baseline.",
            ),
        ]
    )

    if bl_res.views_applied:
        views_df = pd.DataFrame(
            [
                {
                    "Active View": v.label or f"{v.long_asset} vs {v.short_asset or 'Absolute'}",
                    "View Type": "Relative Pair" if v.is_relative else "Absolute",
                    "Target Return / Spread": v.expected_return,
                    "Confidence": v.confidence,
                }
                for v in bl_res.views_applied
            ]
        )
        st.dataframe(
            views_df.style.format({"Target Return / Spread": "{:+.2%}", "Confidence": "{:.0%}"}),
            width="stretch",
            hide_index=True,
        )

    c_left, c_right = st.columns(2)
    with c_left:
        ret_df = bl_res.return_comparison[["Ticker", "Implied Prior Return", "BL Posterior Return"]].copy()
        ret_df["Ticker"] = [t.replace(".NS", "") for t in ret_df["Ticker"]]
        ret_df["Implied Prior Return"] *= 100.0
        ret_df["BL Posterior Return"] *= 100.0
        ret_melted = ret_df.melt(id_vars="Ticker", var_name="Estimate", value_name="Annualized Return (%)")
        ret_fig = px.bar(
            ret_melted,
            x="Ticker",
            y="Annualized Return (%)",
            color="Estimate",
            barmode="group",
            color_discrete_sequence=[GROWW_INDIGO, GROWW_MINT],
        )
        apply_groww_plotly_theme(
            ret_fig,
            title="Equilibrium Prior vs. Posterior Return (%)",
            xaxis_title="Stock",
            yaxis_title="Expected Return (%)",
            height=410,
        )
        st.plotly_chart(ret_fig, width="stretch", theme=None)

    with c_right:
        tilts = bl_res.active_tilts.sort_values(ascending=True)
        tilt_colors = [GROWW_MINT if val >= 0.0 else GROWW_CORAL for val in tilts.values]
        tilt_fig = go.Figure(
            go.Bar(
                x=tilts.values * 100.0,
                y=[t.replace(".NS", "") for t in tilts.index],
                orientation="h",
                marker_color=tilt_colors,
            )
        )
        tilt_fig.add_vline(x=0.0, line_color="#64748B", line_width=1)
        apply_groww_plotly_theme(
            tilt_fig,
            title="Active Portfolio Tilts vs. Prior (pp)",
            xaxis_title="Weight Tilt (Percentage Points)",
            height=410,
        )
        tilt_fig.update_layout(hovermode="closest")
        st.plotly_chart(tilt_fig, width="stretch", theme=None)

    render_section_header(
        "Black-Litterman Posterior Allocation Table",
        "Shows exactly how each stock's expected return and weight shifted after incorporating your views.",
    )
    display_comp = bl_res.return_comparison.copy()
    display_comp["Ticker"] = [t.replace(".NS", "") for t in display_comp["Ticker"]]
    display_comp = display_comp.sort_values("BL Weight", ascending=False)
    st.dataframe(
        display_comp.style.format(
            {
                "Historical Mean": "{:.2%}",
                "Implied Prior Return": "{:.2%}",
                "BL Posterior Return": "{:.2%}",
                "Return Shift": "{:+.2%}",
                "Prior Weight": "{:.2%}",
                "BL Weight": "{:.2%}",
                "Active Tilt": "{:+.2%}",
            }
        ),
        width="stretch",
        hide_index=True,
    )
    st.download_button(
        label="Export Black-Litterman Allocation (CSV)",
        data=display_comp.to_csv(index=False).encode("utf-8"),
        file_name="nse_black_litterman_allocation.csv",
        mime="text/csv",
    )
    return port.weights


def _render_hrp_rmt_tab(
    stock_prices: pd.DataFrame,
    optimized_weights: dict[str, pd.Series],
    max_weight: float,
    risk_free_rate: float,
) -> pd.Series:
    returns = stock_prices.pct_change(fill_method=None).dropna(how="any")
    effective_cap = max(max_weight, 1.0 / max(returns.shape[1], 1) + 0.01)

    c1, c2 = st.columns(2)
    linkage_method = c1.selectbox("Hierarchical Clustering Linkage", options=["ward", "average", "single", "complete"], index=0)
    use_rmt = c2.checkbox("Apply Marchenko-Pastur Random Matrix Denoising", value=True)

    hrp_res = compute_hrp_allocation(
        returns=returns,
        risk_free_rate=risk_free_rate,
        min_weight=0.0,
        max_weight=min(1.0, effective_cap),
        linkage_method=linkage_method,
        use_rmt_denoising=use_rmt,
    )
    port = hrp_res.portfolio

    if hrp_res.rmt_result is not None:
        rmt = hrp_res.rmt_result
        render_insight_callout(
            title=f"Random Matrix Discovery — {rmt.n_signal_factors} True Market/Sector Drivers Found",
            body=(
                f"Out of {returns.shape[1]} correlation eigenvalues, only {rmt.n_signal_factors} sit above the Marchenko-Pastur noise ceiling (λ+ = {rmt.lambda_plus:.2f}), "
                f"explaining {rmt.variance_explained_by_signal:.1%} of total NSE co-movement. The remaining {returns.shape[1] - rmt.n_signal_factors} noisy eigenvalues are cleaned before Hierarchical Risk Parity allocates capital without any fragile matrix inversion."
            ),
            tone="mint",
        )

    kpi_cards = [
        KPICardData(
            label="HRP Expected Return",
            value=_format_pct(port.expected_return),
            delta_tone="pos",
            subtitle="Annualized return of the tree-clustered HRP allocation.",
        ),
        KPICardData(
            label="HRP Volatility",
            value=_format_pct(port.volatility),
            subtitle="Stable out-of-sample risk without covariance matrix inversion.",
        ),
        KPICardData(
            label="HRP Sharpe Ratio",
            value=_format_num(port.sharpe_ratio),
            delta_tone="pos" if port.sharpe_ratio >= 0.6 else "neutral",
            subtitle="Risk-adjusted performance of HRP weights.",
        ),
    ]
    if hrp_res.rmt_result is not None:
        rmt = hrp_res.rmt_result
        kpi_cards.extend(
            [
                KPICardData(
                    label="True Signal Factors",
                    value=f"{rmt.n_signal_factors} / {returns.shape[1]}",
                    delta=f"λ+ = {rmt.lambda_plus:.2f}",
                    delta_tone="pos",
                    subtitle="Eigenvalues exceeding random-matrix noise threshold.",
                ),
                KPICardData(
                    label="Signal Variance Share",
                    value=_format_pct(rmt.variance_explained_by_signal),
                    delta=f"T/N = {rmt.aspect_ratio_q:.1f}",
                    delta_tone="neutral",
                    subtitle="Share of market correlation driven by real structural factors.",
                ),
            ]
        )
    render_kpi_grid(kpi_cards)

    left_col, right_col = st.columns(2)
    with left_col:
        if hrp_res.rmt_result is not None:
            rmt = hrp_res.rmt_result
            eig_idx = np.arange(1, len(rmt.raw_eigenvalues) + 1)
            eig_fig = go.Figure()
            eig_fig.add_trace(
                go.Bar(
                    x=eig_idx,
                    y=rmt.raw_eigenvalues,
                    name="Empirical Eigenvalues",
                    marker_color=GROWW_INDIGO,
                    opacity=0.82,
                )
            )
            eig_fig.add_trace(
                go.Scatter(
                    x=eig_idx,
                    y=rmt.denoised_eigenvalues,
                    mode="lines+markers",
                    name="Denoised (MP Shrunk)",
                    line={"color": GROWW_MINT, "width": 2.5},
                )
            )
            eig_fig.add_hline(
                y=rmt.lambda_plus,
                line_dash="dash",
                line_color=GROWW_CORAL,
                annotation_text=f"Noise Cutoff λ+ = {rmt.lambda_plus:.2f}",
            )
            apply_groww_plotly_theme(
                eig_fig,
                title="Correlation Eigenspectrum vs. Marchenko-Pastur Cutoff",
                xaxis_title="Principal Component Rank",
                yaxis_title="Eigenvalue",
                height=360,
            )
            st.plotly_chart(eig_fig, width="stretch", theme=None)

            grid = np.linspace(max(rmt.lambda_minus * 0.8, 0.01), max(rmt.lambda_plus * 1.4, 2.0), 250)
            mp_pdf = marchenko_pastur_pdf(grid, rmt.aspect_ratio_q)
            mp_fig = go.Figure()
            mp_fig.add_trace(
                go.Histogram(
                    x=rmt.raw_eigenvalues[rmt.raw_eigenvalues <= rmt.lambda_plus * 1.4],
                    histnorm="probability density",
                    nbinsx=16,
                    name="Empirical Bulk",
                    marker_color=GROWW_PURPLE,
                    opacity=0.65,
                )
            )
            mp_fig.add_trace(
                go.Scatter(
                    x=grid,
                    y=mp_pdf,
                    mode="lines",
                    name="Theoretical Marchenko-Pastur PDF",
                    line={"color": GROWW_AMBER, "width": 2.8},
                )
            )
            apply_groww_plotly_theme(
                mp_fig,
                title="Noise Bulk vs. Marchenko-Pastur PDF",
                xaxis_title="Eigenvalue (λ)",
                yaxis_title="Density",
                height=310,
            )
            st.plotly_chart(mp_fig, width="stretch", theme=None)

    with right_col:
        qd = hrp_res.quasi_diagonal_correlation
        short_ord = [t.replace(".NS", "") for t in qd.columns]
        qd_fig = px.imshow(
            qd.to_numpy(),
            x=short_ord,
            y=short_ord,
            color_continuous_scale=[[0.0, "#EB5B3C"], [0.5, "#1B1F24"], [1.0, "#00D09C"]],
            zmin=-1.0,
            zmax=1.0,
        )
        apply_groww_plotly_theme(
            qd_fig,
            title=f"Quasi-Diagonal NSE Clusters ({linkage_method.title()})",
            height=685,
        )
        qd_fig.update_layout(hovermode="closest")
        st.plotly_chart(qd_fig, width="stretch", theme=None)

    comp_df = pd.DataFrame(
        {
            "Ticker": [t.replace(".NS", "") for t in port.weights.index],
            "HRP Weight (%)": port.weights.values * 100.0,
            "Risk Parity (%)": optimized_weights["Risk Parity"].reindex(port.weights.index).fillna(0.0).values * 100.0,
            "Max Sharpe (%)": optimized_weights["Maximum Sharpe"].reindex(port.weights.index).fillna(0.0).values * 100.0,
        }
    ).sort_values("HRP Weight (%)", ascending=False)
    comp_melted = comp_df.melt(id_vars="Ticker", var_name="Allocator", value_name="Weight (%)")
    comp_fig = px.bar(
        comp_melted,
        x="Ticker",
        y="Weight (%)",
        color="Allocator",
        barmode="group",
        color_discrete_sequence=[GROWW_MINT, GROWW_PURPLE, GROWW_INDIGO],
    )
    apply_groww_plotly_theme(
        comp_fig,
        title="Allocator Comparison — HRP vs. Risk Parity vs. Markowitz Max Sharpe",
        xaxis_title="Stock",
        yaxis_title="Portfolio Weight (%)",
        height=380,
    )
    st.plotly_chart(comp_fig, width="stretch", theme=None)

    st.download_button(
        label="Export HRP Allocation Comparison (CSV)",
        data=comp_df.to_csv(index=False).encode("utf-8"),
        file_name="nse_hrp_allocation.csv",
        mime="text/csv",
    )

    render_glossary_expander(
        "Plain-English Guide — Random Matrix Theory & Hierarchical Risk Parity",
        [
            ("Marchenko-Pastur Law", "Physics-inspired math proving how large random noise correlations can look by pure chance. Anything above λ+ is real market/sector structure."),
            ("Quasi-Diagonalization", "Reorders the correlation matrix so stocks that move together (e.g., private banks or IT exporters) sit next to each other in glowing blocks."),
            ("Recursive Bisection (HRP)", "Splits the stock tree in half repeatedly and allocates more capital to calmer clusters — avoiding the matrix-inversion blowups of classic Markowitz."),
        ],
    )
    return port.weights


def _render_risk_tab(
    stock_prices: pd.DataFrame,
    benchmark_prices: pd.Series,
    optimized_weights: dict[str, pd.Series],
    primary_backtest,
    horizon_days: int,
    n_simulations: int,
    student_t_df: float,
) -> None:
    asset_returns = stock_prices.pct_change(fill_method=None).dropna(how="any")
    target_choices = list(optimized_weights.keys()) + ["Latest Factor Strategy Holdings"]
    selected_port = st.selectbox("Choose Portfolio to Stress-Test", target_choices)
    if selected_port == "Latest Factor Strategy Holdings":
        weights = primary_backtest.weights_history.iloc[-1].reindex(asset_returns.columns).fillna(0.0)
        port_returns = primary_backtest.net_returns
    else:
        weights = optimized_weights[selected_port].reindex(asset_returns.columns).fillna(0.0)
        port_returns = pd.Series(
            asset_returns.to_numpy(dtype=float) @ weights.to_numpy(dtype=float),
            index=asset_returns.index,
            name=selected_port,
        )

    hist_95 = compute_historical_var_cvar(port_returns, confidence_level=0.95, horizon_days=horizon_days)
    hist_99 = compute_historical_var_cvar(port_returns, confidence_level=0.99, horizon_days=horizon_days)
    param_95 = compute_parametric_var_cvar(port_returns, confidence_level=0.95, horizon_days=horizon_days)
    param_99 = compute_parametric_var_cvar(port_returns, confidence_level=0.99, horizon_days=horizon_days)
    mc_gauss = compute_monte_carlo_var_cvar(
        asset_returns=asset_returns,
        weights=weights,
        horizon_days=horizon_days,
        n_simulations=n_simulations,
        seed=42,
        distribution="gaussian",
    )
    mc_t = compute_monte_carlo_var_cvar(
        asset_returns=asset_returns,
        weights=weights,
        horizon_days=horizon_days,
        n_simulations=n_simulations,
        seed=42,
        distribution="student_t",
        degrees_of_freedom=student_t_df,
    )

    loss_10l_95 = mc_t.var_95 * 1000000.0
    loss_10l_99 = mc_t.cvar_99 * 1000000.0
    render_insight_callout(
        title=f"Tail-Risk Reality Check — What a Bad {horizon_days}-Day Shock Looks Like on ₹10,00,000",
        body=(
            f"Under fat-tailed Student-t simulation (df={student_t_df:.0f}), a 1-in-20 bad {horizon_days}-day event risks losing "
            f"₹{loss_10l_95:,.0f} ({mc_t.var_95:.2%}), while an extreme 1-in-100 crash averages ₹{loss_10l_99:,.0f} ({mc_t.cvar_99:.2%} CVaR). "
            f"Notice how Student-t 99% CVaR ({mc_t.cvar_99:.2%}) captures heavier crash risk than a standard Gaussian bell curve ({mc_gauss.cvar_99:.2%})."
        ),
        tone="amber",
    )

    render_kpi_grid(
        [
            KPICardData(
                label=f"Gaussian MC 99% VaR ({horizon_days}D)",
                value=_format_pct(mc_gauss.var_99),
                delta=f"CVaR {_format_pct(mc_gauss.cvar_99)}",
                delta_tone="neutral",
                subtitle="Correlated normal-distribution worst 1% loss threshold.",
            ),
            KPICardData(
                label=f"Student-t 99% VaR (df={student_t_df:.0f})",
                value=_format_pct(mc_t.var_99),
                delta=f"CVaR {_format_pct(mc_t.cvar_99)}",
                delta_tone="neg",
                subtitle="Fat-tail Cholesky simulation built for real equity crashes.",
            ),
            KPICardData(
                label=f"Historical 95% VaR ({horizon_days}D)",
                value=_format_pct(hist_95.var),
                delta=f"CVaR {_format_pct(hist_95.cvar)}",
                delta_tone="neutral",
                subtitle="Actual worst 5% loss observed in NSE history.",
            ),
            KPICardData(
                label=f"Historical 99% CVaR ({horizon_days}D)",
                value=_format_pct(hist_99.cvar),
                delta=f"VaR {_format_pct(hist_99.var)}",
                delta_tone="neg",
                subtitle="Average loss during the worst 1% of historical trading days.",
            ),
        ]
    )

    var_table = pd.DataFrame(
        [
            {
                "Risk Engine": "Historical Empirical Simulation",
                "95% VaR": hist_95.var,
                "95% CVaR (Expected Shortfall)": hist_95.cvar,
                "99% VaR": hist_99.var,
                "99% CVaR (Expected Shortfall)": hist_99.cvar,
            },
            {
                "Risk Engine": "Parametric Gaussian (Variance-Covariance)",
                "95% VaR": param_95.var,
                "95% CVaR (Expected Shortfall)": param_95.cvar,
                "99% VaR": param_99.var,
                "99% CVaR (Expected Shortfall)": param_99.cvar,
            },
            {
                "Risk Engine": f"Cholesky Monte Carlo — Gaussian ({n_simulations:,} paths)",
                "95% VaR": mc_gauss.var_95,
                "95% CVaR (Expected Shortfall)": mc_gauss.cvar_95,
                "99% VaR": mc_gauss.var_99,
                "99% CVaR (Expected Shortfall)": mc_gauss.cvar_99,
            },
            {
                "Risk Engine": f"Cholesky Monte Carlo — Student-t df={student_t_df:.0f} ({n_simulations:,} paths)",
                "95% VaR": mc_t.var_95,
                "95% CVaR (Expected Shortfall)": mc_t.cvar_95,
                "99% VaR": mc_t.var_99,
                "99% CVaR (Expected Shortfall)": mc_t.cvar_99,
            },
        ]
    )
    st.dataframe(
        var_table.style.format(
            {
                "95% VaR": "{:.2%}",
                "95% CVaR (Expected Shortfall)": "{:.2%}",
                "99% VaR": "{:.2%}",
                "99% CVaR (Expected Shortfall)": "{:.2%}",
            }
        ),
        width="stretch",
        hide_index=True,
    )

    hist_fig = go.Figure()
    hist_fig.add_trace(
        go.Histogram(
            x=mc_gauss.simulated_returns * 100.0,
            nbinsx=80,
            name="Gaussian Cholesky Paths",
            marker_color=GROWW_INDIGO,
            opacity=0.52,
        )
    )
    hist_fig.add_trace(
        go.Histogram(
            x=mc_t.simulated_returns * 100.0,
            nbinsx=80,
            name=f"Fat-Tail Student-t (df={student_t_df:.0f}) Paths",
            marker_color=GROWW_CORAL,
            opacity=0.48,
        )
    )
    hist_fig.add_vline(
        x=-mc_gauss.cvar_99 * 100.0,
        line_width=2,
        line_dash="dash",
        line_color=GROWW_SKY,
        annotation_text=f"Gauss 99% CVaR: -{mc_gauss.cvar_99:.2%}",
        annotation_position="top right",
        annotation_bgcolor=get_active_palette().hover_bg,
    )
    hist_fig.add_vline(
        x=-mc_t.cvar_99 * 100.0,
        line_width=2,
        line_dash="solid",
        line_color=GROWW_CORAL,
        annotation_text=f"Student-t 99% CVaR: -{mc_t.cvar_99:.2%}",
        annotation_position="top left",
        annotation_yshift=-26,
        annotation_bgcolor=get_active_palette().hover_bg,
    )
    apply_groww_plotly_theme(
        hist_fig,
        title=f"Simulated {horizon_days}-Day Portfolio P&L Distribution — Gaussian vs. Fat-Tail Student-t",
        xaxis_title=f"{horizon_days}-Day Return (%)",
        yaxis_title="Simulated Paths",
        height=420,
    )
    hist_fig.update_layout(barmode="overlay", hovermode="closest")
    st.plotly_chart(hist_fig, width="stretch", theme=None)

    bench_ret = benchmark_prices.pct_change(fill_method=None).dropna() if not benchmark_prices.empty else None
    stress_results = compute_historical_stress_tests(port_returns, benchmark_returns=bench_ret)
    if stress_results:
        render_section_header(
            "Indian Market Crisis Stress-Test Replay",
            "Replays how your selected portfolio held up compared to Nifty 50 across real Indian equity selloffs.",
        )
        stress_df = pd.DataFrame(
            [
                {
                    "Crisis Regime": s.regime,
                    "Date Window": f"{s.start_date} → {s.end_date}",
                    "Trading Days": s.trading_days,
                    "Portfolio Return": s.portfolio_return,
                    "Nifty 50 Return": s.benchmark_return,
                    "Relative Edge": s.relative_outperformance,
                    "Intra-Crisis Max DD": s.portfolio_max_drawdown,
                }
                for s in stress_results
            ]
        )
        st.dataframe(
            _safe_style_table(
                stress_df,
                {
                    "Portfolio Return": "{:+.2%}",
                    "Nifty 50 Return": "{:+.2%}",
                    "Relative Edge": "{:+.2%}",
                    "Intra-Crisis Max DD": "{:.2%}",
                },
            ),
            width="stretch",
            hide_index=True,
        )
        s_plot_df = pd.DataFrame(
            {
                "Regime": [s.regime for s in stress_results],
                selected_port: [s.portfolio_return * 100.0 for s in stress_results],
                "Nifty 50 (^NSEI)": [(s.benchmark_return or 0.0) * 100.0 for s in stress_results],
            }
        ).melt(id_vars="Regime", var_name="Series", value_name="Cumulative Return (%)")
        stress_fig = px.bar(
            s_plot_df,
            x="Regime",
            y="Cumulative Return (%)",
            color="Series",
            barmode="group",
            color_discrete_sequence=[GROWW_MINT, GROWW_AMBER],
        )
        apply_groww_plotly_theme(
            stress_fig,
            title="Crisis Drawdown Comparison — Selected Portfolio vs. Nifty 50 (%)",
            xaxis_title="Historical Stress Event",
            yaxis_title="Cumulative Return (%)",
            height=350,
        )
        st.plotly_chart(stress_fig, width="stretch", theme=None)

    c_left, c_right = st.columns(2)
    with c_left:
        if bench_ret is not None:
            r_beta = compute_rolling_beta(port_returns, bench_ret, window=126)
            beta_fig = go.Figure()
            beta_fig.add_trace(
                go.Scatter(
                    x=r_beta.index,
                    y=r_beta.values,
                    mode="lines",
                    name="126-Day Rolling Beta",
                    line={"color": GROWW_SKY, "width": 2.2},
                )
            )
            beta_fig.add_hline(y=1.0, line_dash="dash", line_color="#64748B")
            apply_groww_plotly_theme(
                beta_fig,
                title="126-Day Rolling Beta vs. Nifty 50",
                xaxis_title="Date",
                yaxis_title="Beta",
                height=340,
            )
            st.plotly_chart(beta_fig, width="stretch", theme=None)

    with c_right:
        r_vol = compute_rolling_volatility(port_returns, window=63)
        vol_fig = go.Figure()
        vol_fig.add_trace(
            go.Scatter(
                x=r_vol.index,
                y=r_vol.values * 100.0,
                mode="lines",
                name="Portfolio 63D Vol",
                line={"color": GROWW_PURPLE, "width": 2.2},
            )
        )
        if bench_ret is not None:
            b_vol = compute_rolling_volatility(bench_ret, window=63)
            vol_fig.add_trace(
                go.Scatter(
                    x=b_vol.index,
                    y=b_vol.values * 100.0,
                    mode="lines",
                    name="Nifty 50 63D Vol",
                    line={"color": GROWW_AMBER, "dash": "dash", "width": 1.8},
                )
            )
        apply_groww_plotly_theme(
            vol_fig,
            title="63-Day Rolling Annualized Volatility (%)",
            xaxis_title="Date",
            yaxis_title="Volatility (%)",
            height=340,
        )
        st.plotly_chart(vol_fig, width="stretch", theme=None)

    corr_matrix = asset_returns.corr()
    short_names = [c.replace(".NS", "") for c in corr_matrix.columns]
    corr_fig = px.imshow(
        corr_matrix.to_numpy(),
        x=short_names,
        y=short_names,
        color_continuous_scale=[[0.0, "#EB5B3C"], [0.5, "#1B1F24"], [1.0, "#00D09C"]],
        zmin=-1.0,
        zmax=1.0,
    )
    apply_groww_plotly_theme(
        corr_fig,
        title="NSE Universe Pairwise Daily Return Correlation Matrix",
        height=520,
    )
    corr_fig.update_layout(hovermode="closest")
    st.plotly_chart(corr_fig, width="stretch", theme=None)


def _render_stochastic_trend_tab(stock_prices: pd.DataFrame) -> None:
    render_insight_callout(
        title="Stochastic Stock & 7-Year Historical Trend Lab",
        body=(
            "Screen every NSE stock by its mathematical DNA — fractal trend memory (Hurst H), GARCH(1,1) volatility clustering, "
            "Kalman-filtered real trend speed, Ornstein-Uhlenbeck mean-reversion half-life, and EM crash-regime probability — then pick any stock below for a Groww-style deep dive."
        ),
        tone="mint",
    )

    with st.spinner("Running GARCH(1,1) MLE, Hurst R/S, Kalman Filter, OU, and EM volatility models across universe..."):
        summary_df, profiles = cached_universe_stochastics(stock_prices)

    if summary_df.empty:
        st.warning("Insufficient historical price data for stochastic stock modeling.")
        return

    render_section_header(
        "NSE Universe Quantitative Screener",
        "Sorted by Hurst Exponent (H > 0.55 indicates persistent multi-month trend behavior; H < 0.45 indicates mean reversion).",
    )
    st.dataframe(
        _safe_style_table(
            summary_df,
            {
                "Latest Price": "₹{:,.2f}",
                "1Y Return": "{:+.2%}",
                "3Y CAGR": "{:+.2%}",
                "Full CAGR": "{:+.2%}",
                "Kalman Drift": "{:+.2%}",
                "Hurst (H)": "{:.3f}",
                "GARCH Vol": "{:.2%}",
                "Long-Run Vol": "{:.2%}",
                "GARCH Persistence": "{:.3f}",
                "OU Half-Life (D)": "{:.1f}",
                "Trend Z-Score": "{:+.2f}",
                "Excess Kurtosis": "{:.2f}",
                "Stress Prob": "{:.1%}",
            },
        ),
        width="stretch",
        hide_index=True,
    )
    st.download_button(
        label="Export Universe Stochastic Screener (CSV)",
        data=summary_df.to_csv(index=False).encode("utf-8"),
        file_name="nse_stochastic_screener.csv",
        mime="text/csv",
    )

    st.divider()
    available_tickers = list(profiles.keys())
    selected_ticker = st.selectbox(
        "Select Any NSE Stock for Deep-Dive Historical & Mathematical Analysis",
        options=available_tickers,
        format_func=lambda t: f"{t.replace('.NS', '')}  ·  {SECTOR_MAP.get(t, 'NSE Equity')}",
        index=0,
    )
    prof = profiles[selected_ticker]
    price_series = stock_prices[selected_ticker].dropna().sort_index()
    sma50_series = price_series.rolling(50).mean()
    sma200_series = price_series.rolling(200).mean()
    recent_52w = price_series.iloc[-min(252, price_series.shape[0]) :]
    low_52w = float(recent_52w.min())
    high_52w = float(recent_52w.max())

    render_stock_header_card(
        ticker=selected_ticker,
        sector=SECTOR_MAP.get(selected_ticker, "NSE Equity"),
        latest_price=prof.latest_price,
        return_1y=prof.return_1y,
        cagr_full=prof.cagr_full,
        trend_signal=prof.trend_signal,
        fractal_regime=prof.hurst.regime_label,
        low_52w=low_52w,
        high_52w=high_52w,
    )

    vol_status = "elevated above" if prof.garch.current_volatility > prof.garch.long_run_volatility else "calmer than"
    z_desc = "stretched above" if prof.ou.current_zscore > 0.75 else ("discounted below" if prof.ou.current_zscore < -0.75 else "near")
    render_insight_callout(
        title=f"Plain-English Stock Diagnosis — {selected_ticker.replace('.NS', '')}",
        body=(
            f"{selected_ticker.replace('.NS', '')} is currently in a {prof.trend_signal} with a Kalman-smoothed annualized drift of "
            f"{prof.kalman.current_annualized_drift:+.1%}/yr and trades {z_desc} its 7-year log-linear trend (Z = {prof.ou.current_zscore:+.2f}). "
            f"Its Hurst Exponent ({prof.hurst.hurst_exponent:.3f}) classifies it as {prof.hurst.regime_label}. "
            f"GARCH(1,1) conditional volatility ({prof.garch.current_volatility:.1%}) is {vol_status} its long-run equilibrium ({prof.garch.long_run_volatility:.1%}), "
            f"with a {float(prof.regimes.stress_probability.iloc[-1]):.0%} probability of currently being in a high-volatility stress regime."
        ),
        tone="mint" if "Up" in prof.trend_signal or "Bullish" in prof.trend_signal else "amber",
    )

    render_kpi_grid(
        [
            KPICardData(
                label="Hurst Exponent (H)",
                value=_format_num(prof.hurst.hurst_exponent, 3),
                delta=f"VR(21D) {prof.hurst.variance_ratio_21d:.2f}",
                delta_tone="pos" if prof.hurst.hurst_exponent >= 0.55 else "neutral",
                subtitle=">0.55 trending, ~0.50 random walk, <0.45 mean-reverting.",
            ),
            KPICardData(
                label="GARCH(1,1) Volatility",
                value=_format_pct(prof.garch.current_volatility),
                delta=f"LR {_format_pct(prof.garch.long_run_volatility)}",
                delta_tone="neg" if prof.garch.current_volatility > prof.garch.long_run_volatility else "pos",
                subtitle=f"Persistence α+β = {prof.garch.persistence:.3f} (volatility clustering strength).",
            ),
            KPICardData(
                label="Kalman Trend Drift",
                value=_format_pct(prof.kalman.current_annualized_drift, signed=True),
                delta=f"Z {prof.ou.current_zscore:+.2f}",
                delta_tone="pos" if prof.kalman.current_annualized_drift >= 0.0 else "neg",
                subtitle="Noise-filtered instantaneous yearly growth rate.",
            ),
            KPICardData(
                label="OU Reversion Half-Life",
                value=f"{_format_num(prof.ou.half_life_days, 1)}d" if prof.ou.half_life_days else "N/A",
                delta=f"Kurt {prof.excess_kurtosis:+.1f}",
                delta_tone="neutral",
                subtitle="Average trading days for price deviations from trend to halve.",
            ),
            KPICardData(
                label="EM Stress Probability",
                value=_format_pct(float(prof.regimes.stress_probability.iloc[-1])),
                delta=f"Hist {_format_pct(prof.regimes.stress_fraction)}",
                delta_tone="neg" if float(prof.regimes.stress_probability.iloc[-1]) >= 0.5 else "pos",
                subtitle="Likelihood of currently sitting in the high-volatility crash regime.",
            ),
        ]
    )

    price_fig = go.Figure()
    price_fig.add_trace(
        go.Scatter(
            x=price_series.index,
            y=price_series.values,
            mode="lines",
            name=f"{selected_ticker.replace('.NS', '')} Price (₹)",
            line={"color": get_active_palette().text, "width": 1.8},
        )
    )
    price_fig.add_trace(
        go.Scatter(
            x=prof.kalman.filtered_price.index,
            y=prof.kalman.filtered_price.values,
            mode="lines",
            name="Kalman Denoised Trend",
            line={"color": GROWW_MINT, "width": 2.6},
        )
    )
    price_fig.add_trace(
        go.Scatter(
            x=sma50_series.index,
            y=sma50_series.values,
            mode="lines",
            name="50-Day SMA",
            line={"color": GROWW_INDIGO, "width": 1.4, "dash": "dot"},
        )
    )
    price_fig.add_trace(
        go.Scatter(
            x=sma200_series.index,
            y=sma200_series.values,
            mode="lines",
            name="200-Day SMA",
            line={"color": GROWW_AMBER, "width": 1.6, "dash": "dash"},
        )
    )
    stress_mask = prof.regimes.stress_probability >= 0.65
    in_stress = False
    band_start = None
    for dt, is_high in stress_mask.items():
        if bool(is_high) and not in_stress:
            in_stress = True
            band_start = dt
        elif not bool(is_high) and in_stress:
            in_stress = False
            price_fig.add_vrect(
                x0=pd.Timestamp(band_start).strftime("%Y-%m-%d"),
                x1=pd.Timestamp(dt).strftime("%Y-%m-%d"),
                fillcolor=GROWW_CORAL,
                opacity=0.14,
                line_width=0,
            )
    if in_stress and band_start is not None:
        price_fig.add_vrect(
            x0=pd.Timestamp(band_start).strftime("%Y-%m-%d"),
            x1=pd.Timestamp(stress_mask.index[-1]).strftime("%Y-%m-%d"),
            fillcolor=GROWW_CORAL,
            opacity=0.14,
            line_width=0,
        )

    apply_groww_plotly_theme(
        price_fig,
        title=f"{selected_ticker.replace('.NS', '')} — 7Y Price, Kalman Trend & Stress Regimes",
        xaxis_title="Date",
        yaxis_title="Adjusted Price (₹)",
        height=460,
        show_range_selector=True,
    )
    st.plotly_chart(price_fig, width="stretch", theme=None)

    g_col, f_col = st.columns(2)
    with g_col:
        garch_fig = go.Figure()
        garch_fig.add_trace(
            go.Scatter(
                x=prof.garch.conditional_volatility.index,
                y=prof.garch.conditional_volatility.values * 100.0,
                mode="lines",
                fill="tozeroy",
                fillcolor="rgba(167, 139, 250, 0.14)",
                name="GARCH(1,1) Vol (%)",
                line={"color": GROWW_PURPLE, "width": 2.0},
            )
        )
        garch_fig.add_hline(
            y=prof.garch.long_run_volatility * 100.0,
            line_dash="dash",
            line_color=GROWW_AMBER,
            annotation_text=f"Long-Run Equilibrium: {prof.garch.long_run_volatility:.1%}",
        )
        apply_groww_plotly_theme(
            garch_fig,
            title=f"GARCH(1,1) Volatility (α={prof.garch.alpha:.2f}, β={prof.garch.beta:.2f})",
            xaxis_title="Date",
            yaxis_title="Annualized Volatility (%)",
            height=350,
            show_range_selector=True,
        )
        st.plotly_chart(garch_fig, width="stretch", theme=None)

    with f_col:
        fcast_fig = go.Figure()
        fcast_fig.add_trace(
            go.Scatter(
                x=list(prof.garch.forecast_volatility.index),
                y=prof.garch.forecast_volatility.values * 100.0,
                mode="lines+markers",
                name="21-Day GARCH Forecast (%)",
                line={"color": GROWW_MINT, "width": 2.5},
            )
        )
        fcast_fig.add_hline(
            y=prof.garch.long_run_volatility * 100.0,
            line_dash="dash",
            line_color=GROWW_AMBER,
            annotation_text="Mean-Reversion Target",
        )
        apply_groww_plotly_theme(
            fcast_fig,
            title="21-Day GARCH Volatility Forecast (%)",
            xaxis_title="Trading Days Ahead",
            yaxis_title="Forecast Volatility (%)",
            height=350,
        )
        st.plotly_chart(fcast_fig, width="stretch", theme=None)

    d_col, r_col = st.columns(2)
    with d_col:
        drift_fig = go.Figure()
        drift_fig.add_trace(
            go.Scatter(
                x=prof.kalman.annualized_drift.index,
                y=prof.kalman.annualized_drift.values * 100.0,
                mode="lines",
                fill="tozeroy",
                fillcolor="rgba(0, 208, 156, 0.12)",
                name="Kalman Instantaneous Drift (%)",
                line={"color": GROWW_MINT, "width": 2.0},
            )
        )
        drift_fig.add_hline(y=0.0, line_dash="dash", line_color="#64748B")
        apply_groww_plotly_theme(
            drift_fig,
            title="Kalman Time-Varying Annual Drift (%)",
            xaxis_title="Date",
            yaxis_title="Instantaneous Drift (%)",
            height=340,
        )
        st.plotly_chart(drift_fig, width="stretch", theme=None)

    with r_col:
        log_lags = np.log(prof.hurst.lags)
        log_rs = np.log(prof.hurst.rs_values)
        fit_line = prof.hurst.hurst_exponent * log_lags + (np.mean(log_rs) - prof.hurst.hurst_exponent * np.mean(log_lags))
        rw_line = 0.50 * log_lags + (np.mean(log_rs) - 0.50 * np.mean(log_lags))
        hurst_fig = go.Figure()
        hurst_fig.add_trace(
            go.Scatter(
                x=log_lags,
                y=log_rs,
                mode="markers",
                name="Empirical log(R/S)",
                marker={"size": 9, "color": GROWW_SKY},
            )
        )
        hurst_fig.add_trace(
            go.Scatter(
                x=log_lags,
                y=fit_line,
                mode="lines",
                name=f"Fitted Slope H = {prof.hurst.hurst_exponent:.3f} (R²={prof.hurst.r_squared:.3f})",
                line={"color": GROWW_MINT, "width": 2.5},
            )
        )
        hurst_fig.add_trace(
            go.Scatter(
                x=log_lags,
                y=rw_line,
                mode="lines",
                name="Random Walk (H = 0.50)",
                line={"color": GROWW_AMBER, "dash": "dash"},
            )
        )
        apply_groww_plotly_theme(
            hurst_fig,
            title=f"Rescaled Range (R/S) | VR(5D)={prof.hurst.variance_ratio_5d:.2f}",
            xaxis_title="log(Lag Window)",
            yaxis_title="log(R/S Statistic)",
            height=340,
        )
        hurst_fig.update_layout(hovermode="closest")
        st.plotly_chart(hurst_fig, width="stretch", theme=None)

    stats_df = pd.DataFrame(
        [
            {"Historical & Mathematical Metric": "Trailing 1M / 3M / 6M Return", "Value": f"{_format_pct(prof.return_1m, True)}  /  {_format_pct(prof.return_3m, True)}  /  {_format_pct(prof.return_6m, True)}"},
            {"Historical & Mathematical Metric": "1Y Return / 3Y CAGR / Full 7Y CAGR", "Value": f"{_format_pct(prof.return_1y, True)}  /  {_format_pct(prof.cagr_3y, True)}  /  {_format_pct(prof.cagr_full, True)}"},
            {"Historical & Mathematical Metric": "Distance from 52-Week High", "Value": _format_pct(prof.distance_from_52w_high, True)},
            {"Historical & Mathematical Metric": "Distribution Skewness & Excess Kurtosis", "Value": f"Skew {prof.skewness:+.3f}  |  Kurtosis {prof.excess_kurtosis:+.2f}  (Jarque-Bera p = {prof.jarque_bera_pvalue:.4g})"},
            {"Historical & Mathematical Metric": "Ornstein-Uhlenbeck Mean-Reversion Speed (θ) & Half-Life", "Value": f"θ = {prof.ou.theta:.4f}  |  Half-Life = {_format_num(prof.ou.half_life_days, 1)} trading days"},
            {"Historical & Mathematical Metric": "EM Calm Regime Vol vs. Stress Regime Vol", "Value": f"{_format_pct(prof.regimes.calm_annualized_vol)}  vs.  {_format_pct(prof.regimes.stress_annualized_vol)}"},
            {"Historical & Mathematical Metric": "Regime Stickiness P(Calm→Calm) / P(Stress→Stress)", "Value": f"{prof.regimes.transition_matrix[0, 0]:.1%}  /  {prof.regimes.transition_matrix[1, 1]:.1%}"},
        ]
    )
    st.dataframe(stats_df, width="stretch", hide_index=True)

    render_glossary_expander(
        "Plain-English Guide — Understanding These Stochastic Stock Models",
        [
            ("GARCH(1,1) Volatility", "Captures 'volatility clustering' — calm markets tend to stay calm and choppy markets stay choppy before slowly mean-reverting to long-run volatility."),
            ("Hurst Exponent (H)", "A fractal score from 0 to 1. Above 0.55 means trends tend to persist (momentum works); below 0.45 means sharp moves snap back (mean-reversion works)."),
            ("Kalman Filter", "Originally built for spacecraft navigation; here it separates true underlying price trend from daily market noise without lagging as much as a 200-day moving average."),
            ("Ornstein-Uhlenbeck Half-Life", "Measures how many trading days it typically takes for a stretched stock to revert halfway back to its long-term trend line."),
            ("EM Volatility Regimes", "Automatically detects quiet bull periods vs. turbulent panic episodes (coral shaded zones on the price chart) and computes how sticky each regime is."),
        ],
    )


def _render_factor_ic_tab(
    stock_prices: pd.DataFrame,
    fundamentals: pd.DataFrame,
) -> None:
    render_insight_callout(
        title="How Quants Prove a Factor Actually Predicts Returns (Rank IC & ICIR)",
        body=(
            "Information Coefficient (Rank IC) measures the Spearman rank correlation between a factor's stock ranking today and actual future returns over the next 1 month (21D) or 1 quarter (63D). "
            "An average Rank IC above +0.03 with a steady upward cumulative line indicates genuine cross-sectional predictive power."
        ),
        tone="indigo",
    )
    fwd_horizon = st.radio(
        "Forward Prediction Horizon",
        options=[21, 63],
        format_func=lambda d: "1-Month Ahead (21 Trading Days)" if d == 21 else "1-Quarter Ahead (63 Trading Days)",
        horizontal=True,
        index=1,
    )
    if stock_prices.shape[0] <= 252 + int(fwd_horizon) + 2:
        st.info("Widen the historical window in the sidebar to compute forward Rank IC.")
        return
    ic_report = compute_factor_ic_report(
        prices=stock_prices,
        fundamentals=fundamentals if not fundamentals.empty else None,
        forward_days=int(fwd_horizon),
        step_days=21,
        lookback_days=252,
    )
    st.dataframe(
        _safe_style_table(
            ic_report.summary,
            {
                "Mean Rank IC": "{:+.3f}",
                "IC Std": "{:.3f}",
                "ICIR": "{:+.2f}",
                "Positive IC %": "{:.1%}",
            },
        ),
        width="stretch",
        hide_index=True,
    )

    c_left, c_right = st.columns([1, 1.4])
    with c_left:
        ic_bar = px.bar(
            ic_report.summary,
            x="Factor",
            y="ICIR",
            color="Mean Rank IC",
            color_continuous_scale=[[0.0, "#EB5B3C"], [0.5, "#3A424E"], [1.0, "#00D09C"]],
            color_continuous_midpoint=0.0,
        )
        apply_groww_plotly_theme(
            ic_bar,
            title=f"Factor Consistency (ICIR — {fwd_horizon}D Horizon)",
            xaxis_title="Factor Signal",
            yaxis_title="ICIR (Mean IC / Std IC)",
            height=380,
        )
        st.plotly_chart(ic_bar, width="stretch", theme=None)

    with c_right:
        if not ic_report.ic_timeseries.empty:
            cum_ic = ic_report.ic_timeseries.fillna(0.0).cumsum()
            cum_fig = go.Figure()
            for col in cum_ic.columns:
                c_line: dict[str, object] = {"width": 3.0 if col == "composite" else 1.8}
                if col == "composite":
                    c_line["color"] = GROWW_MINT
                cum_fig.add_trace(
                    go.Scatter(
                        x=cum_ic.index,
                        y=cum_ic[col],
                        mode="lines",
                        name=col.replace("_", " ").title(),
                        line=c_line,
                    )
                )
            apply_groww_plotly_theme(
                cum_fig,
                title=f"Cumulative Rank IC Trajectory ({fwd_horizon}D Forward Returns)",
                xaxis_title="Signal Date",
                yaxis_title="Cumulative Spearman IC",
                height=380,
            )
            st.plotly_chart(cum_fig, width="stretch", theme=None)


def _render_attribution_and_blotter_tab(
    stock_prices: pd.DataFrame,
    benchmark_prices: pd.Series,
    optimized_weights: dict[str, pd.Series],
    primary_backtest,
    risk_free_rate: float,
    cost_model: IndianTransactionCostModel,
) -> None:
    portfolio_options: dict[str, pd.Series] = {
        "Latest Factor Strategy Holdings": primary_backtest.weights_history.iloc[-1],
        **optimized_weights,
    }
    top_l, top_m, top_r = st.columns([1.4, 1.0, 1.0])
    chosen_model = top_l.selectbox(
        "Select Portfolio Model for Attribution & ₹ Order Execution",
        options=list(portfolio_options.keys()),
        index=0,
    )
    attr_horizon = top_m.selectbox(
        "Brinson Attribution Window",
        options=[63, 126, 252, 756],
        format_func=lambda d: {63: "3 Months (63D)", 126: "6 Months (126D)", 252: "1 Year (252D)", 756: "3 Years (756D)"}[d],
        index=2,
    )
    capital_inr = top_r.number_input(
        "Capital to Deploy (₹)",
        min_value=50_000.0,
        max_value=100_000_000.0,
        value=1_000_000.0,
        step=50_000.0,
    )

    chosen_weights = portfolio_options[chosen_model].reindex(stock_prices.columns).fillna(0.0)
    asset_returns = stock_prices.pct_change(fill_method=None).dropna(how="any")
    if chosen_model == "Latest Factor Strategy Holdings":
        model_returns = primary_backtest.net_returns
    else:
        w_norm = chosen_weights / max(float(chosen_weights.sum()), 1e-12)
        model_returns = pd.Series(
            asset_returns.to_numpy(dtype=float) @ w_norm.reindex(asset_returns.columns).fillna(0.0).to_numpy(dtype=float),
            index=asset_returns.index,
            name=chosen_model,
        )

    bench_ret = benchmark_prices.pct_change(fill_method=None).dropna() if not benchmark_prices.empty else pd.Series(dtype=float)
    if not bench_ret.empty:
        hac = compute_newey_west_alpha_test(model_returns, bench_ret, risk_free_rate=risk_free_rate)
        sig_text = (
            "statistically significant at the 95% confidence level (p < 0.05)"
            if hac.is_significant_95
            else (
                "marginally significant at the 90% confidence level (p < 0.10)"
                if hac.is_significant_90
                else "not yet statistically distinguishable from market noise at 90% confidence"
            )
        )
        render_insight_callout(
            title=f"Statistical Alpha Audit (Newey-West HAC Test) — {chosen_model}",
            body=(
                f"Against Nifty 50 over {hac.observations:,} trading days, {chosen_model} generated an annualized CAPM Alpha of "
                f"{hac.annualized_alpha:+.2%} with a Newey-West HAC t-statistic of {hac.hac_t_stat:+.2f} (p = {hac.p_value:.4f}, {hac.hac_lags} Bartlett lags). "
                f"This excess return is {sig_text}, while market Beta explains {hac.r_squared:.1%} of daily return variance."
            ),
            tone="mint" if hac.is_significant_95 else ("amber" if hac.is_significant_90 else "indigo"),
        )
        render_kpi_grid(
            [
                KPICardData(
                    label="Annualized CAPM Alpha",
                    value=_format_pct(hac.annualized_alpha, signed=True),
                    delta="95% Sig" if hac.is_significant_95 else ("90% Sig" if hac.is_significant_90 else "Not Sig"),
                    delta_tone="pos" if hac.is_significant_95 else "neutral",
                    subtitle="Risk-adjusted annual excess return unexplained by Nifty 50 Beta.",
                ),
                KPICardData(
                    label="Newey-West HAC t-Stat",
                    value=f"{hac.hac_t_stat:+.2f}",
                    delta=f"p = {hac.p_value:.4f}",
                    delta_tone="pos" if hac.hac_t_stat >= 1.96 else "neutral",
                    subtitle="Autocorrelation- & heteroskedasticity-robust statistical significance.",
                ),
                KPICardData(
                    label="Market Beta & R²",
                    value=_format_num(hac.beta),
                    delta=f"R² {hac.r_squared:.1%}",
                    delta_tone="neutral",
                    subtitle="Sensitivity to Nifty 50 and fraction of variance explained by market.",
                ),
            ]
        )

    render_section_header(
        "Brinson-Hood-Beebower (BHB) Sector Performance Attribution",
        "Decomposes active return versus the Equal-Weight NSE Universe into Sector Allocation (sector timing), Stock Selection (stock picking), and Interaction.",
    )
    bhb = compute_brinson_attribution(
        prices=stock_prices,
        portfolio_weights=chosen_weights,
        lookback_days=int(attr_horizon),
    )
    render_kpi_grid(
        [
            KPICardData(
                label="Total Active Return",
                value=_format_pct(bhb.total_active_return, signed=True),
                delta=f"Port {_format_pct(bhb.portfolio_return, True)}",
                delta_tone="pos" if bhb.total_active_return >= 0.0 else "neg",
                subtitle=f"Portfolio minus Equal-Weight NSE Universe ({_format_pct(bhb.benchmark_return, True)}).",
            ),
            KPICardData(
                label="Sector Allocation Effect",
                value=_format_pct(bhb.total_allocation_effect, signed=True),
                delta_tone="pos" if bhb.total_allocation_effect >= 0.0 else "neg",
                subtitle="Value added by overweighting stronger Indian sectors.",
            ),
            KPICardData(
                label="Stock Selection Effect",
                value=_format_pct(bhb.total_selection_effect, signed=True),
                delta_tone="pos" if bhb.total_selection_effect >= 0.0 else "neg",
                subtitle="Value added by picking winners within each sector.",
            ),
            KPICardData(
                label="Interaction & Audit Check",
                value=_format_pct(bhb.total_interaction_effect, signed=True),
                delta=f"Err {bhb.reconciliation_error:.1e}",
                delta_tone="pos" if bhb.reconciliation_error < 1e-9 else "neg",
                subtitle="Exact accounting identity: Allocation + Selection + Interaction = Active Return.",
            ),
        ]
    )

    bhb_plot = bhb.sector_table[["Sector", "Allocation Effect", "Selection Effect", "Interaction Effect"]].copy()
    for col in ("Allocation Effect", "Selection Effect", "Interaction Effect"):
        bhb_plot[col] *= 100.0
    bhb_melted = bhb_plot.melt(id_vars="Sector", var_name="Attribution", value_name="Contribution (%)")
    bhb_fig = px.bar(
        bhb_melted,
        x="Sector",
        y="Contribution (%)",
        color="Attribution",
        barmode="relative",
        color_discrete_sequence=[GROWW_INDIGO, GROWW_MINT, GROWW_AMBER],
    )
    apply_groww_plotly_theme(
        bhb_fig,
        title="Brinson Sector Attribution Breakdown (%)",
        xaxis_title="NSE Sector",
        yaxis_title="Active Return Contribution (%)",
        height=390,
    )
    st.plotly_chart(bhb_fig, width="stretch", theme=None)

    st.dataframe(
        _safe_style_table(
            bhb.sector_table,
            {
                "Portfolio Weight": "{:.1%}",
                "Benchmark Weight": "{:.1%}",
                "Active Weight": "{:+.1%}",
                "Portfolio Sector Return": "{:+.2%}",
                "Benchmark Sector Return": "{:+.2%}",
                "Allocation Effect": "{:+.2%}",
                "Selection Effect": "{:+.2%}",
                "Interaction Effect": "{:+.2%}",
                "Total Active Effect": "{:+.2%}",
            },
        ),
        width="stretch",
        hide_index=True,
    )

    st.divider()
    render_section_header(
        f"Groww-Style ₹ Capital Allocator & NSE Order Blotter ({chosen_model})",
        "Converts abstract portfolio weights into exact integer NSE share quantities, residual cash buffer, and statutory Indian brokerage/STT/stamp duty in ₹.",
    )
    latest_prices = stock_prices.ffill().iloc[-1]
    blotter = generate_inr_trade_blotter(
        latest_prices=latest_prices,
        target_weights=chosen_weights,
        total_capital=float(capital_inr),
        cost_model=cost_model,
    )
    render_kpi_grid(
        [
            KPICardData(
                label="Capital Deployed",
                value=f"₹{blotter.invested_capital:,.0f}",
                delta=f"{blotter.deployment_ratio * 100.0:.1f}% Invested",
                delta_tone="pos",
                subtitle=f"Across {blotter.active_positions} active NSE equity positions.",
            ),
            KPICardData(
                label="Uninvested Cash Buffer",
                value=f"₹{blotter.residual_cash:,.0f}",
                delta_tone="neutral",
                subtitle="Leftover cash after whole-share NSE lot rounding.",
            ),
            KPICardData(
                label="Est. Total Entry Cost",
                value=f"₹{blotter.estimated_total_costs:,.0f}",
                delta=f"{(blotter.estimated_total_costs / max(blotter.invested_capital, 1.0)) * 10000.0:.1f} bps",
                delta_tone="neg",
                subtitle=f"STT ₹{blotter.estimated_stt:,.0f} · Brok ₹{blotter.estimated_brokerage:,.0f} · Slip ₹{blotter.estimated_slippage:,.0f}",
            ),
        ]
    )
    if not blotter.orders_table.empty:
        st.dataframe(
            _safe_style_table(
                blotter.orders_table,
                {
                    "LTP (₹)": "₹{:,.2f}",
                    "Target Weight": "{:.2%}",
                    "Qty (Shares)": "{:,.0f}",
                    "Order Value (₹)": "₹{:,.2f}",
                    "Actual Weight": "{:.2%}",
                    "Weight Drift": "{:+.2%}",
                    "Est. Taxes & Slippage (₹)": "₹{:,.2f}",
                },
            ),
            width="stretch",
            hide_index=True,
        )
        st.download_button(
            label=f"Export NSE Order Blotter — ₹{capital_inr:,.0f} (CSV)",
            data=blotter.orders_table.to_csv(index=False).encode("utf-8"),
            file_name=f"nse_order_blotter_{int(capital_inr)}.csv",
            mime="text/csv",
        )

    render_section_header(
        "Turnover-Penalized Rebalance Optimizer & Indian Capital Gains Tax Estimator",
        "Enter your existing NSE holdings and new cash to compute BUY/SELL delta tickets, L1 turnover suppression, and Indian STCG (20%) vs. LTCG (12.5% above ₹1.25L exemption) tax drag.",
    )
    sample_tickers = list(stock_prices.columns[:5])
    default_holdings_df = pd.DataFrame(
        [
            {
                "Ticker": t,
                "Current Qty": 80,
                "Avg Buy Price (₹)": round(float(latest_prices[t]) * (0.78 if idx % 2 == 0 else 0.88), 2),
                "Holding Days": 420 if idx % 2 == 0 else 180,
            }
            for idx, t in enumerate(sample_tickers)
        ]
    )
    edited_holdings = st.data_editor(
        default_holdings_df,
        num_rows="dynamic",
        width="stretch",
        key="tax_rebalance_editor",
    )
    rb_c1, rb_c2 = st.columns(2)
    cash_add = rb_c1.number_input("Additional Cash Infusion (₹)", min_value=0.0, max_value=50_000_000.0, value=200_000.0, step=25_000.0)
    to_lambda = rb_c2.slider("L1 Turnover Penalty (λ) to Curb Micro-Churn", min_value=0.0, max_value=0.15, value=0.02, step=0.005)

    holdings_list: list[HoldingPosition] = []
    curr_w_map: dict[str, float] = {}
    for row in edited_holdings.itertuples(index=False):
        try:
            t_sym = normalize_ticker(str(row[0]))
            qty_val = int(row[1])
            avg_p = float(row[2])
            h_days = int(row[3])
            if qty_val > 0 and t_sym in latest_prices.index:
                holdings_list.append(HoldingPosition(ticker=t_sym, quantity=qty_val, avg_buy_price=avg_p, holding_days=h_days))
                curr_w_map[t_sym] = qty_val * float(latest_prices[t_sym])
        except Exception:
            continue

    curr_w_series = pd.Series(curr_w_map, dtype=float).reindex(stock_prices.columns).fillna(0.0)
    if float(curr_w_series.sum()) > 0.0 and to_lambda > 0.0:
        tp_res = optimize_turnover_penalized_portfolio(
            returns=asset_returns,
            current_weights=curr_w_series / float(curr_w_series.sum()),
            turnover_penalty=float(to_lambda),
            risk_free_rate=risk_free_rate,
            max_weight=max(0.15, 1.0 / max(asset_returns.shape[1], 1) + 0.01),
        )
        rebal_target_w = tp_res.portfolio.weights
    else:
        rebal_target_w = chosen_weights

    tax_plan = compute_tax_aware_rebalance_plan(
        latest_prices=latest_prices,
        current_holdings=holdings_list,
        target_weights=rebal_target_w,
        cash_infusion=float(cash_add),
        cost_model=cost_model,
    )
    render_kpi_grid(
        [
            KPICardData(
                label="Total Portfolio Value",
                value=f"₹{tax_plan.total_portfolio_value:,.0f}",
                delta=f"Turnover {tax_plan.one_way_turnover * 100.0:.1f}%",
                delta_tone="neutral",
                subtitle=f"Existing ₹{tax_plan.current_equity_value:,.0f} + Cash ₹{tax_plan.cash_infusion:,.0f}.",
            ),
            KPICardData(
                label="Est. Indian Cap-Gains Tax",
                value=f"₹{tax_plan.estimated_total_tax:,.0f}",
                delta=f"STCG ₹{tax_plan.estimated_stcg_tax:,.0f} · LTCG ₹{tax_plan.estimated_ltcg_tax:,.0f}",
                delta_tone="neg" if tax_plan.estimated_total_tax > 0.0 else "pos",
                subtitle="Applies 20% STCG (<365d) and 12.5% LTCG above ₹1.25L exemption.",
            ),
            KPICardData(
                label="Rebalance Tx Costs",
                value=f"₹{tax_plan.estimated_transaction_costs:,.0f}",
                delta=f"Buys ₹{tax_plan.total_buy_value:,.0f}",
                delta_tone="neutral",
                subtitle=f"Sells ₹{tax_plan.total_sell_value:,.0f} · Post-Rebalance Cash ₹{tax_plan.post_rebalance_cash:,.0f}.",
            ),
        ]
    )
    if not tax_plan.delta_orders.empty:
        active_delta = tax_plan.delta_orders[tax_plan.delta_orders["Action"] != "HOLD"]
        if not active_delta.empty:
            st.dataframe(
                _safe_style_table(
                    active_delta,
                    {
                        "LTP (₹)": "₹{:,.2f}",
                        "Current Qty": "{:,.0f}",
                        "Target Qty": "{:,.0f}",
                        "Delta Qty": "{:+,.0f}",
                        "Trade Value (₹)": "₹{:+,.2f}",
                        "Realized P&L (₹)": "₹{:+,.2f}",
                        "Est. Fees (₹)": "₹{:,.2f}",
                        "Target Weight": "{:.2%}",
                    },
                ),
                width="stretch",
                hide_index=True,
            )
            st.download_button(
                label="Export Tax-Aware Rebalance Delta Tickets (CSV)",
                data=active_delta.to_csv(index=False).encode("utf-8"),
                file_name="nse_tax_aware_rebalance_orders.csv",
                mime="text/csv",
            )

    render_glossary_expander(
        "Plain-English Guide — Brinson Attribution & Newey-West HAC Alpha",
        [
            ("Brinson-Hood-Beebower Attribution", "The global institutional standard (CFA Level 3) for proving whether a fund manager earned excess returns by picking the right sectors (Allocation) or picking better stocks within each sector (Selection)."),
            ("Newey-West HAC t-Statistic", "Tests whether positive CAPM Alpha is real skill or statistical luck, adjusting standard errors for volatility clustering and serial correlation in daily stock returns. Above +1.96 means 95% statistical confidence."),
            ("Whole-Share ₹ Order Blotter", "Translates continuous optimizer weights into real executable integer NSE share quantities, showing exact residual cash and itemized Indian statutory transaction fees."),
        ],
    )


def _render_pairs_and_options_tab(
    stock_prices: pd.DataFrame,
    benchmark_prices: pd.Series,
    primary_backtest,
    risk_free_rate: float,
    cost_model: IndianTransactionCostModel,
) -> None:
    render_insight_callout(
        title="Statistical Arbitrage & Derivatives Hedging Lab",
        body=(
            "Section 1 scans intra-sector NSE pairs using Engle-Granger / ADF cointegration and backtests a causal Kalman-Filter dynamic hedge ratio strategy. "
            "Section 2 computes exact Black-Scholes-Merton Greeks and simulates Protective Put & Zero-Cost Collar crash protection over your equity strategy."
        ),
        tone="indigo",
    )

    render_section_header(
        "1. Intra-Sector Cointegration Scanner & Kalman Pairs Trading",
        "Tests whether two stocks in the same Indian sector share a stationary long-run equilibrium spread (ADF t-stat < -3.34 at 95% confidence).",
    )
    candidates = cached_cointegrated_pairs(stock_prices)
    if candidates:
        cand_df = pd.DataFrame(
            [
                {
                    "Stock Y": c.ticker_y.replace(".NS", ""),
                    "Stock X": c.ticker_x.replace(".NS", ""),
                    "Sector": c.sector,
                    "Correlation": c.correlation,
                    "OLS Hedge β": c.ols_hedge_ratio,
                    "ADF t-Stat": c.adf_statistic,
                    "Approx p-Val": c.approx_p_value,
                    "Cointegrated (95%)": "Yes" if c.is_cointegrated_5pct else "No",
                    "Half-Life (Days)": c.spread_half_life_days,
                    "Current Z": c.current_zscore,
                }
                for c in candidates[:12]
            ]
        )
        st.dataframe(
            _safe_style_table(
                cand_df,
                {
                    "Correlation": "{:.2f}",
                    "OLS Hedge β": "{:.2f}",
                    "ADF t-Stat": "{:.2f}",
                    "Approx p-Val": "{:.3f}",
                    "Half-Life (Days)": "{:.1f}",
                    "Current Z": "{:+.2f}",
                },
            ),
            width="stretch",
            hide_index=True,
        )

        p1, p2, p3 = st.columns([1.6, 1.0, 1.0])
        pair_labels = [f"{c.ticker_y.replace('.NS', '')} / {c.ticker_x.replace('.NS', '')} ({c.sector} · ADF {c.adf_statistic:.2f})" for c in candidates[:12]]
        selected_idx = p1.selectbox("Select Pair to Backtest with Kalman Filter", options=list(range(len(pair_labels))), format_func=lambda i: pair_labels[i])
        entry_z = p2.slider("Entry Z-Score Threshold", min_value=1.2, max_value=3.0, value=2.0, step=0.1)
        exit_z = p3.slider("Exit Z-Score Threshold", min_value=0.1, max_value=1.2, value=0.5, step=0.1)

        chosen_pair = candidates[selected_idx]
        pair_bt = backtest_kalman_pair(
            price_y=stock_prices[chosen_pair.ticker_y],
            price_x=stock_prices[chosen_pair.ticker_x],
            ticker_y=chosen_pair.ticker_y,
            ticker_x=chosen_pair.ticker_x,
            entry_z=float(entry_z),
            exit_z=float(exit_z),
            risk_free_rate=risk_free_rate,
            cost_model=cost_model,
        )

        render_kpi_grid(
            [
                KPICardData(
                    label="Market-Neutral CAGR",
                    value=_format_pct(pair_bt.summary.cagr, signed=True),
                    delta=f"{pair_bt.n_trades} Trades",
                    delta_tone="pos" if pair_bt.summary.cagr >= 0.0 else "neg",
                    subtitle="Net of Indian transaction costs using strictly lagged z-scores.",
                ),
                KPICardData(
                    label="Pair Volatility & Max DD",
                    value=_format_pct(pair_bt.summary.annualized_volatility),
                    delta=f"DD {_format_pct(pair_bt.summary.max_drawdown)}",
                    delta_tone="neutral",
                    subtitle="Dollar-neutral long/short spread volatility.",
                ),
                KPICardData(
                    label="Latest Kalman Hedge β",
                    value=_format_num(float(pair_bt.hedge_ratio_series.iloc[-1])),
                    delta=f"Z {float(pair_bt.zscore_series.iloc[-1]):+.2f}",
                    delta_tone="neutral",
                    subtitle="Adaptive Kalman hedge ratio tracking structural drift.",
                ),
            ]
        )

        pl, pr = st.columns(2)
        with pl:
            z_fig = go.Figure()
            z_fig.add_trace(
                go.Scatter(
                    x=pair_bt.zscore_series.index,
                    y=pair_bt.zscore_series.values,
                    mode="lines",
                    name="Kalman Spread Z-Score",
                    line={"color": GROWW_SKY, "width": 1.8},
                )
            )
            z_fig.add_hline(y=float(entry_z), line_dash="dash", line_color=GROWW_CORAL)
            z_fig.add_hline(y=-float(entry_z), line_dash="dash", line_color=GROWW_MINT)
            z_fig.add_hline(y=0.0, line_dash="dot", line_color="#64748B")
            apply_groww_plotly_theme(
                z_fig,
                title=f"Spread Z-Score — {chosen_pair.ticker_y.replace('.NS', '')} vs {chosen_pair.ticker_x.replace('.NS', '')}",
                xaxis_title="Date",
                yaxis_title="Z-Score (σ)",
                height=340,
            )
            st.plotly_chart(z_fig, width="stretch", theme=None)

        with pr:
            peq_fig = go.Figure()
            peq_fig.add_trace(
                go.Scatter(
                    x=pair_bt.equity_curve.index,
                    y=pair_bt.equity_curve.values * 100.0,
                    mode="lines",
                    name="Kalman Pairs Equity (₹100)",
                    line={"color": GROWW_MINT, "width": 2.4},
                )
            )
            apply_groww_plotly_theme(
                peq_fig,
                title="Market-Neutral Pairs Wealth Curve (Net)",
                xaxis_title="Date",
                yaxis_title="Indexed Value (₹)",
                height=340,
            )
            st.plotly_chart(peq_fig, width="stretch", theme=None)
    else:
        st.info("Select at least two stocks from the same NSE sector to run intra-sector cointegration scanning.")

    st.divider()
    render_section_header(
        "2. Black-Scholes-Merton Greeks & Portfolio Options Tail-Hedge Overlay",
        "Simulates rolling monthly OTM Protective Puts and Zero-Cost Collars (long OTM put funded by selling an OTM call) using trailing volatility.",
    )
    o1, o2 = st.columns(2)
    put_otm = o1.slider("Protective Put Strike (% Out-of-the-Money)", min_value=2, max_value=10, value=5) / 100.0
    iv_mult = o2.slider("Implied Vol Premium over Realized Vol", min_value=1.00, max_value=1.35, value=1.10, step=0.05)

    hedge_res = simulate_options_hedge_overlay(
        portfolio_returns=primary_backtest.net_returns,
        put_otm_pct=float(put_otm),
        risk_free_rate=risk_free_rate,
        implied_vol_premium=float(iv_mult),
    )
    render_kpi_grid(
        [
            KPICardData(
                label="Unhedged Max DD / CAGR",
                value=_format_pct(hedge_res.unhedged_summary.max_drawdown),
                delta=f"CAGR {_format_pct(hedge_res.unhedged_summary.cagr)}",
                delta_tone="neg",
                subtitle="Raw portfolio drawdown with no derivatives protection.",
            ),
            KPICardData(
                label=f"{put_otm * 100.0:.0f}% OTM Put Hedge DD",
                value=_format_pct(hedge_res.protective_put_summary.max_drawdown),
                delta=f"Cost {hedge_res.average_monthly_put_cost * 100.0:.2f}%/mo",
                delta_tone="pos",
                subtitle=f"Put triggered in {hedge_res.put_payout_months} of {hedge_res.total_months} months.",
            ),
            KPICardData(
                label="Zero-Cost Collar Max DD",
                value=_format_pct(hedge_res.zero_cost_collar_summary.max_drawdown),
                delta=f"Cap +{hedge_res.average_collar_call_cap * 100.0:.1f}%/mo",
                delta_tone="pos",
                subtitle=f"Zero upfront premium; CAGR {_format_pct(hedge_res.zero_cost_collar_summary.cagr)}.",
            ),
        ]
    )

    hedge_fig = go.Figure()
    hedge_fig.add_trace(
        go.Scatter(
            x=hedge_res.unhedged_equity.index,
            y=hedge_res.unhedged_equity.values * 100.0,
            mode="lines",
            name="Unhedged Equity",
            line={"color": GROWW_AMBER, "width": 2.0, "dash": "dash"},
        )
    )
    hedge_fig.add_trace(
        go.Scatter(
            x=hedge_res.protective_put_equity.index,
            y=hedge_res.protective_put_equity.values * 100.0,
            mode="lines",
            name=f"Rolling {put_otm * 100.0:.0f}% OTM Protective Put",
            line={"color": GROWW_INDIGO, "width": 2.3},
        )
    )
    hedge_fig.add_trace(
        go.Scatter(
            x=hedge_res.zero_cost_collar_equity.index,
            y=hedge_res.zero_cost_collar_equity.values * 100.0,
            mode="lines",
            name="Zero-Cost Collar Overlay",
            line={"color": GROWW_MINT, "width": 2.6},
        )
    )
    apply_groww_plotly_theme(
        hedge_fig,
        title="Options Tail-Hedge Overlay — Unhedged vs. Protective Put vs. Zero-Cost Collar",
        xaxis_title="Date",
        yaxis_title="Indexed Value (₹)",
        height=390,
        show_range_selector=True,
    )
    st.plotly_chart(hedge_fig, width="stretch", theme=None)

    spot_ref = float(benchmark_prices.iloc[-1]) if not benchmark_prices.empty else 24000.0
    vol_ref = float(primary_backtest.net_returns.iloc[-63:].std(ddof=1) * np.sqrt(252.0) * iv_mult)
    chain_opt_type = st.radio("Option Chain Surface Type", options=["put", "call"], format_func=lambda s: f"European {s.title()}s", horizontal=True)
    chain_df = compute_option_chain_surface(spot=spot_ref, risk_free_rate=risk_free_rate, volatility=max(vol_ref, 0.10), option_type=chain_opt_type)
    st.dataframe(
        _safe_style_table(
            chain_df[chain_df["Expiry (Days)"].isin([7, 30, 90])],
            {
                "Strike (₹)": "₹{:,.0f}",
                "Premium (₹)": "₹{:,.2f}",
                "Premium (% Spot)": "{:.2%}",
                "Delta": "{:+.3f}",
                "Gamma": "{:.6f}",
                "Vega (1% Vol)": "₹{:,.2f}",
                "Theta (Daily ₹)": "₹{:,.2f}",
            },
        ),
        width="stretch",
        hide_index=True,
    )


def _render_style_and_kelly_tab(
    stock_prices: pd.DataFrame,
    benchmark_prices: pd.Series,
    fundamentals: pd.DataFrame,
    primary_backtest,
    max_weight: float,
    risk_free_rate: float,
) -> None:
    render_insight_callout(
        title="Multi-Factor Style Regression (Fama-French Style) & Fractional Kelly Sizing",
        body=(
            "Decomposes your strategy's returns across Market, Momentum, Low-Volatility, Value, and Quality factor premia with Newey-West HAC t-statistics and VIF diagnostics, "
            "then benchmarks Fractional Kelly optimal geometric wealth sizing against standard Markowitz."
        ),
        tone="mint",
    )

    if not benchmark_prices.empty and stock_prices.shape[0] > 300:
        factor_rets = cached_factor_returns(stock_prices, benchmark_prices, fundamentals, risk_free_rate)
        reg = run_multifactor_style_regression(
            portfolio_returns=primary_backtest.net_returns,
            factor_returns=factor_rets,
            risk_free_rate=risk_free_rate,
        )
        render_kpi_grid(
            [
                KPICardData(
                    label="Multi-Factor Alpha",
                    value=_format_pct(reg.annualized_alpha, signed=True),
                    delta=f"t = {reg.alpha_hac_t_stat:+.2f}",
                    delta_tone="pos" if reg.alpha_p_value < 0.05 else "neutral",
                    subtitle=f"Unexplained excess return after controlling for all 5 style factors (p={reg.alpha_p_value:.3f}).",
                ),
                KPICardData(
                    label="Model R² / Adj. R²",
                    value=_format_pct(reg.r_squared),
                    delta=f"Adj {_format_pct(reg.adjusted_r_squared)}",
                    delta_tone="neutral",
                    subtitle="Share of daily portfolio variance explained by style factors.",
                ),
                KPICardData(
                    label="Regression Sample",
                    value=f"{reg.observations:,}d",
                    subtitle="Overlapping daily observations with Bartlett-kernel HAC errors.",
                ),
            ]
        )

        st.dataframe(
            _safe_style_table(
                reg.factor_loadings,
                {
                    "Beta Exposure": "{:+.3f}",
                    "HAC t-Stat": "{:+.2f}",
                    "p-Value": "{:.4f}",
                    "VIF": "{:.2f}",
                },
            ),
            width="stretch",
            hide_index=True,
        )

        if not reg.rolling_betas.empty:
            rb_fig = go.Figure()
            for col in reg.rolling_betas.columns:
                rb_fig.add_trace(
                    go.Scatter(
                        x=reg.rolling_betas.index,
                        y=reg.rolling_betas[col].values,
                        mode="lines",
                        name=col,
                        line={"width": 2.2},
                    )
                )
            rb_fig.add_hline(y=0.0, line_dash="dot", line_color="#64748B")
            apply_groww_plotly_theme(
                rb_fig,
                title="Rolling 126-Day Multi-Factor Style Betas (Style Drift Monitor)",
                xaxis_title="Date",
                yaxis_title="Factor Beta",
                height=370,
            )
            st.plotly_chart(rb_fig, width="stretch", theme=None)

    st.divider()
    render_section_header(
        "Fractional Kelly Criterion Position Sizing",
        "Maximizes long-run compounded geometric wealth g(w) = r + w'(μ-r) - ½w'Σw while scaling leverage via Half-Kelly or Quarter-Kelly to curb drawdowns.",
    )
    kelly_frac = st.slider("Kelly Fraction Multiplier", min_value=0.10, max_value=1.00, value=0.50, step=0.05)
    asset_returns = stock_prices.pct_change(fill_method=None).dropna(how="any")
    kelly_res = compute_fractional_kelly_allocation(
        returns=asset_returns,
        kelly_fraction=float(kelly_frac),
        risk_free_rate=risk_free_rate,
        max_weight=max_weight,
    )
    render_kpi_grid(
        [
            KPICardData(
                label=f"Kelly ({kelly_frac:.2f}x) Geom. Growth",
                value=_format_pct(kelly_res.geometric_growth_rate),
                delta=f"Exp {_format_pct(kelly_res.expected_return)}",
                delta_tone="pos",
                subtitle="Compounded long-run growth rate after volatility drag.",
            ),
            KPICardData(
                label="Kelly Volatility & Sharpe",
                value=_format_pct(kelly_res.volatility),
                delta=f"Sharpe {_format_num(kelly_res.sharpe_ratio)}",
                delta_tone="pos" if kelly_res.sharpe_ratio >= 0.7 else "neutral",
                subtitle="Annualized volatility and risk-adjusted efficiency.",
            ),
            KPICardData(
                label="Equity Deployment",
                value=_format_pct(kelly_res.gross_leverage),
                delta=f"Cash {_format_pct(max(1.0 - kelly_res.gross_leverage, 0.0))}",
                delta_tone="neutral",
                subtitle="Residual cash automatically earns the India risk-free rate.",
            ),
        ]
    )
    kl, kr = st.columns([1.1, 1.3])
    with kl:
        st.dataframe(
            _safe_style_table(
                kelly_res.comparison_table,
                {
                    "Equity Exposure": "{:.1%}",
                    "Expected Return": "{:.2%}",
                    "Annual Volatility": "{:.2%}",
                    "Sharpe Ratio": "{:.2f}",
                    "Geometric Growth Rate": "{:.2%}",
                },
            ),
            width="stretch",
            hide_index=True,
        )
    with kr:
        kw = kelly_res.weights[kelly_res.weights > 1e-4].sort_values(ascending=True)
        k_fig = go.Figure(
            go.Bar(
                x=kw.values * 100.0,
                y=[t.replace(".NS", "") for t in kw.index],
                orientation="h",
                marker_color=GROWW_MINT,
            )
        )
        apply_groww_plotly_theme(
            k_fig,
            title=f"Fractional Kelly ({kelly_frac:.2f}x) Weights (%)",
            xaxis_title="Weight (%)",
            height=340,
        )
        k_fig.update_layout(hovermode="closest")
        st.plotly_chart(k_fig, width="stretch", theme=None)


def _render_audit_tab(
    stock_prices: pd.DataFrame,
    status_df: pd.DataFrame,
    cost_model: IndianTransactionCostModel,
) -> None:
    render_insight_callout(
        title="Survivorship Bias & Institutional Audit Disclosure",
        body=SURVIVORSHIP_BIAS_NOTICE,
        tone="amber",
    )
    audit = audit_price_series(stock_prices, jump_threshold=0.30)

    render_kpi_grid(
        [
            KPICardData(
                label="Tickers Audited",
                value=str(audit.total_tickers),
                subtitle="Active NSE equities verified for price continuity.",
            ),
            KPICardData(
                label="Trading Days Cached",
                value=f"{audit.total_trading_days:,}",
                subtitle="Split- and dividend-adjusted closes stored in SQLite.",
            ),
            KPICardData(
                label="Extreme Move Flags (>=30%)",
                value=str(len(audit.anomalies)),
                delta="Clean" if len(audit.anomalies) == 0 else "Review",
                delta_tone="pos" if len(audit.anomalies) == 0 else "neg",
                subtitle="Automated check for unadjusted splits or data spikes.",
            ),
            KPICardData(
                label="One-Way Indian Tx Cost",
                value=f"{cost_model.buy_cost_rate * 10000.0:.1f} / {cost_model.sell_cost_rate * 10000.0:.1f} bps",
                subtitle="Effective buy-leg / sell-leg cost in basis points.",
            ),
        ]
    )

    render_section_header(
        "Indian Delivery Equity Transaction Cost Schedule",
        "Exact statutory and market-impact fees deducted on every rebalance trade.",
    )
    cost_df = pd.DataFrame(
        [
            {"Cost Component": "Brokerage", "Buy Side (bps)": cost_model.brokerage_bps, "Sell Side (bps)": cost_model.brokerage_bps},
            {"Cost Component": "Securities Transaction Tax (STT — Delivery)", "Buy Side (bps)": cost_model.stt_bps, "Sell Side (bps)": cost_model.stt_bps},
            {"Cost Component": "NSE Exchange + SEBI + GST", "Buy Side (bps)": cost_model.exchange_sebi_gst_bps, "Sell Side (bps)": cost_model.exchange_sebi_gst_bps},
            {"Cost Component": "Stamp Duty (Buy Side Only)", "Buy Side (bps)": cost_model.stamp_duty_buy_bps, "Sell Side (bps)": 0.0},
            {"Cost Component": "Market Impact / Slippage", "Buy Side (bps)": cost_model.slippage_bps, "Sell Side (bps)": cost_model.slippage_bps},
            {
                "Cost Component": "Total Effective Cost",
                "Buy Side (bps)": cost_model.buy_cost_rate * 10000.0,
                "Sell Side (bps)": cost_model.sell_cost_rate * 10000.0,
            },
        ]
    )
    st.dataframe(cost_df, width="stretch", hide_index=True)

    if audit.anomalies:
        render_section_header(
            "Corporate Action / Extreme Return Flags",
            "Single-day price moves exceeding 30% flagged for manual review.",
        )
        anom_df = pd.DataFrame(
            [
                {
                    "Ticker": item.ticker,
                    "Date": item.event_date.strftime("%Y-%m-%d"),
                    "Daily Return": item.daily_return,
                    "Prev Close": item.previous_close,
                    "Close": item.close,
                    "Note": item.reason,
                }
                for item in audit.anomalies
            ]
        )
        st.dataframe(
            anom_df.style.format({"Daily Return": "{:+.2%}", "Prev Close": "{:.2f}", "Close": "{:.2f}"}),
            width="stretch",
            hide_index=True,
        )

    render_section_header(
        "SQLite Local Market Cache Coverage",
        "Ensures instant dashboard reloads and deterministic reproducible backtests.",
    )
    st.dataframe(status_df, width="stretch", hide_index=True)


def main() -> None:
    st.set_page_config(
        page_title="NSE QuantPulse Studio — Portfolio & Risk Analytics",
        page_icon="📈",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    with st.sidebar:
        render_sidebar_header()
        theme_choice = st.radio(
            "Appearance Theme",
            options=["dark", "light"],
            format_func=lambda m: "Groww Dark Pro" if m == "dark" else "Groww Classic Light",
            horizontal=True,
            key="ui_theme_mode",
        )

        preset_universes: dict[str, list[str]] = {
            "Nifty Top 20 (Recommended)": list(DEFAULT_NSE_UNIVERSE[:20]),
            "Multi-Asset (Equity + Gold + Debt)": [*DEFAULT_NSE_UNIVERSE[:18], *MULTI_ASSET_ETFS],
            "Nifty Top 12 (Fast)": list(DEFAULT_NSE_UNIVERSE[:12]),
            "Full 30 NSE Leaders": list(DEFAULT_NSE_UNIVERSE),
            "Banks & IT Core (10)": [
                "HDFCBANK.NS",
                "ICICIBANK.NS",
                "SBIN.NS",
                "KOTAKBANK.NS",
                "AXISBANK.NS",
                "TCS.NS",
                "INFY.NS",
                "HCLTECH.NS",
                "WIPRO.NS",
                "TECHM.NS",
            ],
        }

        with st.expander("1. Market Universe & Horizon", expanded=True):
            preset_choice = st.selectbox(
                "Universe Preset",
                options=list(preset_universes.keys()),
                index=0,
            )
            years_window = st.slider("Historical Window (Years)", min_value=3, max_value=10, value=7)
            start_date, end_date = default_date_window(years=years_window)
            custom_input = st.text_input("Add Custom NSE Tickers", value="", placeholder="e.g. BAJAJFINSV, ADANIPORTS")

        with st.expander(f"Edit Individual Stocks ({len(preset_universes[preset_choice])} preset)", expanded=False):
            selected_tickers = st.multiselect(
                "NSE Equities & ETFs (.NS)",
                options=[*DEFAULT_NSE_UNIVERSE, *MULTI_ASSET_ETFS],
                default=preset_universes[preset_choice],
                key=f"tickers_{preset_choice}",
            )
        if custom_input.strip():
            extras = [normalize_ticker(x) for x in custom_input.split(",") if x.strip()]
            selected_tickers = list(dict.fromkeys([*selected_tickers, *extras]))

        with st.expander("2. Strategy & Portfolio Rules", expanded=True):
            factor_strategy_keys = [
                "multi_factor",
                "momentum",
                "low_volatility",
                "value",
                "quality",
                "equal_weight",
            ]
            primary_strategy = st.selectbox(
                "Primary Factor Strategy",
                options=factor_strategy_keys,
                format_func=lambda k: STRATEGY_LABELS[k],
                index=0,
            )
            rebalance_freq = st.radio(
                "Rebalance Cadence",
                options=["Q", "M"],
                format_func=lambda x: "Quarterly" if x == "Q" else "Monthly",
                horizontal=True,
            )
            max_top_n = min(20, max(2, len(selected_tickers)))
            min_top_n = min(5, max_top_n - 1)
            default_top_n = max(min_top_n, min(10, max_top_n))
            top_n = st.slider(
                "Top-N Factor Holdings",
                min_value=min_top_n,
                max_value=max_top_n,
                value=default_top_n,
            )
            weighting_method = st.selectbox(
                "Holding Weight Scheme",
                options=["equal", "rank", "inverse_volatility", "min_variance", "max_sharpe", "risk_parity"],
                index=0,
            )
            max_weight_pct = st.slider("Max Single-Stock Cap (%)", min_value=10, max_value=40, value=15)
            max_weight = max_weight_pct / 100.0
            risk_free_rate = st.slider("India Risk-Free Rate (%)", min_value=4.0, max_value=9.0, value=6.5, step=0.25) / 100.0
            use_ledoit_wolf = st.checkbox("Analytical Ledoit-Wolf Shrinkage", value=True)
            enable_vol_target = st.checkbox("Causal Volatility Targeting Overlay", value=False)
            target_vol: float | None = None
            if enable_vol_target:
                target_vol = st.slider("Target Annual Volatility (%)", min_value=8, max_value=20, value=12) / 100.0

        with st.expander("3. Indian Taxes & Tail-Risk Engine", expanded=False):
            brokerage_bps = st.number_input("Brokerage (bps)", min_value=0.0, max_value=50.0, value=3.0, step=0.5)
            stt_bps = st.number_input("STT Delivery (bps)", min_value=0.0, max_value=50.0, value=10.0, step=1.0)
            slippage_bps = st.number_input("Slippage (bps)", min_value=0.0, max_value=50.0, value=5.0, step=1.0)
            horizon_days = st.selectbox("VaR Horizon (Days)", options=[1, 5, 10, 21], index=0)
            n_simulations = st.select_slider("Monte Carlo Paths", options=[2500, 5000, 10000, 25000], value=10000)
            student_t_df = st.slider("Student-t Degrees of Freedom", min_value=3, max_value=15, value=5)

        preview_buy_bps = float(brokerage_bps) + float(stt_bps) + float(slippage_bps) + 3.0
        render_sidebar_summary(
            n_stocks=len(selected_tickers),
            years=int(years_window),
            rebalance_label="Quarterly" if rebalance_freq == "Q" else "Monthly",
            max_cap_pct=int(max_weight_pct),
            tx_bps=preview_buy_bps,
        )
        refresh_clicked = st.button("Refresh Live NSE Data", width="stretch")

    inject_groww_styles(mode=theme_choice)

    if len(selected_tickers) < 5:
        st.error("Select at least 5 NSE tickers to run multi-factor backtests and optimization.")
        return

    if refresh_clicked:
        load_market_dataset.clear()
        cached_universe_stochastics.clear()
        cached_cointegrated_pairs.clear()
        cached_factor_returns.clear()
        cached_base_optimized_weights.clear()

    with st.spinner("Loading NSE OHLCV prices and lagged fundamentals from SQLite cache..."):
        try:
            stock_prices, benchmark_prices, fundamentals, status_df = load_market_dataset(
                tickers=tuple(selected_tickers),
                start_date=start_date,
                end_date=end_date,
                force_refresh=refresh_clicked,
            )
        except Exception as exc:
            st.error(f"Could not fetch live NSE market data ({exc}). Falling back to locally cached prices.")
            cache = MarketDataCache(db_path=DB_PATH)
            cached_all = cache.load_cached_close_prices([*selected_tickers, BENCHMARK_TICKER], start_date, end_date)
            benchmark_prices = cached_all[BENCHMARK_TICKER].dropna() if BENCHMARK_TICKER in cached_all.columns else pd.Series(dtype=float)
            valid_cols = [t for t in selected_tickers if t in cached_all.columns]
            stock_prices = cached_all[valid_cols].dropna(how="all") if valid_cols else pd.DataFrame()
            fundamentals = cache.load_cached_fundamentals(valid_cols)
            status_df = cache.cache_status()

    missing_tickers = [t for t in selected_tickers if t not in stock_prices.columns]
    if missing_tickers:
        st.warning(f"Skipped unavailable tickers: {', '.join(missing_tickers)}")

    if stock_prices.empty or stock_prices.shape[1] < 5 or stock_prices.shape[0] < 270:
        st.error("Need at least 5 valid NSE tickers with 270+ trading days. Check ticker symbols or widen the historical window.")
        return

    cost_model = IndianTransactionCostModel(
        brokerage_bps=float(brokerage_bps),
        stt_bps=float(stt_bps),
        slippage_bps=float(slippage_bps),
    )
    base_cfg = BacktestConfig(
        strategy=primary_strategy,
        rebalance_frequency=rebalance_freq,
        top_n=top_n,
        weighting_method=weighting_method,
        max_weight=max_weight,
        risk_free_rate=risk_free_rate,
        cost_model=cost_model,
        factor_weights=FactorWeights(),
        target_volatility=target_vol,
    )

    with st.spinner("Running causal multi-factor backtests..."):
        strategy_results = compare_strategies(
            prices=stock_prices,
            benchmark_prices=benchmark_prices if not benchmark_prices.empty else None,
            fundamentals=fundamentals if not fundamentals.empty else None,
            base_config=base_cfg,
        )

    primary_res = strategy_results[primary_strategy]
    nifty_cagr_str = (
        _format_pct(primary_res.benchmark_summary.cagr)
        if primary_res.benchmark_summary is not None
        else "N/A"
    )
    render_hero_header(
        n_stocks=stock_prices.shape[1],
        start_date=stock_prices.index.min().strftime("%b %Y"),
        end_date=stock_prices.index.max().strftime("%b %Y"),
        rebalance_label="Quarterly" if rebalance_freq == "Q" else "Monthly",
        nifty_cagr_text=nifty_cagr_str,
        primary_strategy_name=STRATEGY_LABELS.get(primary_strategy, primary_strategy),
        primary_cagr_text=_format_pct(primary_res.net_summary.cagr),
    )

    pulse_items = _build_market_pulse_cards(stock_prices, benchmark_prices, strategy_results)
    if pulse_items:
        render_market_pulse_strip(pulse_items)

    workspace_options = [
        "Home",
        "Strategies & Factors",
        "Portfolio Lab",
        "Risk & Derivatives",
        "Stock Lab & Trade Desk",
    ]
    active_workspace = st.segmented_control(
        "Workspace Navigation",
        options=workspace_options,
        default="Home",
        label_visibility="collapsed",
    )
    if active_workspace is None:
        active_workspace = "Home"

    base_optimized_weights = cached_base_optimized_weights(
        stock_prices=stock_prices,
        max_weight=max_weight,
        risk_free_rate=risk_free_rate,
        use_ledoit_wolf=use_ledoit_wolf,
    )

    if active_workspace == "Home":
        _render_overview_tab(
            stock_prices=stock_prices,
            benchmark_prices=benchmark_prices,
            strategy_results=strategy_results,
            primary_strategy=primary_strategy,
            risk_free_rate=risk_free_rate,
        )
    elif active_workspace == "Strategies & Factors":
        s_tab1, s_tab2, s_tab3 = st.tabs(["Factor Backtest", "Style Regression & Kelly", "Factor Rank IC"])
        with s_tab1:
            _render_backtest_tab(strategy_results, primary_strategy)
        with s_tab2:
            _render_style_and_kelly_tab(
                stock_prices=stock_prices,
                benchmark_prices=benchmark_prices,
                fundamentals=fundamentals,
                primary_backtest=primary_res,
                max_weight=max_weight,
                risk_free_rate=risk_free_rate,
            )
        with s_tab3:
            _render_factor_ic_tab(stock_prices=stock_prices, fundamentals=fundamentals)
    elif active_workspace == "Portfolio Lab":
        p_tab1, p_tab2, p_tab3 = st.tabs(["Markowitz & Walk-Forward", "Black-Litterman Views", "HRP & Random Matrix"])
        with p_tab1:
            live_opt_weights = _render_optimizer_tab(
                stock_prices=stock_prices,
                benchmark_prices=benchmark_prices,
                max_weight=max_weight,
                risk_free_rate=risk_free_rate,
                use_ledoit_wolf=use_ledoit_wolf,
                base_cfg=base_cfg,
            )
        with p_tab2:
            _render_black_litterman_tab(
                stock_prices=stock_prices,
                benchmark_prices=benchmark_prices,
                latest_snapshot=primary_res.latest_factor_snapshot,
                max_weight=max_weight,
                risk_free_rate=risk_free_rate,
                use_ledoit_wolf=use_ledoit_wolf,
            )
        with p_tab3:
            _render_hrp_rmt_tab(
                stock_prices=stock_prices,
                optimized_weights=live_opt_weights,
                max_weight=max_weight,
                risk_free_rate=risk_free_rate,
            )
    elif active_workspace == "Risk & Derivatives":
        r_tab1, r_tab2 = st.tabs(["Tail Risk, Student-t VaR & Stress", "Pairs Trading & Options Hedge"])
        with r_tab1:
            _render_risk_tab(
                stock_prices=stock_prices,
                benchmark_prices=benchmark_prices,
                optimized_weights=base_optimized_weights,
                primary_backtest=primary_res,
                horizon_days=int(horizon_days),
                n_simulations=int(n_simulations),
                student_t_df=float(student_t_df),
            )
        with r_tab2:
            _render_pairs_and_options_tab(
                stock_prices=stock_prices,
                benchmark_prices=benchmark_prices,
                primary_backtest=primary_res,
                risk_free_rate=risk_free_rate,
                cost_model=cost_model,
            )
    else:
        t_tab1, t_tab2, t_tab3 = st.tabs(["7Y Stock Trend Lab", "Attribution & ₹ Trade Desk", "Audit & Indian Costs"])
        with t_tab1:
            _render_stochastic_trend_tab(stock_prices=stock_prices)
        with t_tab2:
            _render_attribution_and_blotter_tab(
                stock_prices=stock_prices,
                benchmark_prices=benchmark_prices,
                optimized_weights=base_optimized_weights,
                primary_backtest=primary_res,
                risk_free_rate=risk_free_rate,
                cost_model=cost_model,
            )
        with t_tab3:
            _render_audit_tab(stock_prices, status_df, cost_model)


if __name__ == "__main__":
    main()
