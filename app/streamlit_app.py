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
    SECTOR_MAP,
    SURVIVORSHIP_BIAS_NOTICE,
    MarketDataCache,
    audit_price_series,
    default_date_window,
    normalize_ticker,
)
from src.factor_engine import FactorWeights, compute_factor_ic_report
from src.hrp_allocator import compute_hrp_allocation, marchenko_pastur_pdf
from src.optimizer import OptimizationConstraints, compute_efficient_frontier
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


def _format_pct(value: float | None) -> str:
    if value is None or pd.isna(value):
        return "N/A"
    return f"{value * 100.0:.2f}%"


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


def _render_backtest_tab(
    results: dict,
    primary_strategy: str,
) -> None:
    primary = results[primary_strategy]
    net_s = primary.net_summary
    gross_s = primary.gross_summary

    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("Net CAGR", _format_pct(net_s.cagr), delta=f"Gross {_format_pct(gross_s.cagr)}")
    col2.metric("Sharpe Ratio", _format_num(net_s.sharpe_ratio), delta=f"Sortino {_format_num(net_s.sortino_ratio)}")
    col3.metric("Max Drawdown", _format_pct(net_s.max_drawdown), delta=f"Calmar {_format_num(net_s.calmar_ratio)}")
    col4.metric("Beta vs Nifty 50", _format_num(net_s.beta), delta=f"Alpha {_format_pct(net_s.alpha)}")
    col5.metric(
        "Avg Equity Exposure",
        _format_pct(float(primary.equity_exposure_series.mean())),
        delta=f"Cost Drag: {_format_pct(gross_s.cagr - net_s.cagr)}",
    )

    eq_fig = go.Figure()
    for key, res in results.items():
        width = 3.0 if key == primary_strategy else 1.8
        eq_fig.add_trace(
            go.Scatter(
                x=res.net_equity_curve.index,
                y=res.net_equity_curve * 100.0,
                mode="lines",
                name=f"{STRATEGY_LABELS.get(key, key)} (Net)",
                line={"width": width},
            )
        )
    eq_fig.add_trace(
        go.Scatter(
            x=primary.gross_equity_curve.index,
            y=primary.gross_equity_curve * 100.0,
            mode="lines",
            name=f"{STRATEGY_LABELS.get(primary_strategy, primary_strategy)} (Gross)",
            line={"width": 1.8, "dash": "dot"},
        )
    )
    if primary.benchmark_equity_curve is not None:
        eq_fig.add_trace(
            go.Scatter(
                x=primary.benchmark_equity_curve.index,
                y=primary.benchmark_equity_curve * 100.0,
                mode="lines",
                name="Nifty 50 (^NSEI)",
                line={"width": 2.6, "color": "#F59E0B", "dash": "dash"},
            )
        )
    eq_fig.update_layout(
        title="Cumulative Wealth Index (Base = 100, Net of Indian Transaction Costs)",
        xaxis_title="Date",
        yaxis_title="Portfolio Value (INR Indexed to 100)",
        hovermode="x unified",
        height=460,
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "left", "x": 0.0},
    )
    st.plotly_chart(eq_fig, width="stretch")

    left_col, right_col = st.columns(2)
    with left_col:
        dd_primary = compute_drawdown_metrics(primary.net_returns)
        dd_fig = go.Figure()
        dd_fig.add_trace(
            go.Scatter(
                x=dd_primary.underwater_series.index,
                y=dd_primary.underwater_series * 100.0,
                fill="tozeroy",
                name=STRATEGY_LABELS.get(primary_strategy, primary_strategy),
                line={"color": "#EF4444"},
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
                    line={"color": "#F59E0B", "dash": "dash"},
                )
            )
        dd_fig.update_layout(
            title="Underwater Drawdown Profile (%)",
            xaxis_title="Date",
            yaxis_title="Drawdown (%)",
            hovermode="x unified",
            height=360,
        )
        st.plotly_chart(dd_fig, width="stretch")

    with right_col:
        annual_strat = (1.0 + primary.net_returns).resample("YE").prod() - 1.0
        cal_df = pd.DataFrame(
            {
                "Year": annual_strat.index.year.astype(str),
                STRATEGY_LABELS.get(primary_strategy, primary_strategy): annual_strat.values * 100.0,
            }
        )
        if primary.benchmark_returns is not None:
            annual_bench = (1.0 + primary.benchmark_returns).resample("YE").prod() - 1.0
            cal_df["Nifty 50 (^NSEI)"] = annual_bench.reindex(annual_strat.index).values * 100.0
        cal_melted = cal_df.melt(id_vars="Year", var_name="Series", value_name="Return (%)")
        cal_fig = px.bar(
            cal_melted,
            x="Year",
            y="Return (%)",
            color="Series",
            barmode="group",
            title="Calendar-Year Return Comparison (%)",
            height=360,
        )
        st.plotly_chart(cal_fig, width="stretch")

    monthly_matrix = compute_monthly_return_matrix(primary.net_returns)
    if not monthly_matrix.empty:
        heat_fig = px.imshow(
            monthly_matrix.to_numpy() * 100.0,
            x=list(monthly_matrix.columns),
            y=[str(yr) for yr in monthly_matrix.index],
            color_continuous_scale="RdYlGn",
            color_continuous_midpoint=0.0,
            text_auto=".1f",
            title=f"{STRATEGY_LABELS.get(primary_strategy, primary_strategy)} — Monthly & YTD Returns Heatmap (%)",
            height=340,
        )
        heat_fig.update_layout(xaxis_title="Month", yaxis_title="Year")
        st.plotly_chart(heat_fig, width="stretch")

    if float(primary.equity_exposure_series.min()) < 0.999:
        exp_fig = go.Figure()
        exp_fig.add_trace(
            go.Scatter(
                x=primary.equity_exposure_series.index,
                y=primary.equity_exposure_series.values * 100.0,
                fill="tozeroy",
                name="Equity Exposure (%)",
                line={"color": "#22C55E"},
            )
        )
        exp_fig.update_layout(
            title="Causal Volatility-Targeting Dynamic Equity Exposure (%)",
            xaxis_title="Date",
            yaxis_title="Equity Allocation (%)",
            yaxis_range=[0, 105],
            height=290,
        )
        st.plotly_chart(exp_fig, width="stretch")

    st.subheader("Strategy Performance & Risk Comparison")
    summary_df = _build_strategy_summary_table(results, primary.benchmark_summary)
    st.dataframe(
        summary_df.style.format(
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
            na_rep="N/A",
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
        label="Download Backtest Daily Series (CSV)",
        data=export_returns.to_csv().encode("utf-8"),
        file_name=f"nse_{primary_strategy}_backtest.csv",
        mime="text/csv",
        width="stretch",
    )
    tearsheet_md = _build_markdown_tearsheet(
        STRATEGY_LABELS.get(primary_strategy, primary_strategy),
        primary,
        summary_df,
    )
    dl2.download_button(
        label="Download Executive Tear Sheet (Markdown)",
        data=tearsheet_md.encode("utf-8"),
        file_name=f"nse_{primary_strategy}_tearsheet.md",
        mime="text/markdown",
        width="stretch",
    )

    if primary.latest_factor_snapshot is not None:
        st.subheader(
            f"Latest Factor Z-Scores & Active Holdings (As of {primary.latest_factor_snapshot.as_of_date.date()})"
        )
        latest_w = primary.weights_history.iloc[-1]
        snap_df = primary.latest_factor_snapshot.z_scores.copy()
        snap_df["composite_score"] = primary.latest_factor_snapshot.composite_score
        snap_df["active_weight"] = latest_w.reindex(snap_df.index).fillna(0.0)
        snap_df["sector"] = [SECTOR_MAP.get(t, "Other") for t in snap_df.index]
        snap_df = snap_df.sort_values("active_weight", ascending=False)
        st.dataframe(
            snap_df.style.format(
                {
                    "momentum": "{:+.2f}",
                    "low_volatility": "{:+.2f}",
                    "value": "{:+.2f}",
                    "quality": "{:+.2f}",
                    "composite_score": "{:+.2f}",
                    "active_weight": "{:.2%}",
                },
                na_rep="N/A",
            ),
            width="stretch",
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
    if effective_cap > max_weight:
        st.info(
            f"Adjusted single-stock cap to {effective_cap:.1%} so {n_assets} assets can satisfy full investment."
        )

    constraints = OptimizationConstraints(
        min_weight=0.0,
        max_weight=min(1.0, effective_cap),
        risk_free_rate=risk_free_rate,
        covariance_shrinkage=None if use_ledoit_wolf else 0.0,
    )
    ef = compute_efficient_frontier(returns=returns, constraints=constraints, n_points=35)

    cov_label = (
        f"Analytical Ledoit-Wolf Shrinkage (intensity = {ef.shrinkage_intensity:.3f})"
        if use_ledoit_wolf
        else "Unshrunk Sample Covariance"
    )
    st.caption(f"Covariance Estimator: **{cov_label}** | Single-Stock Cap: **{constraints.max_weight:.0%}**")

    ef_fig = go.Figure()
    if not ef.frontier_points.empty:
        ef_fig.add_trace(
            go.Scatter(
                x=ef.frontier_points["volatility"] * 100.0,
                y=ef.frontier_points["expected_return"] * 100.0,
                mode="lines",
                name="Efficient Frontier",
                line={"color": "#38BDF8", "width": 3.0},
            )
        )
    ef_fig.add_trace(
        go.Scatter(
            x=ef.asset_metrics["volatility"] * 100.0,
            y=ef.asset_metrics["expected_return"] * 100.0,
            mode="markers+text",
            text=[t.replace(".NS", "") for t in ef.asset_metrics["ticker"]],
            textposition="top center",
            textfont={"size": 9},
            name="Individual NSE Stocks",
            marker={"size": 7, "color": "#94A3B8", "opacity": 0.75},
        )
    )
    special_portfolios = [
        (ef.max_sharpe, "#22C55E", "star", 15),
        (ef.min_variance, "#F59E0B", "diamond", 13),
        (ef.risk_parity, "#A855F7", "triangle-up", 13),
        (ef.equal_weight, "#EC4899", "circle", 11),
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
    ef_fig.update_layout(
        title="Markowitz Mean-Variance Efficient Frontier (Annualized)",
        xaxis_title="Annualized Volatility (%)",
        yaxis_title="Expected Annualized Return (%)",
        height=460,
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "left", "x": 0.0},
    )
    st.plotly_chart(ef_fig, width="stretch")

    portfolios = {
        "Maximum Sharpe": ef.max_sharpe,
        "Minimum Variance": ef.min_variance,
        "Risk Parity": ef.risk_parity,
        "Equal Weight": ef.equal_weight,
    }
    selected_name = st.selectbox("Inspect Optimized Portfolio Allocation", list(portfolios.keys()))
    chosen = portfolios[selected_name]
    div_metrics = compute_diversification_metrics(returns, chosen.weights)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Expected Return", _format_pct(chosen.expected_return))
    c2.metric("Portfolio Volatility", _format_pct(chosen.volatility))
    c3.metric("Sharpe Ratio", _format_num(chosen.sharpe_ratio))
    c4.metric(
        "Diversification Ratio",
        _format_num(div_metrics["diversification_ratio"]),
        delta=f"Vol Saved: {_format_pct(div_metrics['volatility_reduction'])}",
    )

    active_weights = chosen.weights[chosen.weights > 1e-4].sort_values(ascending=True)
    w_col, s_col = st.columns(2)
    with w_col:
        w_fig = go.Figure(
            go.Bar(
                x=active_weights.values * 100.0,
                y=[t.replace(".NS", "") for t in active_weights.index],
                orientation="h",
                marker_color="#3B82F6",
            )
        )
        w_fig.update_layout(
            title=f"{selected_name} — Stock Weights (%)",
            xaxis_title="Weight (%)",
            height=380,
        )
        st.plotly_chart(w_fig, width="stretch")

    with s_col:
        sector_series = pd.Series(
            {t: SECTOR_MAP.get(t, "Other") for t in chosen.weights.index}
        )
        sector_weights = chosen.weights.groupby(sector_series).sum()
        sector_weights = sector_weights[sector_weights > 1e-4].sort_values(ascending=False)
        s_fig = px.pie(
            names=sector_weights.index,
            values=sector_weights.values * 100.0,
            hole=0.45,
            title=f"{selected_name} — Sector Allocation (%)",
            height=380,
        )
        st.plotly_chart(s_fig, width="stretch")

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
        title=f"{selected_name} — Capital Weight vs. Marginal Risk Contribution",
        height=350,
    )
    st.plotly_chart(rc_fig, width="stretch")

    st.download_button(
        label=f"Download {selected_name} Weights & Risk Contributions (CSV)",
        data=compare_rc.to_csv(index=False).encode("utf-8"),
        file_name=f"nse_{selected_name.lower().replace(' ', '_')}_weights.csv",
        mime="text/csv",
    )

    st.divider()
    st.subheader("Walk-Forward Out-of-Sample Optimizer Backtest")
    st.caption(
        "Re-estimates Ledoit-Wolf covariance and optimal weights strictly on trailing 252-day returns at each rebalance date (zero hindsight)."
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
                line={"width": 2.3},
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
                line={"width": 2.3, "color": "#F59E0B", "dash": "dash"},
            )
        )
    wf_fig.update_layout(
        title="Out-of-Sample Walk-Forward Wealth Index (Net of Indian Tx Costs)",
        xaxis_title="Date",
        yaxis_title="Indexed Value (Base = 100)",
        hovermode="x unified",
        height=380,
    )
    st.plotly_chart(wf_fig, width="stretch")

    wf_table = _build_strategy_summary_table(wf_results, wf_results["equal_weight"].benchmark_summary)
    st.dataframe(
        wf_table.style.format(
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
            na_rep="N/A",
        ),
        width="stretch",
        hide_index=True,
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

    st.subheader("Black-Litterman Bayesian Portfolio Allocation")
    st.caption(
        "Blends reverse-engineered market equilibrium returns (Π = δΣw) with quantitative factor-implied or discretionary investor views via Bayesian updating."
    )

    p_col1, p_col2, p_col3 = st.columns(3)
    risk_aversion = p_col1.slider(
        "Market Risk Aversion (δ)",
        min_value=1.0,
        max_value=6.0,
        value=float(default_delta),
        step=0.1,
    )
    tau = p_col2.slider("Prior Uncertainty Scalar (τ)", min_value=0.01, max_value=0.20, value=0.05, step=0.01)
    include_factor_views = p_col3.checkbox("Auto-Include Factor-Implied Relative Views", value=True)

    views: list[InvestorView] = []
    if include_factor_views and latest_snapshot is not None:
        views.extend(generate_factor_views_from_snapshot(latest_snapshot, n_pairs=3))

    st.markdown("**Add Custom Discretionary Views (Optional)**")
    v_left, v_right = st.columns(2)
    with v_left:
        enable_abs = st.checkbox("Enable Custom Absolute View", value=True)
        abs_asset = st.selectbox("Absolute View Stock", options=tickers, index=0, key="bl_abs_asset")
        abs_ret = st.slider("Expected Annual Return (%)", min_value=0, max_value=40, value=20, key="bl_abs_ret") / 100.0
        abs_conf = st.slider("Absolute View Confidence (%)", min_value=10, max_value=95, value=65, key="bl_abs_conf") / 100.0
        if enable_abs:
            views.append(
                InvestorView(
                    long_asset=abs_asset,
                    expected_return=abs_ret,
                    confidence=abs_conf,
                    label=f"Absolute: {abs_asset.replace('.NS', '')} = {abs_ret:.0%}",
                )
            )
    with v_right:
        enable_rel = st.checkbox("Enable Custom Relative View (Long vs. Short)", value=True)
        rel_long = st.selectbox("Outperformer (Long)", options=tickers, index=min(1, n_assets - 1), key="bl_rel_long")
        rel_short = st.selectbox("Underperformer (Short)", options=tickers, index=min(2, n_assets - 1), key="bl_rel_short")
        rel_spread = st.slider("Expected Outperformance Spread (%)", min_value=1, max_value=20, value=4, key="bl_rel_spread") / 100.0
        rel_conf = st.slider("Relative View Confidence (%)", min_value=10, max_value=95, value=70, key="bl_rel_conf") / 100.0
        if enable_rel and rel_long != rel_short:
            views.append(
                InvestorView(
                    long_asset=rel_long,
                    short_asset=rel_short,
                    expected_return=rel_spread,
                    confidence=rel_conf,
                    label=f"Relative: {rel_long.replace('.NS', '')} > {rel_short.replace('.NS', '')} by +{rel_spread:.0%}",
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

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Posterior Expected Return", _format_pct(port.expected_return))
    m2.metric("Posterior Volatility", _format_pct(port.volatility))
    m3.metric("Posterior Sharpe Ratio", _format_num(port.sharpe_ratio))
    m4.metric("Active Views Applied", len(bl_res.views_applied), delta=f"Max Tilt: {_format_pct(float(bl_res.active_tilts.abs().max()))}")

    if bl_res.views_applied:
        views_df = pd.DataFrame(
            [
                {
                    "View": v.label or f"{v.long_asset} vs {v.short_asset or 'Absolute'}",
                    "Type": "Relative" if v.is_relative else "Absolute",
                    "Expected Return / Spread": v.expected_return,
                    "Confidence": v.confidence,
                }
                for v in bl_res.views_applied
            ]
        )
        st.dataframe(
            views_df.style.format({"Expected Return / Spread": "{:+.2%}", "Confidence": "{:.0%}"}),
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
            title="Equilibrium Prior vs. Black-Litterman Posterior Returns (%)",
            height=400,
        )
        st.plotly_chart(ret_fig, width="stretch")

    with c_right:
        tilts = bl_res.active_tilts.sort_values(ascending=True)
        tilt_colors = ["#22C55E" if val >= 0.0 else "#EF4444" for val in tilts.values]
        tilt_fig = go.Figure(
            go.Bar(
                x=tilts.values * 100.0,
                y=[t.replace(".NS", "") for t in tilts.index],
                orientation="h",
                marker_color=tilt_colors,
            )
        )
        tilt_fig.add_vline(x=0.0, line_color="#94A3B8", line_width=1)
        tilt_fig.update_layout(
            title="Active Portfolio Tilts vs. Equilibrium Prior (Percentage Points)",
            xaxis_title="Weight Tilt (pp)",
            height=400,
        )
        st.plotly_chart(tilt_fig, width="stretch")

    st.subheader("Black-Litterman Posterior Returns & Allocation Breakdown")
    display_comp = bl_res.return_comparison.sort_values("BL Weight", ascending=False)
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
        label="Download Black-Litterman Posterior Table (CSV)",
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

    st.subheader("Hierarchical Risk Parity (HRP) & Marchenko-Pastur Random Matrix Denoising")
    st.caption(
        "Applies Random Matrix Theory (Marchenko-Pastur eigenvalue bound λ+) to separate genuine market/sector factors from estimation noise, then allocates capital via López de Prado's tree clustering & recursive bisection (zero matrix inversion)."
    )

    c1, c2 = st.columns(2)
    linkage_method = c1.selectbox("Hierarchical Linkage Method", options=["ward", "average", "single", "complete"], index=0)
    use_rmt = c2.checkbox("Apply Marchenko-Pastur Correlation Denoising", value=True)

    hrp_res = compute_hrp_allocation(
        returns=returns,
        risk_free_rate=risk_free_rate,
        min_weight=0.0,
        max_weight=min(1.0, effective_cap),
        linkage_method=linkage_method,
        use_rmt_denoising=use_rmt,
    )
    port = hrp_res.portfolio

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("HRP Expected Return", _format_pct(port.expected_return))
    k2.metric("HRP Volatility", _format_pct(port.volatility))
    k3.metric("HRP Sharpe Ratio", _format_num(port.sharpe_ratio))
    if hrp_res.rmt_result is not None:
        rmt = hrp_res.rmt_result
        k4.metric("Signal Eigenvalues (> λ+)", f"{rmt.n_signal_factors} / {returns.shape[1]}", delta=f"λ+ = {rmt.lambda_plus:.2f}")
        k5.metric("Signal Variance Share", _format_pct(rmt.variance_explained_by_signal), delta=f"T/N = {rmt.aspect_ratio_q:.1f}")
    else:
        k4.metric("RMT Denoising", "Disabled")
        k5.metric("Ordered Assets", len(hrp_res.ordered_tickers))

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
                    marker_color="#3B82F6",
                    opacity=0.75,
                )
            )
            eig_fig.add_trace(
                go.Scatter(
                    x=eig_idx,
                    y=rmt.denoised_eigenvalues,
                    mode="lines+markers",
                    name="Denoised Eigenvalues (MP Shrunk)",
                    line={"color": "#22C55E", "width": 2.5},
                )
            )
            eig_fig.add_hline(
                y=rmt.lambda_plus,
                line_dash="dash",
                line_color="#EF4444",
                annotation_text=f"Marchenko-Pastur Cutoff λ+ = {rmt.lambda_plus:.2f}",
            )
            eig_fig.update_layout(
                title="Correlation Eigenspectrum vs. Marchenko-Pastur Noise Bound",
                xaxis_title="Principal Component Rank",
                yaxis_title="Eigenvalue",
                height=390,
            )
            st.plotly_chart(eig_fig, width="stretch")

            grid = np.linspace(max(rmt.lambda_minus * 0.8, 0.01), max(rmt.lambda_plus * 1.4, 2.0), 250)
            mp_pdf = marchenko_pastur_pdf(grid, rmt.aspect_ratio_q)
            mp_fig = go.Figure()
            mp_fig.add_trace(
                go.Histogram(
                    x=rmt.raw_eigenvalues[rmt.raw_eigenvalues <= rmt.lambda_plus * 1.4],
                    histnorm="probability density",
                    nbinsx=16,
                    name="Empirical Bulk Eigenvalues",
                    marker_color="#6366F1",
                    opacity=0.6,
                )
            )
            mp_fig.add_trace(
                go.Scatter(
                    x=grid,
                    y=mp_pdf,
                    mode="lines",
                    name="Theoretical Marchenko-Pastur PDF",
                    line={"color": "#F59E0B", "width": 2.8},
                )
            )
            mp_fig.update_layout(
                title="Noise Bulk Eigenvalue Density vs. Theoretical Marchenko-Pastur Law",
                xaxis_title="Eigenvalue (λ)",
                yaxis_title="Probability Density",
                height=340,
            )
            st.plotly_chart(mp_fig, width="stretch")

    with right_col:
        qd = hrp_res.quasi_diagonal_correlation
        short_ord = [t.replace(".NS", "") for t in qd.columns]
        qd_fig = px.imshow(
            qd.to_numpy(),
            x=short_ord,
            y=short_ord,
            color_continuous_scale="RdBu_r",
            zmin=-1.0,
            zmax=1.0,
            title=f"Quasi-Diagonalized NSE Correlation Matrix ({linkage_method.title()} Clustering)",
            height=540,
        )
        st.plotly_chart(qd_fig, width="stretch")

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
        title="Portfolio Allocation Comparison — HRP vs. Risk Parity vs. Markowitz Max Sharpe",
        height=380,
    )
    st.plotly_chart(comp_fig, width="stretch")
    st.download_button(
        label="Download HRP Allocation Comparison (CSV)",
        data=comp_df.to_csv(index=False).encode("utf-8"),
        file_name="nse_hrp_allocation.csv",
        mime="text/csv",
    )
    return port.weights


def _render_stochastic_trend_tab(stock_prices: pd.DataFrame) -> None:
    st.subheader("Stochastic Stock Dynamics & 7-Year Historical Trend Lab")
    st.caption(
        "Combines GARCH(1,1) MLE conditional volatility, Rescaled Range Hurst Exponents (fractal memory), Ornstein-Uhlenbeck mean-reversion half-lives, 2-State Kalman Filter local linear trends, and Expectation-Maximization (EM) volatility regime switching."
    )

    with st.spinner("Fitting GARCH(1,1), Hurst, Kalman Filter, OU, and EM volatility regimes across universe..."):
        summary_df, profiles = cached_universe_stochastics(stock_prices)

    if summary_df.empty:
        st.warning("Insufficient historical price data for stochastic stock modeling.")
        return

    st.dataframe(
        summary_df.style.format(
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
            na_rep="N/A",
        ),
        width="stretch",
        hide_index=True,
    )
    st.download_button(
        label="Download Universe Stochastic & Trend Screener (CSV)",
        data=summary_df.to_csv(index=False).encode("utf-8"),
        file_name="nse_stochastic_screener.csv",
        mime="text/csv",
    )

    st.divider()
    available_tickers = list(profiles.keys())
    selected_ticker = st.selectbox(
        "Deep-Dive Single-Stock Historical & Stochastic Inspector",
        options=available_tickers,
        index=0,
    )
    prof = profiles[selected_ticker]
    price_series = stock_prices[selected_ticker].dropna().sort_index()
    sma50_series = price_series.rolling(50).mean()
    sma200_series = price_series.rolling(200).mean()

    m1, m2, m3, m4, m5, m6 = st.columns(6)
    m1.metric("Latest Close", f"₹{prof.latest_price:,.2f}", delta=f"1Y: {_format_pct(prof.return_1y)}")
    m2.metric("Full-Period CAGR", _format_pct(prof.cagr_full), delta=prof.trend_signal)
    m3.metric("Hurst Exponent (H)", _format_num(prof.hurst.hurst_exponent, 3), delta=prof.hurst.regime_label)
    m4.metric(
        "GARCH(1,1) Current Vol",
        _format_pct(prof.garch.current_volatility),
        delta=f"Long-Run: {_format_pct(prof.garch.long_run_volatility)}",
    )
    m5.metric(
        "Kalman Trend Drift",
        _format_pct(prof.kalman.current_annualized_drift),
        delta=f"OU Z-Score: {prof.ou.current_zscore:+.2f}",
    )
    m6.metric(
        "EM Stress Probability",
        _format_pct(float(prof.regimes.stress_probability.iloc[-1])),
        delta=f"Stress Days: {_format_pct(prof.regimes.stress_fraction)}",
    )

    price_fig = go.Figure()
    price_fig.add_trace(
        go.Scatter(
            x=price_series.index,
            y=price_series.values,
            mode="lines",
            name=f"{selected_ticker.replace('.NS', '')} Close (₹)",
            line={"color": "#E2E8F0", "width": 1.8},
        )
    )
    price_fig.add_trace(
        go.Scatter(
            x=prof.kalman.filtered_price.index,
            y=prof.kalman.filtered_price.values,
            mode="lines",
            name="Kalman Filter Denoised Trend",
            line={"color": "#38BDF8", "width": 2.4},
        )
    )
    price_fig.add_trace(
        go.Scatter(
            x=sma50_series.index,
            y=sma50_series.values,
            mode="lines",
            name="50-Day SMA",
            line={"color": "#22C55E", "width": 1.4, "dash": "dot"},
        )
    )
    price_fig.add_trace(
        go.Scatter(
            x=sma200_series.index,
            y=sma200_series.values,
            mode="lines",
            name="200-Day SMA",
            line={"color": "#F59E0B", "width": 1.6, "dash": "dash"},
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
            price_fig.add_vrect(x0=band_start, x1=dt, fillcolor="#EF4444", opacity=0.14, line_width=0)
    if in_stress and band_start is not None:
        price_fig.add_vrect(x0=band_start, x1=stress_mask.index[-1], fillcolor="#EF4444", opacity=0.14, line_width=0)

    price_fig.update_layout(
        title=f"{selected_ticker} — Historical Price, Kalman Trend, Moving Averages & EM High-Volatility Regimes (Shaded)",
        xaxis_title="Date",
        yaxis_title="Adjusted Price (INR)",
        hovermode="x unified",
        height=440,
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "left", "x": 0.0},
    )
    st.plotly_chart(price_fig, width="stretch")

    g_col, f_col = st.columns(2)
    with g_col:
        garch_fig = go.Figure()
        garch_fig.add_trace(
            go.Scatter(
                x=prof.garch.conditional_volatility.index,
                y=prof.garch.conditional_volatility.values * 100.0,
                mode="lines",
                name="GARCH(1,1) Conditional Vol (%)",
                line={"color": "#A855F7", "width": 2.0},
            )
        )
        garch_fig.add_hline(
            y=prof.garch.long_run_volatility * 100.0,
            line_dash="dash",
            line_color="#F59E0B",
            annotation_text=f"Long-Run Vol: {prof.garch.long_run_volatility:.1%}",
        )
        garch_fig.update_layout(
            title=f"GARCH(1,1) Conditional Volatility (α={prof.garch.alpha:.3f}, β={prof.garch.beta:.3f}, Persistence={prof.garch.persistence:.3f})",
            xaxis_title="Date",
            yaxis_title="Annualized Volatility (%)",
            height=350,
        )
        st.plotly_chart(garch_fig, width="stretch")

    with f_col:
        fcast_fig = go.Figure()
        fcast_fig.add_trace(
            go.Scatter(
                x=list(prof.garch.forecast_volatility.index),
                y=prof.garch.forecast_volatility.values * 100.0,
                mode="lines+markers",
                name="21-Day GARCH Forecast (%)",
                line={"color": "#EC4899", "width": 2.4},
            )
        )
        fcast_fig.add_hline(
            y=prof.garch.long_run_volatility * 100.0,
            line_dash="dash",
            line_color="#F59E0B",
            annotation_text="Unconditional Mean-Reversion Level",
        )
        fcast_fig.update_layout(
            title="Multi-Step GARCH(1,1) Volatility Forecast Term Structure (21 Trading Days)",
            xaxis_title="Forecast Horizon (Trading Days Ahead)",
            yaxis_title="Forecast Annualized Volatility (%)",
            height=350,
        )
        st.plotly_chart(fcast_fig, width="stretch")

    d_col, r_col = st.columns(2)
    with d_col:
        drift_fig = go.Figure()
        drift_fig.add_trace(
            go.Scatter(
                x=prof.kalman.annualized_drift.index,
                y=prof.kalman.annualized_drift.values * 100.0,
                mode="lines",
                name="Kalman Instantaneous Drift (%)",
                line={"color": "#22C55E", "width": 2.0},
            )
        )
        drift_fig.add_hline(y=0.0, line_dash="dash", line_color="#94A3B8")
        drift_fig.update_layout(
            title="Kalman Filter Time-Varying Annualized Trend Drift (%)",
            xaxis_title="Date",
            yaxis_title="Instantaneous Annualized Drift (%)",
            height=340,
        )
        st.plotly_chart(drift_fig, width="stretch")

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
                marker={"size": 9, "color": "#38BDF8"},
            )
        )
        hurst_fig.add_trace(
            go.Scatter(
                x=log_lags,
                y=fit_line,
                mode="lines",
                name=f"Fitted Slope H = {prof.hurst.hurst_exponent:.3f} (R²={prof.hurst.r_squared:.3f})",
                line={"color": "#22C55E", "width": 2.4},
            )
        )
        hurst_fig.add_trace(
            go.Scatter(
                x=log_lags,
                y=rw_line,
                mode="lines",
                name="Random Walk Benchmark (H = 0.50)",
                line={"color": "#F59E0B", "dash": "dash"},
            )
        )
        hurst_fig.update_layout(
            title=f"Rescaled Range (R/S) Fractal Scaling | VR(5D)={prof.hurst.variance_ratio_5d:.2f}, VR(21D)={prof.hurst.variance_ratio_21d:.2f}",
            xaxis_title="log(Lag Window)",
            yaxis_title="log(R/S Statistic)",
            height=340,
        )
        st.plotly_chart(hurst_fig, width="stretch")

    stats_df = pd.DataFrame(
        [
            {"Metric": "1-Month / 3-Month / 6-Month Return", "Value": f"{_format_pct(prof.return_1m)} / {_format_pct(prof.return_3m)} / {_format_pct(prof.return_6m)}"},
            {"Metric": "1-Year Return / 3-Year CAGR / Full CAGR", "Value": f"{_format_pct(prof.return_1y)} / {_format_pct(prof.cagr_3y)} / {_format_pct(prof.cagr_full)}"},
            {"Metric": "Distance from 52-Week High", "Value": _format_pct(prof.distance_from_52w_high)},
            {"Metric": "Return Distribution Skewness / Excess Kurtosis", "Value": f"{prof.skewness:+.3f} / {prof.excess_kurtosis:+.3f} (Jarque-Bera p={prof.jarque_bera_pvalue:.4g})"},
            {"Metric": "Ornstein-Uhlenbeck Mean-Reversion Speed (θ) & Half-Life", "Value": f"θ = {prof.ou.theta:.4f} | Half-Life = {_format_num(prof.ou.half_life_days, 1)} trading days"},
            {"Metric": "EM Calm Regime Vol vs. High-Vol Stress Regime Vol", "Value": f"{_format_pct(prof.regimes.calm_annualized_vol)} vs. {_format_pct(prof.regimes.stress_annualized_vol)}"},
            {"Metric": "Regime Persistence P(Calm→Calm) / P(Stress→Stress)", "Value": f"{prof.regimes.transition_matrix[0, 0]:.1%} / {prof.regimes.transition_matrix[1, 1]:.1%}"},
        ]
    )
    st.dataframe(stats_df, width="stretch", hide_index=True)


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
    selected_port = st.selectbox("Portfolio for Tail-Risk, Student-t VaR & Stress Testing", target_choices)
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

    k1, k2, k3, k4 = st.columns(4)
    k1.metric(f"Gaussian MC VaR 99% ({horizon_days}D)", _format_pct(mc_gauss.var_99))
    k2.metric(f"Student-t MC VaR 99% (df={student_t_df:.0f})", _format_pct(mc_t.var_99))
    k3.metric(f"Student-t MC CVaR 99%", _format_pct(mc_t.cvar_99))
    k4.metric(f"Historical CVaR 99% ({horizon_days}D)", _format_pct(hist_99.cvar))

    var_table = pd.DataFrame(
        [
            {
                "Method": "Historical Simulation",
                "95% VaR": hist_95.var,
                "95% CVaR (ES)": hist_95.cvar,
                "99% VaR": hist_99.var,
                "99% CVaR (ES)": hist_99.cvar,
            },
            {
                "Method": "Parametric (Gaussian)",
                "95% VaR": param_95.var,
                "95% CVaR (ES)": param_95.cvar,
                "99% VaR": param_99.var,
                "99% CVaR (ES)": param_99.cvar,
            },
            {
                "Method": f"Cholesky Monte Carlo — Gaussian ({n_simulations:,} paths)",
                "95% VaR": mc_gauss.var_95,
                "95% CVaR (ES)": mc_gauss.cvar_95,
                "99% VaR": mc_gauss.var_99,
                "99% CVaR (ES)": mc_gauss.cvar_99,
            },
            {
                "Method": f"Cholesky Monte Carlo — Student-t df={student_t_df:.0f} ({n_simulations:,} paths)",
                "95% VaR": mc_t.var_95,
                "95% CVaR (ES)": mc_t.cvar_95,
                "99% VaR": mc_t.var_99,
                "99% CVaR (ES)": mc_t.cvar_99,
            },
        ]
    )
    st.dataframe(
        var_table.style.format(
            {
                "95% VaR": "{:.2%}",
                "95% CVaR (ES)": "{:.2%}",
                "99% VaR": "{:.2%}",
                "99% CVaR (ES)": "{:.2%}",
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
            marker_color="#3B82F6",
            opacity=0.55,
        )
    )
    hist_fig.add_trace(
        go.Histogram(
            x=mc_t.simulated_returns * 100.0,
            nbinsx=80,
            name=f"Fat-Tail Student-t (df={student_t_df:.0f}) Paths",
            marker_color="#F97316",
            opacity=0.45,
        )
    )
    hist_fig.add_vline(
        x=-mc_gauss.cvar_99 * 100.0,
        line_width=2,
        line_dash="dash",
        line_color="#60A5FA",
        annotation_text=f"Gauss 99% CVaR: {mc_gauss.cvar_99:.2%}",
        annotation_position="top left",
    )
    hist_fig.add_vline(
        x=-mc_t.cvar_99 * 100.0,
        line_width=2,
        line_dash="solid",
        line_color="#EF4444",
        annotation_text=f"Student-t 99% CVaR: {mc_t.cvar_99:.2%}",
        annotation_position="bottom left",
    )
    hist_fig.update_layout(
        barmode="overlay",
        title=f"Gaussian vs. Fat-Tail Student-t {horizon_days}-Day Return Distribution ({n_simulations:,} Paths)",
        xaxis_title=f"{horizon_days}-Day Portfolio Return (%)",
        yaxis_title="Simulation Frequency",
        height=420,
    )
    st.plotly_chart(hist_fig, width="stretch")

    bench_ret = benchmark_prices.pct_change(fill_method=None).dropna() if not benchmark_prices.empty else None
    stress_results = compute_historical_stress_tests(port_returns, benchmark_returns=bench_ret)
    if stress_results:
        st.subheader("Indian Market Historical Crisis Stress-Test Replay")
        stress_df = pd.DataFrame(
            [
                {
                    "Stress Regime": s.regime,
                    "Window": f"{s.start_date} → {s.end_date}",
                    "Trading Days": s.trading_days,
                    "Portfolio Return": s.portfolio_return,
                    "Nifty 50 Return": s.benchmark_return,
                    "Relative Outperformance": s.relative_outperformance,
                    "Intra-Regime Max DD": s.portfolio_max_drawdown,
                }
                for s in stress_results
            ]
        )
        st.dataframe(
            stress_df.style.format(
                {
                    "Portfolio Return": "{:+.2%}",
                    "Nifty 50 Return": "{:+.2%}",
                    "Relative Outperformance": "{:+.2%}",
                    "Intra-Regime Max DD": "{:.2%}",
                },
                na_rep="N/A",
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
            title="Crisis Regime Replay — Portfolio vs. Nifty 50 (%)",
            height=350,
        )
        st.plotly_chart(stress_fig, width="stretch")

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
                    line={"color": "#38BDF8", "width": 2.2},
                )
            )
            beta_fig.add_hline(y=1.0, line_dash="dash", line_color="#94A3B8")
            beta_fig.update_layout(
                title="126-Day Rolling Beta vs. Nifty 50 (^NSEI)",
                xaxis_title="Date",
                yaxis_title="Beta",
                height=350,
            )
            st.plotly_chart(beta_fig, width="stretch")

    with c_right:
        r_vol = compute_rolling_volatility(port_returns, window=63)
        vol_fig = go.Figure()
        vol_fig.add_trace(
            go.Scatter(
                x=r_vol.index,
                y=r_vol.values * 100.0,
                mode="lines",
                name="Portfolio 63D Vol",
                line={"color": "#A855F7", "width": 2.2},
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
                    line={"color": "#F59E0B", "dash": "dash"},
                )
            )
        vol_fig.update_layout(
            title="63-Day Rolling Annualized Volatility (%)",
            xaxis_title="Date",
            yaxis_title="Volatility (%)",
            height=350,
        )
        st.plotly_chart(vol_fig, width="stretch")

    corr_matrix = asset_returns.corr()
    short_names = [c.replace(".NS", "") for c in corr_matrix.columns]
    corr_fig = px.imshow(
        corr_matrix.to_numpy(),
        x=short_names,
        y=short_names,
        color_continuous_scale="RdBu_r",
        zmin=-1.0,
        zmax=1.0,
        title="NSE Universe Pairwise Daily Return Correlation Matrix",
        height=520,
    )
    st.plotly_chart(corr_fig, width="stretch")


def _render_factor_ic_tab(
    stock_prices: pd.DataFrame,
    fundamentals: pd.DataFrame,
) -> None:
    st.subheader("Cross-Sectional Factor Efficacy — Spearman Rank IC & ICIR")
    st.caption(
        "Evaluates predictive Spearman rank correlation between strictly causal factor z-scores at date t and subsequent forward stock returns over t → t+H."
    )
    fwd_horizon = st.radio(
        "Forward Evaluation Horizon (Trading Days)",
        options=[21, 63],
        format_func=lambda d: "1-Month (21D)" if d == 21 else "1-Quarter (63D)",
        horizontal=True,
        index=1,
    )
    ic_report = compute_factor_ic_report(
        prices=stock_prices,
        fundamentals=fundamentals if not fundamentals.empty else None,
        forward_days=int(fwd_horizon),
        step_days=21,
        lookback_days=252,
    )
    st.dataframe(
        ic_report.summary.style.format(
            {
                "Mean Rank IC": "{:+.3f}",
                "IC Std": "{:.3f}",
                "ICIR": "{:+.2f}",
                "Positive IC %": "{:.1%}",
            },
            na_rep="N/A",
        ),
        width="stretch",
        hide_index=True,
    )

    ic_bar = px.bar(
        ic_report.summary,
        x="Factor",
        y="ICIR",
        color="Mean Rank IC",
        color_continuous_scale="RdYlGn",
        color_continuous_midpoint=0.0,
        title=f"Factor Information Coefficient Information Ratio (ICIR — {fwd_horizon}D Horizon)",
        height=360,
    )
    st.plotly_chart(ic_bar, width="stretch")

    if not ic_report.ic_timeseries.empty:
        cum_ic = ic_report.ic_timeseries.fillna(0.0).cumsum()
        cum_fig = go.Figure()
        for col in cum_ic.columns:
            cum_fig.add_trace(
                go.Scatter(
                    x=cum_ic.index,
                    y=cum_ic[col],
                    mode="lines",
                    name=col.replace("_", " ").title(),
                    line={"width": 2.8 if col == "composite" else 1.8},
                )
            )
        cum_fig.update_layout(
            title=f"Cumulative Rank IC Trajectory ({fwd_horizon}D Forward Returns)",
            xaxis_title="Signal Date",
            yaxis_title="Cumulative Spearman Rank IC",
            hovermode="x unified",
            height=400,
        )
        st.plotly_chart(cum_fig, width="stretch")


def _render_audit_tab(
    stock_prices: pd.DataFrame,
    status_df: pd.DataFrame,
    cost_model: IndianTransactionCostModel,
) -> None:
    st.warning(SURVIVORSHIP_BIAS_NOTICE)
    audit = audit_price_series(stock_prices, jump_threshold=0.30)

    a1, a2, a3 = st.columns(3)
    a1.metric("Tickers Audited", audit.total_tickers)
    a2.metric("Trading Days Loaded", audit.total_trading_days)
    a3.metric("Extreme Daily Moves (>=30%)", len(audit.anomalies))

    st.subheader("Indian Delivery Equity Transaction Cost Model")
    cost_df = pd.DataFrame(
        [
            {"Component": "Brokerage", "Buy (bps)": cost_model.brokerage_bps, "Sell (bps)": cost_model.brokerage_bps},
            {"Component": "Securities Transaction Tax (STT)", "Buy (bps)": cost_model.stt_bps, "Sell (bps)": cost_model.stt_bps},
            {"Component": "Exchange + SEBI + GST", "Buy (bps)": cost_model.exchange_sebi_gst_bps, "Sell (bps)": cost_model.exchange_sebi_gst_bps},
            {"Component": "Stamp Duty", "Buy (bps)": cost_model.stamp_duty_buy_bps, "Sell (bps)": 0.0},
            {"Component": "Market Impact / Slippage", "Buy (bps)": cost_model.slippage_bps, "Sell (bps)": cost_model.slippage_bps},
            {
                "Component": "Total Effective Cost",
                "Buy (bps)": cost_model.buy_cost_rate * 10000.0,
                "Sell (bps)": cost_model.sell_cost_rate * 10000.0,
            },
        ]
    )
    st.dataframe(cost_df, width="stretch", hide_index=True)

    if audit.anomalies:
        st.subheader("Corporate Action / Extreme Return Flags")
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

    st.subheader("SQLite Local Market Cache Status")
    st.dataframe(status_df, width="stretch", hide_index=True)


def main() -> None:
    st.set_page_config(
        page_title="NSE Quant Portfolio & Risk Engine",
        page_icon="📈",
        layout="wide",
    )
    st.title("NSE Quantitative Portfolio Optimization & Risk Analytics Engine")
    st.caption(
        "Multi-Factor Backtesting & Rank IC | Ledoit-Wolf Markowitz, Black-Litterman & RMT-HRP | "
        "GARCH(1,1), Hurst, Kalman & EM Regimes | Gaussian & Student-t Cholesky Monte Carlo VaR"
    )

    with st.sidebar:
        st.header("Universe & Backtest Controls")
        selected_tickers = st.multiselect(
            "NSE Equity Universe (.NS)",
            options=list(DEFAULT_NSE_UNIVERSE),
            default=list(DEFAULT_NSE_UNIVERSE[:20]),
        )
        custom_input = st.text_input("Add Custom NSE Tickers (comma-separated)", value="")
        if custom_input.strip():
            extras = [normalize_ticker(x) for x in custom_input.split(",") if x.strip()]
            selected_tickers = list(dict.fromkeys([*selected_tickers, *extras]))

        years_window = st.slider("Historical Window (Years)", min_value=3, max_value=10, value=7)
        start_date, end_date = default_date_window(years=years_window)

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
            "Rebalance Frequency",
            options=["Q", "M"],
            format_func=lambda x: "Quarterly" if x == "Q" else "Monthly",
            horizontal=True,
        )
        top_n = st.slider(
            "Top-N Factor Holdings",
            min_value=5,
            max_value=min(20, max(5, len(selected_tickers))),
            value=min(10, max(5, len(selected_tickers))),
        )
        weighting_method = st.selectbox(
            "Factor Portfolio Weighting",
            options=["equal", "rank", "inverse_volatility", "min_variance", "max_sharpe", "risk_parity"],
            index=0,
        )
        max_weight = st.slider("Single-Stock Weight Cap (%)", min_value=10, max_value=40, value=15) / 100.0
        risk_free_rate = st.slider("India Risk-Free Rate (%)", min_value=4.0, max_value=9.0, value=6.5, step=0.25) / 100.0

        use_ledoit_wolf = st.checkbox("Use Analytical Ledoit-Wolf Shrinkage", value=True)
        enable_vol_target = st.checkbox("Enable Causal Volatility Targeting", value=False)
        target_vol: float | None = None
        if enable_vol_target:
            target_vol = st.slider("Target Annualized Volatility (%)", min_value=8, max_value=20, value=12) / 100.0

        st.divider()
        st.header("Indian Transaction Costs (bps)")
        brokerage_bps = st.number_input("Brokerage (bps)", min_value=0.0, max_value=50.0, value=3.0, step=0.5)
        stt_bps = st.number_input("STT Delivery (bps)", min_value=0.0, max_value=50.0, value=10.0, step=1.0)
        slippage_bps = st.number_input("Slippage (bps)", min_value=0.0, max_value=50.0, value=5.0, step=1.0)

        st.divider()
        st.header("Monte Carlo VaR Settings")
        horizon_days = st.selectbox("VaR Horizon (Trading Days)", options=[1, 5, 10, 21], index=0)
        n_simulations = st.select_slider("Monte Carlo Paths", options=[2500, 5000, 10000, 25000], value=10000)
        student_t_df = st.slider("Student-t Tail Degrees of Freedom", min_value=3, max_value=15, value=5)

        refresh_clicked = st.button("Refresh SQLite Cache from Yahoo Finance", width="stretch")

    if len(selected_tickers) < 5:
        st.error("Select at least 5 NSE tickers to run multi-factor backtests and optimization.")
        return

    if refresh_clicked:
        load_market_dataset.clear()

    with st.spinner("Loading NSE OHLCV prices and fundamentals from SQLite cache / Yahoo Finance..."):
        stock_prices, benchmark_prices, fundamentals, status_df = load_market_dataset(
            tickers=tuple(selected_tickers),
            start_date=start_date,
            end_date=end_date,
            force_refresh=refresh_clicked,
        )

    if stock_prices.empty or stock_prices.shape[0] < 270:
        st.error("Insufficient price history retrieved. Check network access or widen the date window.")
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

    tab1, tab2, tab3, tab4, tab5, tab6, tab7, tab8 = st.tabs(
        [
            "Factor Backtest",
            "Markowitz & Walk-Forward",
            "Black-Litterman Views",
            "HRP & Random Matrix Theory",
            "Tail Risk, Student-t VaR & Stress",
            "Stochastic Stock & Trend Lab",
            "Factor Efficacy (Rank IC)",
            "Data Audit & Methodology",
        ]
    )

    with tab1:
        _render_backtest_tab(strategy_results, primary_strategy)
    with tab2:
        optimized_weights = _render_optimizer_tab(
            stock_prices=stock_prices,
            benchmark_prices=benchmark_prices,
            max_weight=max_weight,
            risk_free_rate=risk_free_rate,
            use_ledoit_wolf=use_ledoit_wolf,
            base_cfg=base_cfg,
        )
    with tab3:
        bl_weights = _render_black_litterman_tab(
            stock_prices=stock_prices,
            benchmark_prices=benchmark_prices,
            latest_snapshot=strategy_results[primary_strategy].latest_factor_snapshot,
            max_weight=max_weight,
            risk_free_rate=risk_free_rate,
            use_ledoit_wolf=use_ledoit_wolf,
        )
        optimized_weights["Black-Litterman Posterior"] = bl_weights
    with tab4:
        hrp_weights = _render_hrp_rmt_tab(
            stock_prices=stock_prices,
            optimized_weights=optimized_weights,
            max_weight=max_weight,
            risk_free_rate=risk_free_rate,
        )
        optimized_weights["Hierarchical Risk Parity (HRP)"] = hrp_weights
    with tab5:
        _render_risk_tab(
            stock_prices=stock_prices,
            benchmark_prices=benchmark_prices,
            optimized_weights=optimized_weights,
            primary_backtest=strategy_results[primary_strategy],
            horizon_days=int(horizon_days),
            n_simulations=int(n_simulations),
            student_t_df=float(student_t_df),
        )
    with tab6:
        _render_stochastic_trend_tab(stock_prices=stock_prices)
    with tab7:
        _render_factor_ic_tab(stock_prices=stock_prices, fundamentals=fundamentals)
    with tab8:
        _render_audit_tab(stock_prices, status_df, cost_model)


if __name__ == "__main__":
    main()
