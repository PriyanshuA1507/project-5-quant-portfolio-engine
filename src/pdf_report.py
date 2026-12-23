from __future__ import annotations

import io
from datetime import date

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages

from src.attribution import BrinsonAttributionResult, NeweyWestAlphaResult
from src.backtester import BacktestResult
from src.data_loader import SECTOR_MAP, SURVIVORSHIP_BIAS_NOTICE
from src.risk_analytics import MonteCarloVaRResult, compute_drawdown_metrics


def generate_fund_factsheet_pdf(
    strategy_name: str,
    backtest_result: BacktestResult,
    mc_gaussian: MonteCarloVaRResult,
    mc_student_t: MonteCarloVaRResult,
    brinson: BrinsonAttributionResult | None = None,
    hac_alpha: NeweyWestAlphaResult | None = None,
    as_of_date: str | None = None,
) -> bytes:
    buf = io.BytesIO()
    report_date = as_of_date or date.today().isoformat()
    ns = backtest_result.net_summary
    gs = backtest_result.gross_summary
    bs = backtest_result.benchmark_summary

    with PdfPages(buf) as pdf:
        fig1 = plt.figure(figsize=(8.27, 11.69), dpi=150)
        fig1.patch.set_facecolor("#FFFFFF")

        fig1.text(0.06, 0.955, "NSE QUANTPULSE STUDIO — INSTITUTIONAL FACT SHEET", fontsize=14, fontweight="bold", color="#0F172A")
        fig1.text(
            0.06,
            0.935,
            f"Strategy: {strategy_name}   |   Benchmark: Nifty 50 (^NSEI)   |   Generated: {report_date}",
            fontsize=9,
            color="#475569",
        )
        fig1.add_artist(plt.Line2D([0.06, 0.94], [0.923, 0.923], color="#00B386", linewidth=2.0))

        kpi_items = [
            ("Net CAGR", f"{ns.cagr:.2%}"),
            ("Gross CAGR", f"{gs.cagr:.2%}"),
            ("Ann. Volatility", f"{ns.annualized_volatility:.2%}"),
            ("Sharpe Ratio", f"{ns.sharpe_ratio:.2f}"),
            ("Sortino Ratio", f"{ns.sortino_ratio:.2f}"),
            ("Max Drawdown", f"{ns.max_drawdown:.2%}"),
        ]
        for idx, (lbl, val) in enumerate(kpi_items):
            x_left = 0.06 + idx * 0.148
            rect = plt.Rectangle((x_left, 0.855), 0.138, 0.055, facecolor="#F8FAFC", edgecolor="#CBD5E1", linewidth=0.8, transform=fig1.transFigure)
            fig1.add_artist(rect)
            fig1.text(x_left + 0.01, 0.893, lbl, fontsize=7.5, color="#64748B", fontweight="bold")
            fig1.text(x_left + 0.01, 0.866, val, fontsize=11, color="#0F172A", fontweight="bold")

        ax1 = fig1.add_axes([0.08, 0.56, 0.86, 0.255])
        ax1.plot(backtest_result.net_equity_curve.index, backtest_result.net_equity_curve.values * 100.0, color="#00B386", linewidth=2.0, label=f"{strategy_name} (Net)")
        ax1.plot(backtest_result.gross_equity_curve.index, backtest_result.gross_equity_curve.values * 100.0, color="#5367FF", linewidth=1.2, linestyle=":", label="Gross (Before Costs)")
        if backtest_result.benchmark_equity_curve is not None:
            ax1.plot(backtest_result.benchmark_equity_curve.index, backtest_result.benchmark_equity_curve.values * 100.0, color="#F59E0B", linewidth=1.6, linestyle="--", label="Nifty 50 (^NSEI)")
        ax1.set_title("Cumulative Growth of INR 100 (Net of Indian Delivery Costs)", fontsize=10, fontweight="bold", loc="left", pad=8)
        ax1.set_ylabel("Indexed Value (INR)", fontsize=8.5)
        ax1.grid(True, linestyle="--", alpha=0.35)
        ax1.legend(loc="upper left", fontsize=8, frameon=True)
        ax1.tick_params(labelsize=8)

        ax2 = fig1.add_axes([0.08, 0.34, 0.86, 0.165])
        dd_p = compute_drawdown_metrics(backtest_result.net_returns)
        ax2.fill_between(dd_p.underwater_series.index, dd_p.underwater_series.values * 100.0, 0.0, color="#EF4444", alpha=0.25)
        ax2.plot(dd_p.underwater_series.index, dd_p.underwater_series.values * 100.0, color="#DC2626", linewidth=1.4, label=strategy_name)
        if backtest_result.benchmark_returns is not None:
            dd_b = compute_drawdown_metrics(backtest_result.benchmark_returns)
            ax2.plot(dd_b.underwater_series.index, dd_b.underwater_series.values * 100.0, color="#F59E0B", linewidth=1.2, linestyle="--", label="Nifty 50")
        ax2.set_title("Underwater Drawdown Profile (%)", fontsize=10, fontweight="bold", loc="left", pad=6)
        ax2.set_ylabel("Drawdown (%)", fontsize=8.5)
        ax2.grid(True, linestyle="--", alpha=0.35)
        ax2.legend(loc="lower left", fontsize=8)
        ax2.tick_params(labelsize=8)

        ax3 = fig1.add_axes([0.06, 0.06, 0.88, 0.22])
        ax3.axis("off")
        table_rows = [
            ["Metric", strategy_name, "Nifty 50 (^NSEI)" if bs is not None else "N/A"],
            ["Net CAGR", f"{ns.cagr:.2%}", f"{bs.cagr:.2%}" if bs is not None else "N/A"],
            ["Annualized Volatility", f"{ns.annualized_volatility:.2%}", f"{bs.annualized_volatility:.2%}" if bs is not None else "N/A"],
            ["Sharpe / Sortino Ratio", f"{ns.sharpe_ratio:.2f} / {ns.sortino_ratio:.2f}", f"{bs.sharpe_ratio:.2f} / {bs.sortino_ratio:.2f}" if bs is not None else "N/A"],
            ["Max Drawdown / Calmar", f"{ns.max_drawdown:.2%} / {ns.calmar_ratio:.2f}", f"{bs.max_drawdown:.2%} / {bs.calmar_ratio:.2f}" if bs is not None else "N/A"],
            ["Beta / Information Ratio", f"{ns.beta:.2f} / {ns.information_ratio:.2f}" if ns.beta is not None and ns.information_ratio is not None else "N/A", "1.00 / 0.00"],
            ["Historical 1D VaR 95% / 99%", f"{ns.var_95_hist:.2%} / {ns.var_99_hist:.2%}", f"{bs.var_95_hist:.2%} / {bs.var_99_hist:.2%}" if bs is not None else "N/A"],
        ]
        tbl = ax3.table(cellText=table_rows[1:], colLabels=table_rows[0], loc="center", cellLoc="center")
        tbl.auto_set_font_size(False)
        tbl.set_fontsize(8.5)
        tbl.scale(1.0, 1.45)
        for (row_i, _), cell in tbl.get_celld().items():
            if row_i == 0:
                cell.set_facecolor("#0F172A")
                cell.set_text_props(color="#FFFFFF", fontweight="bold")
            elif row_i % 2 == 1:
                cell.set_facecolor("#F8FAFC")
        ax3.set_title("Performance & Risk Scorecard Summary", fontsize=10, fontweight="bold", loc="left")

        pdf.savefig(fig1)
        plt.close(fig1)

        fig2 = plt.figure(figsize=(8.27, 11.69), dpi=150)
        fig2.patch.set_facecolor("#FFFFFF")
        fig2.text(0.06, 0.955, "HOLDINGS, ATTRIBUTION & TAIL-RISK ANALYTICS", fontsize=13, fontweight="bold", color="#0F172A")
        fig2.add_artist(plt.Line2D([0.06, 0.94], [0.94, 0.94], color="#5367FF", linewidth=1.8))

        latest_w = backtest_result.weights_history.iloc[-1]
        active_w = latest_w[latest_w > 1e-4].sort_values(ascending=True)

        ax_h = fig2.add_axes([0.08, 0.63, 0.40, 0.27])
        if not active_w.empty:
            ax_h.barh([t.replace(".NS", "") for t in active_w.index], active_w.values * 100.0, color="#00B386")
        ax_h.set_title("Active Holdings Allocation (%)", fontsize=9.5, fontweight="bold", loc="left")
        ax_h.set_xlabel("Weight (%)", fontsize=8)
        ax_h.grid(True, axis="x", linestyle="--", alpha=0.35)
        ax_h.tick_params(labelsize=7.5)

        ax_s = fig2.add_axes([0.55, 0.63, 0.39, 0.27])
        if not active_w.empty:
            sec_s = pd.Series({t: SECTOR_MAP.get(t, "Other") for t in active_w.index})
            sec_w = active_w.groupby(sec_s).sum().sort_values(ascending=True)
            ax_s.barh(sec_w.index, sec_w.values * 100.0, color="#5367FF")
        ax_s.set_title("Sector Exposure Breakdown (%)", fontsize=9.5, fontweight="bold", loc="left")
        ax_s.set_xlabel("Weight (%)", fontsize=8)
        ax_s.grid(True, axis="x", linestyle="--", alpha=0.35)
        ax_s.tick_params(labelsize=7.5)

        ax_var = fig2.add_axes([0.06, 0.36, 0.88, 0.20])
        ax_var.axis("off")
        var_rows = [
            ["Tail-Risk Methodology", "95% VaR", "95% CVaR (ES)", "99% VaR", "99% CVaR (ES)"],
            ["Historical Empirical", f"{ns.var_95_hist:.2%}", f"{ns.cvar_95_hist:.2%}", f"{ns.var_99_hist:.2%}", f"{ns.cvar_99_hist:.2%}"],
            [f"Cholesky MC — Gaussian ({mc_gaussian.n_simulations:,})", f"{mc_gaussian.var_95:.2%}", f"{mc_gaussian.cvar_95:.2%}", f"{mc_gaussian.var_99:.2%}", f"{mc_gaussian.cvar_99:.2%}"],
            [f"Cholesky MC — Student-t ({mc_student_t.n_simulations:,})", f"{mc_student_t.var_95:.2%}", f"{mc_student_t.cvar_95:.2%}", f"{mc_student_t.var_99:.2%}", f"{mc_student_t.cvar_99:.2%}"],
        ]
        vtbl = ax_var.table(cellText=var_rows[1:], colLabels=var_rows[0], loc="center", cellLoc="center")
        vtbl.auto_set_font_size(False)
        vtbl.set_fontsize(8.2)
        vtbl.scale(1.0, 1.55)
        for (row_i, _), cell in vtbl.get_celld().items():
            if row_i == 0:
                cell.set_facecolor("#0F172A")
                cell.set_text_props(color="#FFFFFF", fontweight="bold")
            elif row_i % 2 == 1:
                cell.set_facecolor("#F8FAFC")
        ax_var.set_title("Value-at-Risk & Expected Shortfall Summary (1-Day Horizon)", fontsize=9.5, fontweight="bold", loc="left")

        summary_lines: list[str] = []
        if hac_alpha is not None:
            summary_lines.append(
                f"Newey-West HAC Statistical Alpha: {hac_alpha.annualized_alpha:+.2%}/yr | "
                f"HAC t-Stat: {hac_alpha.hac_t_stat:+.2f} (p = {hac_alpha.p_value:.4f}) | "
                f"Market Beta: {hac_alpha.beta:.2f} | R-Squared: {hac_alpha.r_squared:.1%}"
            )
        if brinson is not None:
            summary_lines.append(
                f"Brinson-Hood-Beebower Attribution (1Y): Active Return {brinson.total_active_return:+.2%} = "
                f"Allocation {brinson.total_allocation_effect:+.2%} + Selection {brinson.total_selection_effect:+.2%} + "
                f"Interaction {brinson.total_interaction_effect:+.2%}"
            )
        if summary_lines:
            fig2.text(0.06, 0.30, "STATISTICAL ALPHA & ATTRIBUTION DIAGNOSTICS", fontsize=9.5, fontweight="bold", color="#0F172A")
            fig2.text(0.06, 0.24, "\n\n".join(summary_lines), fontsize=8.5, color="#334155", wrap=True)

        fig2.text(0.06, 0.145, "METHODOLOGY & SURVIVORSHIP BIAS DISCLOSURE", fontsize=9, fontweight="bold", color="#0F172A")
        fig2.text(0.06, 0.06, SURVIVORSHIP_BIAS_NOTICE, fontsize=7.8, color="#475569", wrap=True)

        pdf.savefig(fig2)
        plt.close(fig2)

    buf.seek(0)
    return buf.getvalue()
