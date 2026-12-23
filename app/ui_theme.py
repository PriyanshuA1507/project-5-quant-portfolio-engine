from __future__ import annotations

from dataclasses import dataclass
from html import escape

import plotly.graph_objects as go
import streamlit as st

GROWW_MINT = "#00D09C"
GROWW_CORAL = "#EB5B3C"
GROWW_INDIGO = "#5367FF"
GROWW_AMBER = "#F5A623"
GROWW_PURPLE = "#A78BFA"
GROWW_SKY = "#38BDF8"
GROWW_BG = "#121417"
GROWW_CARD = "#1B1F24"
GROWW_BORDER = "#2A3038"
GROWW_TEXT = "#F4F6F9"
GROWW_MUTED = "#9AA4B2"

GROWW_COLORWAY: tuple[str, ...] = (
    GROWW_MINT,
    GROWW_INDIGO,
    GROWW_AMBER,
    GROWW_PURPLE,
    GROWW_SKY,
    GROWW_CORAL,
    "#10B981",
    "#EC4899",
)


@dataclass(frozen=True)
class KPICardData:
    label: str
    value: str
    delta: str = ""
    delta_tone: str = "neutral"
    subtitle: str = ""


def inject_groww_styles() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@500;600&family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

        html, body, [class*="css"] {
            font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
            color: #F4F6F9;
        }

        .stApp {
            background-color: #121417;
        }

        .block-container {
            padding-top: 1.4rem;
            padding-bottom: 3rem;
            max-width: 1380px;
        }

        section[data-testid="stSidebar"] {
            background-color: #16191E;
            border-right: 1px solid #262C34;
        }

        section[data-testid="stSidebar"] .stMarkdown h2,
        section[data-testid="stSidebar"] .stMarkdown h3 {
            color: #F4F6F9;
            font-size: 0.95rem;
            font-weight: 700;
            letter-spacing: 0.02em;
        }

        .groww-hero {
            background: linear-gradient(135deg, #1B1F24 0%, #162222 100%);
            border: 1px solid #2A3038;
            border-radius: 16px;
            padding: 22px 26px;
            margin-bottom: 18px;
            display: flex;
            flex-wrap: wrap;
            justify-content: space-between;
            align-items: center;
            gap: 16px;
        }

        .groww-brand-row {
            display: flex;
            align-items: center;
            gap: 12px;
            margin-bottom: 6px;
        }

        .groww-logo-dot {
            width: 34px;
            height: 34px;
            border-radius: 50%;
            background: linear-gradient(135deg, #00D09C 0%, #5367FF 100%);
            display: inline-flex;
            align-items: center;
            justify-content: center;
            font-weight: 800;
            font-size: 15px;
            color: #0E1114;
            box-shadow: 0 0 18px rgba(0, 208, 156, 0.28);
        }

        .groww-hero-title {
            font-size: 1.55rem;
            font-weight: 800;
            color: #F4F6F9;
            margin: 0;
            letter-spacing: -0.02em;
        }

        .groww-hero-sub {
            font-size: 0.9rem;
            color: #9AA4B2;
            margin: 0;
            line-height: 1.45;
        }

        .groww-pill-group {
            display: flex;
            flex-wrap: wrap;
            gap: 8px;
        }

        .groww-pill {
            background: #22272E;
            border: 1px solid #2F3640;
            color: #D5DDE7;
            padding: 6px 12px;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            font-variant-numeric: tabular-nums;
        }

        .groww-pill-mint {
            background: rgba(0, 208, 156, 0.14);
            border: 1px solid rgba(0, 208, 156, 0.35);
            color: #00D09C;
        }

        .groww-pill-coral {
            background: rgba(235, 91, 60, 0.14);
            border: 1px solid rgba(235, 91, 60, 0.35);
            color: #EB5B3C;
        }

        .groww-pill-indigo {
            background: rgba(83, 103, 255, 0.14);
            border: 1px solid rgba(83, 103, 255, 0.35);
            color: #8A9BFF;
        }

        .groww-kpi-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(195px, 1fr));
            gap: 14px;
            margin: 12px 0 18px 0;
        }

        .groww-kpi-card {
            background: #1B1F24;
            border: 1px solid #2A3038;
            border-radius: 14px;
            padding: 16px 18px;
            transition: border-color 0.2s ease, transform 0.2s ease;
        }

        .groww-kpi-card:hover {
            border-color: #3D4652;
            transform: translateY(-1px);
        }

        .groww-kpi-label {
            font-size: 0.75rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: #9AA4B2;
            margin-bottom: 8px;
        }

        .groww-kpi-value-row {
            display: flex;
            align-items: baseline;
            justify-content: space-between;
            gap: 8px;
            flex-wrap: wrap;
        }

        .groww-kpi-value {
            font-family: 'JetBrains Mono', monospace;
            font-size: 1.48rem;
            font-weight: 600;
            color: #F4F6F9;
            font-variant-numeric: tabular-nums;
            line-height: 1.15;
        }

        .groww-delta {
            font-size: 0.76rem;
            font-weight: 700;
            padding: 3px 8px;
            border-radius: 999px;
            font-variant-numeric: tabular-nums;
        }

        .groww-delta-pos {
            background: rgba(0, 208, 156, 0.14);
            color: #00D09C;
        }

        .groww-delta-neg {
            background: rgba(235, 91, 60, 0.15);
            color: #EB5B3C;
        }

        .groww-delta-neutral {
            background: #252B33;
            color: #B7C0CD;
        }

        .groww-kpi-sub {
            font-size: 0.76rem;
            color: #8490A0;
            margin-top: 8px;
            line-height: 1.35;
        }

        .groww-callout {
            border-radius: 14px;
            padding: 14px 18px;
            margin: 8px 0 18px 0;
            border: 1px solid #2A3038;
            background: #1B1F24;
        }

        .groww-callout-mint {
            border-left: 4px solid #00D09C;
            background: linear-gradient(90deg, rgba(0, 208, 156, 0.08) 0%, #1B1F24 45%);
        }

        .groww-callout-indigo {
            border-left: 4px solid #5367FF;
            background: linear-gradient(90deg, rgba(83, 103, 255, 0.09) 0%, #1B1F24 45%);
        }

        .groww-callout-amber {
            border-left: 4px solid #F5A623;
            background: linear-gradient(90deg, rgba(245, 166, 35, 0.08) 0%, #1B1F24 45%);
        }

        .groww-callout-coral {
            border-left: 4px solid #EB5B3C;
            background: linear-gradient(90deg, rgba(235, 91, 60, 0.09) 0%, #1B1F24 45%);
        }

        .groww-callout-title {
            font-size: 0.84rem;
            font-weight: 700;
            color: #F4F6F9;
            margin-bottom: 4px;
        }

        .groww-callout-body {
            font-size: 0.85rem;
            color: #C3CCD8;
            line-height: 1.5;
            margin: 0;
        }

        .groww-section-title {
            font-size: 1.08rem;
            font-weight: 700;
            color: #F4F6F9;
            margin: 18px 0 4px 0;
            letter-spacing: -0.01em;
        }

        .groww-section-desc {
            font-size: 0.84rem;
            color: #9AA4B2;
            margin: 0 0 12px 0;
        }

        .groww-pulse-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
            gap: 12px;
            margin-bottom: 18px;
        }

        .groww-pulse-card {
            background: #1B1F24;
            border: 1px solid #2A3038;
            border-radius: 12px;
            padding: 12px 15px;
        }

        .groww-pulse-top {
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 6px;
        }

        .groww-pulse-tag {
            font-size: 0.69rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: #9AA4B2;
        }

        .groww-pulse-ticker {
            font-size: 0.98rem;
            font-weight: 700;
            color: #F4F6F9;
        }

        .groww-pulse-price {
            font-family: 'JetBrains Mono', monospace;
            font-size: 1.08rem;
            font-weight: 600;
            color: #F4F6F9;
            margin-top: 2px;
        }

        .groww-stock-header {
            background: #1B1F24;
            border: 1px solid #2A3038;
            border-radius: 16px;
            padding: 20px 24px;
            margin: 10px 0 18px 0;
        }

        .groww-stock-top {
            display: flex;
            flex-wrap: wrap;
            justify-content: space-between;
            align-items: center;
            gap: 14px;
            margin-bottom: 14px;
        }

        .groww-stock-name {
            font-size: 1.45rem;
            font-weight: 800;
            color: #F4F6F9;
            margin: 0;
        }

        .groww-stock-price-big {
            font-family: 'JetBrains Mono', monospace;
            font-size: 1.75rem;
            font-weight: 700;
            color: #F4F6F9;
        }

        .groww-range-wrap {
            margin-top: 8px;
        }

        .groww-range-labels {
            display: flex;
            justify-content: space-between;
            font-size: 0.76rem;
            color: #9AA4B2;
            margin-bottom: 5px;
            font-family: 'JetBrains Mono', monospace;
        }

        .groww-range-track {
            position: relative;
            height: 7px;
            border-radius: 999px;
            background: linear-gradient(90deg, #EB5B3C 0%, #F5A623 50%, #00D09C 100%);
        }

        .groww-range-marker {
            position: absolute;
            top: -4px;
            width: 15px;
            height: 15px;
            border-radius: 50%;
            background: #F4F6F9;
            border: 3px solid #121417;
            transform: translateX(-50%);
            box-shadow: 0 0 8px rgba(0, 0, 0, 0.65);
        }

        .stTabs [data-baseweb="tab-list"] {
            gap: 6px;
            background: #16191E;
            padding: 6px;
            border-radius: 12px;
            border: 1px solid #262C34;
            overflow-x: auto;
        }

        .stTabs [data-baseweb="tab"] {
            height: 40px;
            border-radius: 9px;
            padding: 0 14px;
            font-weight: 600;
            font-size: 0.84rem;
            color: #9AA4B2;
            background: transparent;
        }

        .stTabs [aria-selected="true"] {
            background: rgba(0, 208, 156, 0.14) !important;
            color: #00D09C !important;
            border: 1px solid rgba(0, 208, 156, 0.35);
        }

        .stTabs [data-baseweb="tab-highlight"] {
            display: none;
        }

        .stDownloadButton button {
            background-color: #1B1F24;
            border: 1px solid #2F3640;
            color: #F4F6F9;
            border-radius: 10px;
            font-weight: 600;
        }

        .stDownloadButton button:hover {
            border-color: #00D09C;
            color: #00D09C;
        }

        div[data-testid="stDataFrame"] {
            border: 1px solid #2A3038;
            border-radius: 12px;
            overflow: hidden;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_hero_header(
    n_stocks: int,
    start_date: str,
    end_date: str,
    rebalance_label: str,
    nifty_cagr_text: str,
    primary_strategy_name: str,
    primary_cagr_text: str,
) -> None:
    st.markdown(
        f"""
        <div class="groww-hero">
            <div>
                <div class="groww-brand-row">
                    <span class="groww-logo-dot">Q</span>
                    <h1 class="groww-hero-title">NSE QuantPulse Studio</h1>
                </div>
                <p class="groww-hero-sub">
                    Institutional Indian Equity Research, Multi-Factor Backtesting, Bayesian &amp; HRP Portfolio Construction,
                    and Stochastic Volatility Analytics — built for clear, data-backed investment decisions.
                </p>
            </div>
            <div class="groww-pill-group">
                <span class="groww-pill">{n_stocks} NSE Leaders (.NS)</span>
                <span class="groww-pill">{escape(start_date)} → {escape(end_date)}</span>
                <span class="groww-pill groww-pill-indigo">{escape(rebalance_label)} Rebalance</span>
                <span class="groww-pill groww-pill-mint">{escape(primary_strategy_name)}: {escape(primary_cagr_text)}</span>
                <span class="groww-pill">Nifty 50: {escape(nifty_cagr_text)}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_grid(cards: list[KPICardData]) -> None:
    parts: list[str] = ['<div class="groww-kpi-grid">']
    for card in cards:
        tone_class = "groww-delta-neutral"
        if card.delta_tone == "pos":
            tone_class = "groww-delta-pos"
        elif card.delta_tone == "neg":
            tone_class = "groww-delta-neg"
        delta_html = (
            f'<span class="groww-delta {tone_class}">{escape(card.delta)}</span>'
            if card.delta
            else ""
        )
        sub_html = f'<div class="groww-kpi-sub">{escape(card.subtitle)}</div>' if card.subtitle else ""
        parts.append(
            f"""
            <div class="groww-kpi-card">
                <div class="groww-kpi-label">{escape(card.label)}</div>
                <div class="groww-kpi-value-row">
                    <span class="groww-kpi-value">{escape(card.value)}</span>
                    {delta_html}
                </div>
                {sub_html}
            </div>
            """
        )
    parts.append("</div>")
    st.markdown("".join(parts), unsafe_allow_html=True)


def render_insight_callout(title: str, body: str, tone: str = "mint") -> None:
    tone_map = {
        "mint": "groww-callout-mint",
        "indigo": "groww-callout-indigo",
        "amber": "groww-callout-amber",
        "coral": "groww-callout-coral",
    }
    cls = tone_map.get(tone, "groww-callout-mint")
    st.markdown(
        f"""
        <div class="groww-callout {cls}">
            <div class="groww-callout-title">{escape(title)}</div>
            <p class="groww-callout-body">{escape(body)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_section_header(title: str, description: str) -> None:
    st.markdown(
        f"""
        <div class="groww-section-title">{escape(title)}</div>
        <p class="groww-section-desc">{escape(description)}</p>
        """,
        unsafe_allow_html=True,
    )


def render_market_pulse_strip(items: list[dict[str, str]]) -> None:
    cards_html: list[str] = ['<div class="groww-pulse-grid">']
    for item in items:
        tone = "groww-delta-pos" if item.get("tone") == "pos" else ("groww-delta-neg" if item.get("tone") == "neg" else "groww-delta-neutral")
        cards_html.append(
            f"""
            <div class="groww-pulse-card">
                <div class="groww-pulse-top">
                    <span class="groww-pulse-tag">{escape(item["tag"])}</span>
                    <span class="groww-delta {tone}">{escape(item["badge"])}</span>
                </div>
                <div class="groww-pulse-ticker">{escape(item["title"])}</div>
                <div class="groww-pulse-price">{escape(item["value"])}</div>
                <div class="groww-kpi-sub">{escape(item["sub"])}</div>
            </div>
            """
        )
    cards_html.append("</div>")
    st.markdown("".join(cards_html), unsafe_allow_html=True)


def render_stock_header_card(
    ticker: str,
    sector: str,
    latest_price: float,
    return_1y: float | None,
    cagr_full: float,
    trend_signal: str,
    fractal_regime: str,
    low_52w: float,
    high_52w: float,
) -> None:
    ret_1y_text = f"{return_1y * 100.0:+.2f}% (1Y)" if return_1y is not None else "N/A (1Y)"
    ret_tone = "groww-delta-pos" if (return_1y or 0.0) >= 0.0 else "groww-delta-neg"
    trend_tone = "groww-pill-mint" if "Up" in trend_signal or "Bullish" in trend_signal else "groww-pill-coral"
    span = max(high_52w - low_52w, 1e-6)
    pct_pos = min(max(((latest_price - low_52w) / span) * 100.0, 2.0), 98.0)

    st.markdown(
        f"""
        <div class="groww-stock-header">
            <div class="groww-stock-top">
                <div>
                    <div class="groww-pill-group" style="margin-bottom: 6px;">
                        <span class="groww-pill groww-pill-indigo">NSE · {escape(sector)}</span>
                        <span class="groww-pill {trend_tone}">{escape(trend_signal)}</span>
                        <span class="groww-pill">{escape(fractal_regime)}</span>
                    </div>
                    <h2 class="groww-stock-name">{escape(ticker.replace(".NS", ""))}</h2>
                </div>
                <div style="text-align: right;">
                    <div class="groww-stock-price-big">₹{latest_price:,.2f}</div>
                    <div style="margin-top: 4px;">
                        <span class="groww-delta {ret_tone}">{escape(ret_1y_text)}</span>
                        <span class="groww-delta groww-delta-neutral" style="margin-left: 6px;">{cagr_full * 100.0:+.2f}% Full CAGR</span>
                    </div>
                </div>
            </div>
            <div class="groww-range-wrap">
                <div class="groww-range-labels">
                    <span>52W Low: ₹{low_52w:,.2f}</span>
                    <span>Current Position ({pct_pos:.0f}% of 52W Range)</span>
                    <span>52W High: ₹{high_52w:,.2f}</span>
                </div>
                <div class="groww-range-track">
                    <div class="groww-range-marker" style="left: {pct_pos:.1f}%;"></div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_glossary_expander(title: str, items: list[tuple[str, str]]) -> None:
    with st.expander(title, expanded=False):
        for term, explanation in items:
            st.markdown(f"**{term}:** {explanation}")


def apply_groww_plotly_theme(
    fig: go.Figure,
    title: str,
    xaxis_title: str = "",
    yaxis_title: str = "",
    height: int = 400,
    show_range_selector: bool = False,
) -> go.Figure:
    fig.update_layout(
        title={
            "text": title,
            "font": {"family": "Plus Jakarta Sans, sans-serif", "size": 15, "color": GROWW_TEXT},
            "x": 0.01,
            "xanchor": "left",
        },
        paper_bgcolor=GROWW_CARD,
        plot_bgcolor=GROWW_CARD,
        font={"family": "Plus Jakarta Sans, sans-serif", "color": GROWW_MUTED, "size": 12},
        colorway=list(GROWW_COLORWAY),
        height=height,
        margin={"l": 50, "r": 24, "t": 62, "b": 46},
        hovermode="x unified",
        hoverlabel={
            "bgcolor": "#111418",
            "bordercolor": "#343C47",
            "font": {"family": "JetBrains Mono, monospace", "size": 12, "color": GROWW_TEXT},
        },
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "right",
            "x": 1.0,
            "bgcolor": "rgba(0,0,0,0)",
            "font": {"size": 11, "color": "#CFD6E0"},
        },
        xaxis={
            "title": xaxis_title,
            "showgrid": False,
            "zeroline": False,
            "linecolor": GROWW_BORDER,
            "tickfont": {"color": GROWW_MUTED},
        },
        yaxis={
            "title": yaxis_title,
            "showgrid": True,
            "gridcolor": "#242A32",
            "zeroline": False,
            "linecolor": GROWW_BORDER,
            "tickfont": {"color": GROWW_MUTED},
        },
    )
    if show_range_selector:
        fig.update_xaxes(
            rangeselector={
                "bgcolor": "#22272E",
                "activecolor": GROWW_MINT,
                "font": {"color": GROWW_TEXT, "size": 11},
                "buttons": [
                    {"count": 6, "label": "6M", "step": "month", "stepmode": "backward"},
                    {"count": 1, "label": "1Y", "step": "year", "stepmode": "backward"},
                    {"count": 3, "label": "3Y", "step": "year", "stepmode": "backward"},
                    {"count": 5, "label": "5Y", "step": "year", "stepmode": "backward"},
                    {"step": "all", "label": "ALL"},
                ],
            }
        )
    return fig
