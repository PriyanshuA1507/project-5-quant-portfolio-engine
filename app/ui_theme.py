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
class ThemePalette:
    mode: str
    bg: str
    sidebar_bg: str
    card: str
    card_alt: str
    border: str
    border_hover: str
    text: str
    text_secondary: str
    muted: str
    mint: str
    mint_soft: str
    coral: str
    coral_soft: str
    indigo: str
    indigo_soft: str
    grid: str
    hero_grad: str
    shadow: str
    header_bg: str
    hover_bg: str


DARK_PALETTE = ThemePalette(
    mode="dark",
    bg="#121417",
    sidebar_bg="#14171C",
    card="#1B1F24",
    card_alt="#22272E",
    border="#2A3038",
    border_hover="#3D4652",
    text="#F4F6F9",
    text_secondary="#C3CCD8",
    muted="#9AA4B2",
    mint="#00D09C",
    mint_soft="rgba(0, 208, 156, 0.14)",
    coral="#EB5B3C",
    coral_soft="rgba(235, 91, 60, 0.15)",
    indigo="#5367FF",
    indigo_soft="rgba(83, 103, 255, 0.15)",
    grid="#242A32",
    hero_grad="linear-gradient(135deg, #1B1F24 0%, #162222 100%)",
    shadow="0 4px 16px rgba(0, 0, 0, 0.28)",
    header_bg="rgba(18, 20, 23, 0.92)",
    hover_bg="#111418",
)

LIGHT_PALETTE = ThemePalette(
    mode="light",
    bg="#F6F8FB",
    sidebar_bg="#FFFFFF",
    card="#FFFFFF",
    card_alt="#F1F5F9",
    border="#E2E8F0",
    border_hover="#CBD5E1",
    text="#0F172A",
    text_secondary="#334155",
    muted="#64748B",
    mint="#00B386",
    mint_soft="rgba(0, 179, 134, 0.12)",
    coral="#DC4C31",
    coral_soft="rgba(220, 76, 49, 0.12)",
    indigo="#4456E8",
    indigo_soft="rgba(68, 86, 232, 0.11)",
    grid="#E8EEF5",
    hero_grad="linear-gradient(135deg, #FFFFFF 0%, #ECFDF8 100%)",
    shadow="0 2px 12px rgba(15, 23, 42, 0.06)",
    header_bg="rgba(246, 248, 251, 0.92)",
    hover_bg="#FFFFFF",
)


def get_active_palette() -> ThemePalette:
    mode = st.session_state.get("ui_theme_mode", "dark")
    return LIGHT_PALETTE if mode == "light" else DARK_PALETTE


@dataclass(frozen=True)
class KPICardData:
    label: str
    value: str
    delta: str = ""
    delta_tone: str = "neutral"
    subtitle: str = ""


@dataclass(frozen=True)
class WatchlistItem:
    ticker: str
    sector: str
    price: float
    return_1y: float | None
    low_52w: float
    high_52w: float
    weight: float = 0.0


def _flatten_html(markup: str) -> str:
    return " ".join(line.strip() for line in markup.splitlines() if line.strip())


def inject_groww_styles(mode: str = "dark") -> None:
    p = LIGHT_PALETTE if mode == "light" else DARK_PALETTE
    css = "\n".join(
        line.strip()
        for line in f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@500;600&family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"] {{ font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif; color: {p.text}; }}
.stApp {{ background-color: {p.bg}; color: {p.text}; }}
header[data-testid="stHeader"] {{ background: {p.header_bg}; backdrop-filter: blur(8px); border-bottom: 1px solid {p.border}; }}
.block-container {{ padding-top: 3.8rem !important; padding-bottom: 3rem; max-width: 1380px; }}
section[data-testid="stSidebar"] {{ background-color: {p.sidebar_bg}; border-right: 1px solid {p.border}; }}
section[data-testid="stSidebar"] > div:first-child {{ padding-top: 1.2rem; }}
section[data-testid="stSidebar"] label, section[data-testid="stSidebar"] p, section[data-testid="stSidebar"] span {{ color: {p.text}; }}
section[data-testid="stSidebar"] [data-testid="stExpander"] {{ background-color: {p.card}; border: 1px solid {p.border}; border-radius: 12px; margin-bottom: 10px; overflow: hidden; box-shadow: {p.shadow}; }}
section[data-testid="stSidebar"] [data-testid="stExpander"] summary {{ font-weight: 700; font-size: 0.84rem; color: {p.text}; padding: 10px 12px; }}
section[data-testid="stSidebar"] [data-testid="stExpander"] summary:hover {{ color: {p.mint}; }}
section[data-testid="stSidebar"] [data-baseweb="tag"] {{ background-color: {p.mint_soft} !important; border: 1px solid {p.mint} !important; border-radius: 6px !important; color: {p.mint} !important; font-size: 0.74rem !important; }}
section[data-testid="stSidebar"] [data-baseweb="select"] > div, section[data-testid="stSidebar"] input {{ background-color: {p.card_alt} !important; border-color: {p.border} !important; border-radius: 9px !important; color: {p.text} !important; }}
section[data-testid="stSidebar"] .stButton button {{ background: {p.mint_soft}; border: 1px solid {p.mint}; color: {p.mint}; border-radius: 10px; font-weight: 700; padding: 0.55rem 0.9rem; transition: all 0.2s ease; }}
section[data-testid="stSidebar"] .stButton button:hover {{ background: {p.mint}; color: #FFFFFF; border-color: {p.mint}; }}
div[data-testid="stPlotlyChart"] {{ background: {p.card}; border: 1px solid {p.border}; border-radius: 14px; padding: 6px; box-shadow: {p.shadow}; margin-bottom: 14px; }}
div[data-testid="stDataFrame"] {{ border: 1px solid {p.border}; border-radius: 12px; overflow: hidden; box-shadow: {p.shadow}; }}
div[data-testid="stSegmentedControl"] {{ background: {p.card}; border: 1px solid {p.border}; border-radius: 14px; padding: 6px; box-shadow: {p.shadow}; margin-bottom: 14px; }}
.groww-sb-header {{ background: {p.hero_grad}; border: 1px solid {p.border}; border-radius: 14px; padding: 14px 16px; margin-bottom: 12px; box-shadow: {p.shadow}; }}
.groww-sb-top {{ display: flex; align-items: center; justify-content: space-between; gap: 8px; margin-bottom: 6px; }}
.groww-sb-brand {{ display: flex; align-items: center; gap: 9px; }}
.groww-sb-dot {{ width: 26px; height: 26px; border-radius: 50%; background: linear-gradient(135deg, #00D09C 0%, #5367FF 100%); display: inline-flex; align-items: center; justify-content: center; font-weight: 800; font-size: 12px; color: #FFFFFF; }}
.groww-sb-title {{ font-size: 0.98rem; font-weight: 800; color: {p.text}; letter-spacing: -0.01em; }}
.groww-sb-live {{ font-size: 0.68rem; font-weight: 700; padding: 3px 8px; border-radius: 999px; background: {p.mint_soft}; color: {p.mint}; border: 1px solid {p.mint}; }}
.groww-sb-desc {{ font-size: 0.76rem; color: {p.muted}; line-height: 1.4; margin: 0; }}
.groww-sb-summary {{ background: {p.card}; border: 1px solid {p.border}; border-radius: 12px; padding: 12px 14px; margin: 10px 0 12px 0; box-shadow: {p.shadow}; }}
.groww-sb-summary-title {{ font-size: 0.7rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.06em; color: {p.muted}; margin-bottom: 8px; }}
.groww-sb-summary-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 6px 10px; font-size: 0.77rem; }}
.groww-sb-kv-k {{ color: {p.muted}; }}
.groww-sb-kv-v {{ color: {p.text}; font-weight: 700; font-family: 'JetBrains Mono', monospace; text-align: right; }}
.groww-hero {{ background: {p.hero_grad}; border: 1px solid {p.border}; border-radius: 16px; padding: 20px 24px; margin-top: 6px; margin-bottom: 14px; display: flex; flex-direction: column; gap: 12px; box-shadow: {p.shadow}; }}
.groww-brand-row {{ display: flex; align-items: center; gap: 12px; margin-bottom: 4px; }}
.groww-logo-dot {{ width: 34px; height: 34px; flex-shrink: 0; border-radius: 50%; background: linear-gradient(135deg, #00D09C 0%, #5367FF 100%); display: inline-flex; align-items: center; justify-content: center; font-weight: 800; font-size: 15px; color: #FFFFFF; box-shadow: 0 0 16px rgba(0, 208, 156, 0.25); }}
.groww-hero-title {{ font-size: 1.48rem; font-weight: 800; color: {p.text}; margin: 0; line-height: 1.2; letter-spacing: -0.02em; }}
.groww-hero-sub {{ font-size: 0.88rem; color: {p.muted}; margin: 0; line-height: 1.45; }}
.groww-pill-group {{ display: flex; flex-wrap: wrap; gap: 8px; }}
.groww-pill {{ background: {p.card_alt}; border: 1px solid {p.border}; color: {p.text_secondary}; padding: 5px 12px; border-radius: 999px; font-size: 0.77rem; font-weight: 600; font-variant-numeric: tabular-nums; }}
.groww-pill-mint {{ background: {p.mint_soft}; border: 1px solid {p.mint}; color: {p.mint}; }}
.groww-pill-coral {{ background: {p.coral_soft}; border: 1px solid {p.coral}; color: {p.coral}; }}
.groww-pill-indigo {{ background: {p.indigo_soft}; border: 1px solid {p.indigo}; color: {p.indigo}; }}
.groww-kpi-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(195px, 1fr)); gap: 14px; margin: 8px 0 16px 0; }}
.groww-kpi-card {{ background: {p.card}; border: 1px solid {p.border}; border-radius: 14px; padding: 16px 18px; box-shadow: {p.shadow}; transition: border-color 0.2s ease, transform 0.2s ease; }}
.groww-kpi-card:hover {{ border-color: {p.border_hover}; transform: translateY(-1px); }}
.groww-kpi-label {{ font-size: 0.74rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.05em; color: {p.muted}; margin-bottom: 8px; }}
.groww-kpi-value-row {{ display: flex; align-items: baseline; justify-content: space-between; gap: 8px; flex-wrap: wrap; }}
.groww-kpi-value {{ font-family: 'JetBrains Mono', monospace; font-size: 1.45rem; font-weight: 600; color: {p.text}; font-variant-numeric: tabular-nums; line-height: 1.15; }}
.groww-delta {{ font-size: 0.75rem; font-weight: 700; padding: 3px 8px; border-radius: 999px; font-variant-numeric: tabular-nums; }}
.groww-delta-pos {{ background: {p.mint_soft}; color: {p.mint}; }}
.groww-delta-neg {{ background: {p.coral_soft}; color: {p.coral}; }}
.groww-delta-neutral {{ background: {p.card_alt}; color: {p.text_secondary}; }}
.groww-kpi-sub {{ font-size: 0.76rem; color: {p.muted}; margin-top: 8px; line-height: 1.35; }}
.groww-callout {{ border-radius: 14px; padding: 14px 18px; margin: 6px 0 16px 0; border: 1px solid {p.border}; background: {p.card}; box-shadow: {p.shadow}; }}
.groww-callout-mint {{ border-left: 4px solid {p.mint}; }}
.groww-callout-indigo {{ border-left: 4px solid {p.indigo}; }}
.groww-callout-amber {{ border-left: 4px solid #F5A623; }}
.groww-callout-coral {{ border-left: 4px solid {p.coral}; }}
.groww-callout-title {{ font-size: 0.86rem; font-weight: 700; color: {p.text}; margin-bottom: 4px; }}
.groww-callout-body {{ font-size: 0.85rem; color: {p.text_secondary}; line-height: 1.5; margin: 0; }}
.groww-section-title {{ font-size: 1.08rem; font-weight: 700; color: {p.text}; margin: 16px 0 4px 0; letter-spacing: -0.01em; }}
.groww-section-desc {{ font-size: 0.84rem; color: {p.muted}; margin: 0 0 10px 0; }}
.groww-pulse-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(215px, 1fr)); gap: 12px; margin-bottom: 16px; }}
.groww-pulse-card {{ background: {p.card}; border: 1px solid {p.border}; border-radius: 12px; padding: 13px 16px; box-shadow: {p.shadow}; }}
.groww-pulse-top {{ display: flex; justify-content: space-between; align-items: center; margin-bottom: 6px; }}
.groww-pulse-tag {{ font-size: 0.69rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.05em; color: {p.muted}; }}
.groww-pulse-ticker {{ font-size: 0.98rem; font-weight: 700; color: {p.text}; }}
.groww-pulse-price {{ font-family: 'JetBrains Mono', monospace; font-size: 1.08rem; font-weight: 600; color: {p.text}; margin-top: 2px; }}
.groww-watchlist-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 12px; margin: 8px 0 18px 0; }}
.groww-watch-card {{ background: {p.card}; border: 1px solid {p.border}; border-radius: 14px; padding: 14px 16px; box-shadow: {p.shadow}; transition: border-color 0.2s ease, transform 0.2s ease; }}
.groww-watch-card:hover {{ border-color: {p.mint}; transform: translateY(-1px); }}
.groww-watch-head {{ display: flex; justify-content: space-between; align-items: flex-start; gap: 8px; margin-bottom: 8px; }}
.groww-watch-sym {{ font-size: 0.96rem; font-weight: 800; color: {p.text}; }}
.groww-watch-sec {{ font-size: 0.72rem; color: {p.muted}; margin-top: 2px; }}
.groww-watch-price-row {{ display: flex; justify-content: space-between; align-items: baseline; margin-bottom: 8px; }}
.groww-watch-ltp {{ font-family: 'JetBrains Mono', monospace; font-size: 1.12rem; font-weight: 700; color: {p.text}; }}
.groww-watch-wt {{ font-size: 0.73rem; font-weight: 700; color: {p.indigo}; }}
.groww-mini-bar {{ position: relative; height: 5px; border-radius: 999px; background: {p.card_alt}; overflow: hidden; }}
.groww-mini-fill {{ height: 100%; border-radius: 999px; background: linear-gradient(90deg, #EB5B3C 0%, #F5A623 45%, #00D09C 100%); }}
.groww-mini-labels {{ display: flex; justify-content: space-between; font-size: 0.68rem; color: {p.muted}; margin-top: 4px; font-family: 'JetBrains Mono', monospace; }}
.groww-stock-header {{ background: {p.card}; border: 1px solid {p.border}; border-radius: 16px; padding: 20px 24px; margin: 8px 0 14px 0; box-shadow: {p.shadow}; }}
.groww-stock-top {{ display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 14px; margin-bottom: 14px; }}
.groww-stock-name {{ font-size: 1.45rem; font-weight: 800; color: {p.text}; margin: 0; }}
.groww-stock-price-big {{ font-family: 'JetBrains Mono', monospace; font-size: 1.75rem; font-weight: 700; color: {p.text}; }}
.groww-range-wrap {{ margin-top: 8px; }}
.groww-range-labels {{ display: flex; justify-content: space-between; font-size: 0.76rem; color: {p.muted}; margin-bottom: 5px; font-family: 'JetBrains Mono', monospace; }}
.groww-range-track {{ position: relative; height: 7px; border-radius: 999px; background: linear-gradient(90deg, #EB5B3C 0%, #F5A623 50%, #00D09C 100%); }}
.groww-range-marker {{ position: absolute; top: -4px; width: 15px; height: 15px; border-radius: 50%; background: {p.card}; border: 3px solid {p.text}; transform: translateX(-50%); box-shadow: 0 0 8px rgba(0, 0, 0, 0.45); }}
.stTabs [data-baseweb="tab-list"] {{ gap: 6px; background: {p.card}; padding: 6px; border-radius: 12px; border: 1px solid {p.border}; box-shadow: {p.shadow}; }}
.stTabs [data-baseweb="tab"] {{ height: 38px; border-radius: 9px; padding: 0 16px; font-weight: 700; font-size: 0.84rem; color: {p.muted}; background: transparent; }}
.stTabs [aria-selected="true"] {{ background: {p.mint_soft} !important; color: {p.mint} !important; border: 1px solid {p.mint}; }}
.stTabs [data-baseweb="tab-highlight"] {{ display: none; }}
.stDownloadButton button {{ background-color: {p.card}; border: 1px solid {p.border}; color: {p.text}; border-radius: 10px; font-weight: 600; }}
.stDownloadButton button:hover {{ border-color: {p.mint}; color: {p.mint}; }}
</style>
""".splitlines()
        if line.strip()
    )
    st.html(css)


def render_sidebar_header() -> None:
    html = _flatten_html(
        """
        <div class="groww-sb-header">
            <div class="groww-sb-top">
                <div class="groww-sb-brand">
                    <span class="groww-sb-dot">Q</span>
                    <span class="groww-sb-title">QuantPulse Controls</span>
                </div>
                <span class="groww-sb-live">NSE &middot; LIVE</span>
            </div>
            <p class="groww-sb-desc">
                Tune your NSE stock universe, theme, factor rules, Indian taxes, and tail-risk parameters below.
            </p>
        </div>
        """
    )
    st.html(html)


def render_sidebar_summary(
    n_stocks: int,
    years: int,
    rebalance_label: str,
    max_cap_pct: int,
    tx_bps: float,
) -> None:
    html = _flatten_html(
        f"""
        <div class="groww-sb-summary">
            <div class="groww-sb-summary-title">Active Configuration</div>
            <div class="groww-sb-summary-grid">
                <span class="groww-sb-kv-k">Universe</span><span class="groww-sb-kv-v">{n_stocks} Assets</span>
                <span class="groww-sb-kv-k">Lookback</span><span class="groww-sb-kv-v">{years} Years</span>
                <span class="groww-sb-kv-k">Rebalance</span><span class="groww-sb-kv-v">{escape(rebalance_label)}</span>
                <span class="groww-sb-kv-k">Stock Cap</span><span class="groww-sb-kv-v">{max_cap_pct}%</span>
                <span class="groww-sb-kv-k">Buy Cost</span><span class="groww-sb-kv-v">{tx_bps:.1f} bps</span>
            </div>
        </div>
        """
    )
    st.html(html)


def render_hero_header(
    n_stocks: int,
    start_date: str,
    end_date: str,
    rebalance_label: str,
    nifty_cagr_text: str,
    primary_strategy_name: str,
    primary_cagr_text: str,
) -> None:
    html = _flatten_html(
        f"""
        <div class="groww-hero">
            <div>
                <div class="groww-brand-row">
                    <span class="groww-logo-dot">Q</span>
                    <h1 class="groww-hero-title">NSE QuantPulse Studio</h1>
                </div>
                <p class="groww-hero-sub">
                    Institutional Indian Equity Research, Multi-Factor Backtesting, Bayesian &amp; HRP Portfolio Construction,
                    Derivatives Hedging, and Stochastic Volatility Analytics.
                </p>
            </div>
            <div class="groww-pill-group">
                <span class="groww-pill">{n_stocks} NSE Assets (.NS)</span>
                <span class="groww-pill">{escape(start_date)} &rarr; {escape(end_date)}</span>
                <span class="groww-pill groww-pill-indigo">{escape(rebalance_label)} Rebalance</span>
                <span class="groww-pill groww-pill-mint">{escape(primary_strategy_name)}: {escape(primary_cagr_text)}</span>
                <span class="groww-pill">Nifty 50: {escape(nifty_cagr_text)}</span>
            </div>
        </div>
        """
    )
    st.html(html)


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
            f'<div class="groww-kpi-card">'
            f'<div class="groww-kpi-label">{escape(card.label)}</div>'
            f'<div class="groww-kpi-value-row">'
            f'<span class="groww-kpi-value">{escape(card.value)}</span>{delta_html}'
            f"</div>{sub_html}</div>"
        )
    parts.append("</div>")
    st.html("".join(parts))


def render_insight_callout(title: str, body: str, tone: str = "mint") -> None:
    tone_map = {
        "mint": "groww-callout-mint",
        "indigo": "groww-callout-indigo",
        "amber": "groww-callout-amber",
        "coral": "groww-callout-coral",
    }
    cls = tone_map.get(tone, "groww-callout-mint")
    html = (
        f'<div class="groww-callout {cls}">'
        f'<div class="groww-callout-title">{escape(title)}</div>'
        f'<p class="groww-callout-body">{escape(body)}</p>'
        f"</div>"
    )
    st.html(html)


def render_section_header(title: str, description: str) -> None:
    html = (
        f'<div class="groww-section-title">{escape(title)}</div>'
        f'<p class="groww-section-desc">{escape(description)}</p>'
    )
    st.html(html)


def render_market_pulse_strip(items: list[dict[str, str]]) -> None:
    cards_html: list[str] = ['<div class="groww-pulse-grid">']
    for item in items:
        tone = (
            "groww-delta-pos"
            if item.get("tone") == "pos"
            else ("groww-delta-neg" if item.get("tone") == "neg" else "groww-delta-neutral")
        )
        cards_html.append(
            f'<div class="groww-pulse-card">'
            f'<div class="groww-pulse-top">'
            f'<span class="groww-pulse-tag">{escape(item["tag"])}</span>'
            f'<span class="groww-delta {tone}">{escape(item["badge"])}</span>'
            f"</div>"
            f'<div class="groww-pulse-ticker">{escape(item["title"])}</div>'
            f'<div class="groww-pulse-price">{escape(item["value"])}</div>'
            f'<div class="groww-kpi-sub">{escape(item["sub"])}</div>'
            f"</div>"
        )
    cards_html.append("</div>")
    st.html("".join(cards_html))


def render_watchlist_grid(items: list[WatchlistItem]) -> None:
    if not items:
        return
    parts: list[str] = ['<div class="groww-watchlist-grid">']
    for item in items:
        ret_str = f"{item.return_1y * 100.0:+.1f}% 1Y" if item.return_1y is not None else "N/A"
        tone = "groww-delta-pos" if (item.return_1y or 0.0) >= 0.0 else "groww-delta-neg"
        span = max(item.high_52w - item.low_52w, 1e-6)
        pct = min(max(((item.price - item.low_52w) / span) * 100.0, 5.0), 100.0)
        wt_html = f'<span class="groww-watch-wt">{item.weight * 100.0:.1f}% wt</span>' if item.weight > 1e-4 else ""
        parts.append(
            f'<div class="groww-watch-card">'
            f'<div class="groww-watch-head">'
            f'<div><div class="groww-watch-sym">{escape(item.ticker.replace(".NS", ""))}</div>'
            f'<div class="groww-watch-sec">{escape(item.sector)}</div></div>'
            f'<span class="groww-delta {tone}">{escape(ret_str)}</span>'
            f"</div>"
            f'<div class="groww-watch-price-row">'
            f'<span class="groww-watch-ltp">&#8377;{item.price:,.2f}</span>{wt_html}'
            f"</div>"
            f'<div class="groww-mini-bar"><div class="groww-mini-fill" style="width: {pct:.0f}%;"></div></div>'
            f'<div class="groww-mini-labels"><span>52W L &#8377;{item.low_52w:,.0f}</span><span>H &#8377;{item.high_52w:,.0f}</span></div>'
            f"</div>"
        )
    parts.append("</div>")
    st.html("".join(parts))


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

    html = _flatten_html(
        f"""
        <div class="groww-stock-header">
            <div class="groww-stock-top">
                <div>
                    <div class="groww-pill-group" style="margin-bottom: 6px;">
                        <span class="groww-pill groww-pill-indigo">NSE &middot; {escape(sector)}</span>
                        <span class="groww-pill {trend_tone}">{escape(trend_signal)}</span>
                        <span class="groww-pill">{escape(fractal_regime)}</span>
                    </div>
                    <h2 class="groww-stock-name">{escape(ticker.replace(".NS", ""))}</h2>
                </div>
                <div style="text-align: right;">
                    <div class="groww-stock-price-big">&#8377;{latest_price:,.2f}</div>
                    <div style="margin-top: 4px;">
                        <span class="groww-delta {ret_tone}">{escape(ret_1y_text)}</span>
                        <span class="groww-delta groww-delta-neutral" style="margin-left: 6px;">{cagr_full * 100.0:+.2f}% Full CAGR</span>
                    </div>
                </div>
            </div>
            <div class="groww-range-wrap">
                <div class="groww-range-labels">
                    <span>52W Low: &#8377;{low_52w:,.2f}</span>
                    <span>Current Position ({pct_pos:.0f}% of 52W Range)</span>
                    <span>52W High: &#8377;{high_52w:,.2f}</span>
                </div>
                <div class="groww-range-track">
                    <div class="groww-range-marker" style="left: {pct_pos:.1f}%;"></div>
                </div>
            </div>
        </div>
        """
    )
    st.html(html)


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
    is_cartesian: bool = True,
) -> go.Figure:
    p = get_active_palette()
    top_margin = 96 if (is_cartesian and show_range_selector) else 64
    bottom_margin = 96 if is_cartesian else 64
    adjusted_height = height + (46 if (is_cartesian and show_range_selector) else 32)
    legend_y = -0.26 if (is_cartesian and xaxis_title) else (-0.18 if is_cartesian else -0.08)

    layout_kwargs: dict[str, object] = {
        "title": {
            "text": title,
            "font": {"family": "Plus Jakarta Sans, sans-serif", "size": 14, "color": p.text},
            "x": 0.015,
            "xanchor": "left",
            "y": 0.97,
            "yanchor": "top",
        },
        "paper_bgcolor": p.card,
        "plot_bgcolor": p.card,
        "font": {"family": "Plus Jakarta Sans, sans-serif", "color": p.muted, "size": 12},
        "colorway": list(GROWW_COLORWAY),
        "height": adjusted_height,
        "margin": {"l": 56, "r": 24, "t": top_margin, "b": bottom_margin},
        "hovermode": "x unified" if is_cartesian else "closest",
        "hoverlabel": {
            "bgcolor": p.hover_bg,
            "bordercolor": p.border_hover,
            "font": {"family": "JetBrains Mono, monospace", "size": 12, "color": p.text},
        },
        "legend": {
            "title": {"text": ""},
            "orientation": "h",
            "yanchor": "top",
            "y": legend_y,
            "xanchor": "center",
            "x": 0.5,
            "bgcolor": "rgba(0,0,0,0)",
            "font": {"size": 11, "color": p.text_secondary},
        },
    }
    if is_cartesian:
        layout_kwargs["xaxis"] = {
            "title": {"text": xaxis_title, "standoff": 10},
            "showgrid": False,
            "zeroline": False,
            "linecolor": p.border,
            "tickfont": {"color": p.muted},
            "automargin": True,
        }
        layout_kwargs["yaxis"] = {
            "title": {"text": yaxis_title, "standoff": 10},
            "showgrid": True,
            "gridcolor": p.grid,
            "zeroline": False,
            "linecolor": p.border,
            "tickfont": {"color": p.muted},
            "automargin": True,
        }
    fig.update_layout(**layout_kwargs)
    if is_cartesian and show_range_selector:
        fig.update_xaxes(
            rangeselector={
                "y": 1.04,
                "yanchor": "bottom",
                "x": 0.0,
                "xanchor": "left",
                "bgcolor": p.card_alt,
                "activecolor": p.mint,
                "font": {"color": p.text, "size": 11},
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
