# NSE Quantitative Portfolio Optimization & Risk Analytics Engine

An institutional-grade Python and Streamlit quantitative equity research platform built for the Indian equity market (NSE). The engine integrates SQLite-cached Yahoo Finance market & financial-statement data, strictly causal multi-factor backtesting with realistic Indian equity delivery transaction costs, constrained Markowitz Mean-Variance & Risk Parity portfolio optimization, and Cholesky-decomposed Monte Carlo Value-at-Risk (VaR / CVaR) tail-risk analytics.

> **Live Demo:** _Deploy on Streamlit Community Cloud by connecting this repository and setting the entrypoint to `app/streamlit_app.py`._

---

## Architecture Overview

```mermaid
flowchart LR
    YF["Yahoo Finance API\n(NSE .NS & ^NSEI)"] --> DL["src/data_loader.py\nSQLite OHLCV & Fundamentals Cache\n+ Corporate Action Audit"]
    DL --> FE["src/factor_engine.py\n12-1M Momentum | Low Vol\nEarnings Yield | Quality ROE"]
    DL --> OPT["src/optimizer.py\nMarkowitz Efficient Frontier\nMax Sharpe | Min Var | Risk Parity"]
    FE --> BT["src/backtester.py\nCausal M/Q Rebalancing\nIndian Cost Model (Brokerage+STT+Slippage)"]
    OPT --> BT
    BT --> RA["src/risk_analytics.py\nRolling Beta | Sortino | Calmar\nHistorical, Parametric & Cholesky MC VaR/CVaR"]
    OPT --> RA
    RA --> UI["app/streamlit_app.py\nInteractive Plotly Dashboard"]
```

---

## Repository Structure

```text
project-5-quant-portfolio-engine/
├── app/
│   └── streamlit_app.py        # Interactive 4-tab Plotly & Streamlit dashboard
├── src/
│   ├── __init__.py
│   ├── data_loader.py          # NSE .NS / ^NSEI ingestion, SQLite cache, income_stmt/balance_sheet fundamentals, audit
│   ├── factor_engine.py        # Causal cross-sectional z-scoring & ranking for Momentum, Low-Vol, Value, Quality
│   ├── backtester.py           # Monthly/Quarterly rebalancing engine + Indian delivery equity cost model
│   ├── optimizer.py            # SciPy SLSQP Markowitz Efficient Frontier, Max Sharpe, Min Variance, Risk Parity
│   └── risk_analytics.py       # Drawdowns, Rolling Beta, Historical/Parametric/Cholesky Monte Carlo VaR & CVaR
├── tests/
│   ├── test_backtester.py      # Look-ahead bias invariance, transaction cost drag, weight conservation tests
│   ├── test_optimizer.py       # Simplex/box bounds, optimality, Risk Parity dispersion, frontier monotonicity tests
│   └── test_risk_metrics.py    # VaR/CVaR inequalities, diversification ratio, Cholesky covariance preservation tests
├── .streamlit/
│   └── config.toml             # Streamlit theme and server config
├── pyproject.toml
├── requirements.txt
└── README.md
```

---

## Quantitative Methodology & Assumptions

### 1. Data Ingestion & Point-in-Time Discipline (`src/data_loader.py`)
- **NSE Tickers & Benchmark:** Uses `.NS` suffixes for NSE stocks and `^NSEI` for the Nifty 50 benchmark over a default 7-year window.
- **2026 `yfinance` Compatibility:** Explicitly handles `auto_adjust=True` (split- and dividend-adjusted closes without legacy `Adj Close`) and flattens `MultiIndex` columns robustly. Fundamental metrics are extracted from `Ticker.income_stmt` and `Ticker.balance_sheet` rather than deprecated earnings attributes.
- **SQLite Caching:** OHLCV prices, fiscal fundamentals, and metadata are persisted in `data/nse_market_cache.sqlite` to prevent rate-limiting and ensure deterministic, reproducible backtests.
- **Reporting Lag:** Annual financial statement entries receive a 90-day post-fiscal-year `available_date` lag before entering any factor score calculation.

### 2. Multi-Factor Signals (`src/factor_engine.py`)
All signals are winsorized at `±3.0` standard deviations and standardized cross-sectionally:
- **12-1M Momentum:** Trailing 252-day return excluding the most recent 21 trading days to avoid short-term mean reversion.
- **Low Volatility:** Negative trailing 126-day annualized realized daily return volatility.
- **Value (Earnings Yield):** Point-in-time trailing EPS divided by lagged close price (with optional 36-month long-term reversal fallback when a ticker lacks Yahoo Finance statement coverage).
- **Quality (ROE):** Point-in-time Net Income divided by Stockholders' Equity (with optional trailing risk-adjusted return stability fallback).

### 3. Causal Backtesting & Indian Transaction Costs (`src/backtester.py`)
- **Zero Look-Ahead Bias:** At rebalance date `t`, signal computation and portfolio optimization receive strictly `prices[:t-1]` and fundamentals with `available_date <= t - 1`. Weights drift naturally between rebalances.
- **Indian Delivery Equity Cost Model (Configurable Defaults):**
  - Brokerage: `3.0 bps` (buy & sell)
  - Securities Transaction Tax (STT): `10.0 bps` (buy & sell)
  - Exchange + SEBI + GST: `1.5 bps` (buy & sell)
  - Stamp Duty: `1.5 bps` (buy leg only)
  - Market Impact / Slippage: `5.0 bps` (buy & sell)
  - **Effective Total:** `21.0 bps` on buy turnover and `19.5 bps` on sell turnover.

### 4. Portfolio Optimization (`src/optimizer.py`)
Solved via `scipy.optimize.minimize` (SLSQP) with long-only (`>= 0`), full-investment (`sum(w) = 1`), and configurable concentration caps (`<= 15%` default) plus optional diagonal covariance shrinkage:
- **Minimum Variance**
- **Maximum Sharpe Ratio** (default India 10Y G-Sec / T-Bill risk-free rate = `6.5%`)
- **Risk Parity (Equal Risk Contribution):** Minimizes squared deviations of marginal risk contributions from `1/N`.
- **Markowitz Efficient Frontier:** Traces optimal risk-return portfolios across feasible target returns.

### 5. Tail-Risk & Monte Carlo VaR (`src/risk_analytics.py`)
- **Performance Ratios:** CAGR, Annualized Volatility, Sharpe, Sortino, Calmar, Max Drawdown & Recovery Days, Rolling 126-day Beta, Alpha, Tracking Error, Information Ratio.
- **VaR & CVaR (Expected Shortfall) at 95% and 99%:**
  - Historical empirical quantile & tail mean
  - Parametric Gaussian closed-form VaR & Expected Shortfall
  - **Cholesky Monte Carlo:** Decomposes the multi-asset return covariance matrix (`Σ = L Lᵀ`), simulates 10,000+ correlated multi-day asset paths, compounds portfolio returns over the target horizon, and computes empirical tail VaR and CVaR.

---

## Empirical 7-Year NSE Benchmark Results (2019–2026)

Verified on the 20-stock liquid NSE large-cap universe cached in `data/nse_market_cache.sqlite` (1,734 trading days, quarterly rebalancing, Top-10 holdings, 15% single-stock cap, 6.5% India risk-free rate, net of Indian delivery transaction costs):

| Strategy | Net CAGR | Gross CAGR | Ann. Volatility | Sharpe Ratio | Sortino Ratio | Max Drawdown | Beta vs Nifty 50 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Value (Earnings Yield)** | **18.82%** | 19.12% | 15.29% | **0.79** | **1.15** | -16.11% | 0.99 |
| **Multi-Factor Composite** | **17.57%** | 18.11% | 13.95% | **0.78** | 1.12 | -15.76% | 0.90 |
| **12-1M Momentum** | **18.33%** | 18.90% | 15.28% | 0.77 | 1.09 | -17.20% | 0.98 |
| **Low Volatility** | 16.35% | 16.85% | **13.01%** | 0.75 | 1.08 | -15.57% | **0.84** |
| **Equal Weight Universe** | 17.18% | 17.29% | 13.74% | 0.76 | 1.10 | **-14.62%** | 0.94 |
| **Quality (ROE)** | 12.66% | 12.97% | 14.40% | 0.46 | 0.66 | -20.39% | 0.89 |
| **Nifty 50 (`^NSEI`)** | 11.01% | 11.01% | 14.14% | 0.36 | 0.51 | -17.23% | 1.00 |

- **Markowitz Constrained Max Sharpe (15% Cap):** Improved annualized Sharpe Ratio from `0.69` (Equal Weight) to `1.11` with a `1.59x` Diversification Ratio.
- **1-Day Tail Risk (Max Sharpe Portfolio, 10,000 Cholesky Paths):** Monte Carlo 95% VaR `1.69%` (CVaR `2.13%`), 99% VaR `2.42%` (CVaR `2.78%`), contrasted with Historical 99% CVaR `4.51%` reflecting equity crash-regime fat tails.

---

## Known Limitations & Disclosures

- **Survivorship Bias:** Static NSE universes constructed from current Nifty 50 leaders exclude delisted, merged, or index-demoted issuers over the 7-year horizon. Backtest CAGRs should therefore be interpreted as conditional on surviving constituents rather than a point-in-time historical Nifty 500 constituent tape.
- **Fundamental Restatement Timing:** Yahoo Finance reports restated annual statements rather than as-originally-filed XBRL snapshots; applying a 90-day filing lag mitigates publication-date leakage but does not reconstruct prior-period restatements.
- **Gaussian Copula in Monte Carlo VaR:** Standard Cholesky-normal simulation captures linear cross-asset correlation but understates extreme crash-regime fat tails compared to Student-t or regime-switching copulas.

---

## Quickstart & Verification

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Run the quantitative verification & unit test suite
pytest

# Launch the interactive Streamlit dashboard
streamlit run app/streamlit_app.py
```

### Automated Verification Checklist (`pytest`)
- **No Look-Ahead Bias:** Perturbing all prices and fundamentals on or after rebalance date `t` leaves portfolio weights at `t` bit-for-bit identical across all factor strategies.
- **Weight Conservation & Caps:** All optimized portfolios satisfy `|sum(w) - 1| < 1e-6`, `w >= 0`, and `w <= max_weight`.
- **Mathematical Risk Inequalities:** `VaR 99% >= VaR 95%`, `CVaR >= VaR` at every confidence level across Historical, Parametric, and Monte Carlo engines, and `Portfolio Volatility <= Weighted Individual Volatilities`.
- **Transaction Cost Realism:** Gross CAGR strictly exceeds Net CAGR under positive portfolio turnover.
