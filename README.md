# NSE Quantitative Portfolio Optimization & Risk Analytics Engine

[![Quantitative Verification CI](https://github.com/PriyanshuA1507/project-5-quant-portfolio-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/PriyanshuA1507/project-5-quant-portfolio-engine/actions/workflows/ci.yml)

An institutional-grade Python and Streamlit quantitative equity research platform built for the Indian equity market (NSE). The engine integrates SQLite-cached Yahoo Finance market & financial-statement data, strictly causal multi-factor backtesting & Rank IC/ICIR efficacy analysis, realistic Indian equity delivery transaction costs, optional causal volatility targeting, analytical Ledoit-Wolf shrinkage Markowitz & walk-forward Risk Parity optimization, Indian crisis stress-test replay, and Gaussian + Fat-Tail Student-t Cholesky Monte Carlo Value-at-Risk (VaR / CVaR) analytics.

> **Live Demo:** _Deploy on Streamlit Community Cloud by connecting this repository and setting the entrypoint to `app/streamlit_app.py`._

---

## Architecture Overview

```mermaid
flowchart LR
    YF["Yahoo Finance API\n(NSE .NS & ^NSEI)"] --> DL["src/data_loader.py\nSQLite OHLCV & Fundamentals Cache\n+ Corporate Action Audit"]
    DL --> FE["src/factor_engine.py\n12-1M Momentum | Low Vol\nEarnings Yield | Quality ROE"]
    DL --> OPT["src/optimizer.py\nLedoit-Wolf Markowitz\nMax Sharpe | Min Var | Risk Parity"]
    DL --> HRP["src/hrp_allocator.py\nMarchenko-Pastur RMT Denoising\n& Hierarchical Risk Parity"]
    DL --> STO["src/stochastic_analytics.py\nGARCH(1,1) MLE | Hurst | Kalman\nOrnstein-Uhlenbeck | EM Regimes"]
    FE --> BL["src/black_litterman.py\nBayesian Prior + Investor/Factor Views"]
    OPT --> BL
    FE --> BT["src/backtester.py\nCausal M/Q Rebalancing + Vol Targeting\nIndian Cost Model (Brokerage+STT+Slippage)"]
    OPT --> BT
    HRP --> BT
    BT --> RA["src/risk_analytics.py\nRolling Beta | Stress Replay\nGaussian & Student-t Cholesky VaR/CVaR"]
    BL --> RA
    HRP --> RA
    OPT --> RA
    STO --> UI
    RA --> UI["app/streamlit_app.py\nInteractive 8-Tab Plotly Dashboard"]
```

---

## Repository Structure

```text
project-5-quant-portfolio-engine/
├── api/
│   └── main.py                 # Production FastAPI REST API + SPA static host & OpenAPI/Swagger
├── frontend/
│   ├── index.html              # React + Vite full-stack QuantPulse Studio web app
│   ├── package.json
│   └── src/
│       ├── App.jsx             # Midnight-violet glassmorphism 5-workspace React dashboard
│       ├── api/client.js       # FastAPI dashboard & PDF factsheet client
│       ├── components/         # Sidebar controls, ⌘K TopBar, HeroBanner & Market Pulse strip
│       ├── styles/theme.css    # Custom midnight-indigo/violet design system
│       └── views/              # Overview, Strategies, Portfolio Lab, Risk/Derivatives & Stock/Trade Desk
├── app/
│   ├── streamlit_app.py        # Interactive 5-workspace Plotly & Streamlit dashboard
│   └── ui_theme.py             # Dark fintech CSS design system, KPI cards & Plotly theme
├── data/
│   ├── nse_snapshot.parquet    # Pre-seeded 7Y multi-asset NSE snapshot for instant cloud cold start
│   └── nse_fundamentals_snapshot.parquet
├── src/
│   ├── __init__.py
│   ├── data_loader.py          # NSE .NS / Gold & Liquid ETFs / ^NSEI ingestion, SQLite + Parquet cold-start cache
│   ├── factor_engine.py        # Causal cross-sectional z-scoring, ranking & Spearman Rank IC / ICIR
│   ├── factor_regression.py    # Multi-factor OLS style attribution (HAC t-stats, VIF) & Fractional Kelly sizing
│   ├── backtester.py           # Monthly/Quarterly rebalancing, walk-forward optimizers/HRP, vol targeting & Indian costs
│   ├── optimizer.py            # Ledoit-Wolf shrinkage + SciPy SLSQP Efficient Frontier, Max Sharpe, Min Var, Risk Parity
│   ├── black_litterman.py      # Bayesian Black-Litterman equilibrium prior, absolute/relative & factor-implied views
│   ├── hrp_allocator.py        # Marchenko-Pastur Random Matrix Theory denoising & López de Prado HRP allocator
│   ├── pairs_trading.py        # Engle-Granger / ADF cointegration scanner & causal Kalman-filter pairs backtester
│   ├── options_hedging.py      # Black-Scholes-Merton Greeks & rolling Protective Put / Zero-Cost Collar simulator
│   ├── rebalancer.py           # L1 turnover-penalized optimizer & Indian STCG/LTCG tax-aware delta rebalancer
│   ├── stochastic_analytics.py # GARCH(1,1) MLE, Hurst R/S, Variance Ratios, Ornstein-Uhlenbeck, Kalman Filter & EM Regimes
│   ├── attribution.py          # Brinson-Hood-Beebower sector attribution, Newey-West HAC alpha t-stat & ₹ order blotter
│   ├── pdf_report.py           # 2-page AMC-style Institutional PDF Fund Fact Sheet generator
│   └── risk_analytics.py       # Drawdowns, Monthly Matrix, Stress Replay, Gaussian & Student-t Cholesky MC VaR/CVaR
├── tests/
│   ├── test_attribution.py     # Exact BHB reconciliation, Newey-West HAC alpha significance & ₹ capital conservation tests
│   ├── test_backtester.py      # Look-ahead bias invariance, vol targeting, Rank IC, transaction cost drag tests
│   ├── test_black_litterman.py # Zero-views prior identity, confidence monotonicity, relative tilt & PD covariance tests
│   ├── test_data_loader.py     # Ticker normalization, MultiIndex extraction, SQLite round-trip & corporate action tests
│   ├── test_factor_regression.py # Multi-factor beta recovery, HAC t-stats & Fractional Kelly bounds tests
│   ├── test_hrp.py             # Marchenko-Pastur PDF/trace/conditioning, HRP clustering & walk-forward causality tests
│   ├── test_optimizer.py       # Ledoit-Wolf shrinkage, simplex/box bounds, optimality, Risk Parity dispersion tests
│   ├── test_options_hedging.py # Put-Call Parity, Greek bounds, Zero-Cost Collar & Protective Put crash tests
│   ├── test_pairs_trading.py   # ADF stationarity, Engle-Granger cointegration, Kalman beta & zero look-ahead tests
│   ├── test_pdf_and_api.py     # Valid PDF byte generation & FastAPI REST endpoint schema tests
│   ├── test_rebalancer.py      # L1 turnover suppression & exact Indian STCG/LTCG tax exemption tests
│   ├── test_risk_metrics.py    # Gaussian & Student-t VaR/CVaR inequalities, stress replay & Cholesky tests
│   └── test_stochastic.py      # GARCH(1,1) MLE convergence, Hurst separation, OU half-life, Kalman & EM regime tests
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

### 4. Portfolio Optimization & Walk-Forward Testing (`src/optimizer.py`, `src/backtester.py`)
Solved via `scipy.optimize.minimize` (SLSQP) with long-only (`>= 0`), full-investment (`sum(w) = 1`), configurable concentration caps (`<= 15%` default), and **Analytical Ledoit-Wolf Covariance Shrinkage** (`estimate_ledoit_wolf_covariance`):
- **Minimum Variance**, **Maximum Sharpe Ratio** (India 10Y G-Sec / T-Bill risk-free rate = `6.5%`), and **Risk Parity (Equal Risk Contribution)**.
- **Walk-Forward Out-of-Sample Optimizer Backtests:** Re-estimates Ledoit-Wolf covariance and optimal weights strictly on trailing 252-day returns at each rebalance date (eliminating in-sample hindsight).
- **Causal Volatility-Targeting Overlay:** Optionally scales equity exposure against India T-Bill cash yield using strictly lagged 21-day realized volatility.

### 5. Black-Litterman Bayesian Allocation (`src/black_litterman.py`)
- **Implied Market Equilibrium Prior:** Reverse-engineers equilibrium excess returns $\Pi = \delta \Sigma w_{\text{prior}}$ using Nifty 50-calibrated risk aversion $\delta$ and Ledoit-Wolf shrunk covariance $\Sigma$.
- **Investor & Quant Factor Views:** Supports absolute views, relative outperformance views, and automated factor-implied relative pairs generated from live Multi-Factor Z-Scores, mapping view confidence $c \in (0, 1)$ to view uncertainty $\Omega = \text{diag}(P(\tau\Sigma)P^T)\cdot\frac{1-c}{c}$.
- **Constrained Posterior Utility Maximization:** Solves for long-only, concentration-capped Black-Litterman weights and visualizes exact active tilts ($w_{BL} - w_{\text{prior}}$) alongside posterior return shifts.

### 6. Hierarchical Risk Parity & Random Matrix Theory (`src/hrp_allocator.py`)
- **Marchenko-Pastur Correlation Denoising:** Computes the exact RMT noise upper bound $\lambda_+ = (1 + \sqrt{N/T})^2$, isolates true signal eigenvalues ($\lambda_i > \lambda_+$), shrinks noise eigenvalues to preserve matrix trace, and improves covariance conditioning.
- **López de Prado HRP:** Uses correlation-distance hierarchical clustering ($d_{ij} = \sqrt{\frac{1}{2}(1 - \rho_{ij})}$), quasi-diagonal seriation, and recursive inverse-variance bisection — requiring zero matrix inversion. Also evaluated strictly out-of-sample via `walk_forward_hrp`.

### 7. Stochastic Stock Dynamics & Historical Trend Lab (`src/stochastic_analytics.py`)
- **GARCH(1,1) Maximum Likelihood Estimation:** Estimates $\sigma_t^2 = \omega + \alpha \varepsilon_{t-1}^2 + \beta \sigma_{t-1}^2$ under stationarity ($\alpha + \beta < 1$), outputting historical conditional volatility, half-life, long-run volatility, and a 21-day term-structure forecast.
- **Fractal Memory (Hurst Exponent & Variance Ratios):** Computes multi-scale Rescaled Range ($R/S$) Hurst Exponent ($H$) and Lo-MacKinlay Variance Ratios ($VR(5), VR(21)$) to classify stocks as Trending ($H > 0.55$), Random Walk, or Mean-Reverting ($H < 0.45$).
- **Ornstein-Uhlenbeck & 2-State Kalman Filter:** Fits continuous-time OU mean-reversion speed ($\theta$) and half-life on detrended log prices alongside a discrete Kalman Filter extracting denoised price trends and time-varying annualized drift over 7 years.
- **EM Volatility Regime Switching:** Fits a 2-state Gaussian Mixture via Expectation-Maximization on rolling log-volatility to estimate daily High-Volatility Stress probabilities and empirical Markov regime transition matrices.

### 8. Performance Attribution, HAC Alpha & ₹ Execution Blotter (`src/attribution.py`)
- **Brinson-Hood-Beebower (BHB) Sector Attribution:** Decomposes active return over the equal-weight NSE universe into exact *Sector Allocation*, *Stock Selection*, and *Interaction* effects with zero reconciliation error.
- **Newey-West HAC Statistical Alpha Test:** Computes CAPM Alpha, Beta, $R^2$, and Bartlett-kernel HAC t-statistics / p-values robust to volatility clustering and autocorrelation.
- **Indian ₹ Capital Allocator & Order Blotter:** Converts continuous model weights into executable integer NSE share quantities, residual cash buffer, and itemized Indian brokerage, STT, stamp duty, and slippage in ₹.

### 9. Tail-Risk, Factor Efficacy & Stress Testing (`src/risk_analytics.py`, `src/factor_engine.py`)
- **Performance & Diagnostics:** CAGR, Volatility, Sharpe, Sortino, Calmar, Max Drawdown & Recovery Days, Monthly Return Heatmap (Year × Month + YTD), Rolling 126-day Beta, Alpha, Tracking Error, Information Ratio, and exportable CSV / Markdown tear sheets.
- **Factor Efficacy (Rank IC & ICIR):** Evaluates causal Spearman Rank Information Coefficient and ICIR across 21D and 63D forward horizons.
- **VaR & CVaR at 95% and 99%:** Historical empirical, Parametric Gaussian, **Gaussian Cholesky Monte Carlo**, and **Fat-Tail Multivariate Student-t Cholesky Monte Carlo** (configurable degrees of freedom) to capture equity crash-regime tail risk.
- **Indian Crisis Regime Replay:** Evaluates portfolio drawdown & relative outperformance vs. Nifty 50 across COVID-19 Crash, 2022 Global Rate-Hike Selloff, 2023 Banking Volatility, 2024 Election Volatility, and 2024–25 FII Outflow Drawdown.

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
- **Tail Copula Calibration:** Standard Gaussian Cholesky simulation understates crash-regime fat tails; the dashboard pairs it with a multivariate Student-t Cholesky simulation (`df=5` default), though tail dependence remains symmetric rather than asymmetric (Clayton/regime-switching).

---

## Quickstart & Verification

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Run the quantitative verification & unit test suite
pytest

# Build & serve the React + FastAPI Full-Stack QuantPulse Studio (http://127.0.0.1:8000)
cd frontend && npm install && npm run build && cd ..
uvicorn api.main:app --host 127.0.0.1 --port 8000

# Or run React dev server with hot reload (http://127.0.0.1:5173)
cd frontend && npm run dev

# Or launch the alternative Streamlit dashboard (http://127.0.0.1:8501)
streamlit run app/streamlit_app.py
```

### Automated Verification Checklist (`pytest`)
- **No Look-Ahead Bias:** Perturbing all prices and fundamentals on or after rebalance date `t` leaves portfolio weights at `t` bit-for-bit identical across all factor strategies.
- **Weight Conservation & Caps:** All optimized portfolios satisfy `|sum(w) - 1| < 1e-6`, `w >= 0`, and `w <= max_weight`.
- **Mathematical Risk Inequalities:** `VaR 99% >= VaR 95%`, `CVaR >= VaR` at every confidence level across Historical, Parametric, and Monte Carlo engines, and `Portfolio Volatility <= Weighted Individual Volatilities`.
- **Transaction Cost Realism:** Gross CAGR strictly exceeds Net CAGR under positive portfolio turnover.
