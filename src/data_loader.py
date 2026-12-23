from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import yfinance as yf

BENCHMARK_TICKER = "^NSEI"

MULTI_ASSET_ETFS: tuple[str, ...] = (
    "GOLDBEES.NS",
    "LIQUIDBEES.NS",
)

SECTOR_INDEX_TICKERS: dict[str, str] = {
    "Nifty Bank": "^NSEBANK",
    "Nifty IT": "^CNXIT",
    "Nifty Pharma": "^CNXPHARMA",
    "Nifty FMCG": "^CNXFMCG",
}

DEFAULT_NSE_UNIVERSE: tuple[str, ...] = (
    "HDFCBANK.NS",
    "ICICIBANK.NS",
    "RELIANCE.NS",
    "TCS.NS",
    "INFY.NS",
    "ITC.NS",
    "LT.NS",
    "SBIN.NS",
    "BHARTIARTL.NS",
    "KOTAKBANK.NS",
    "AXISBANK.NS",
    "HINDUNILVR.NS",
    "BAJFINANCE.NS",
    "MARUTI.NS",
    "M&M.NS",
    "SUNPHARMA.NS",
    "TITAN.NS",
    "HCLTECH.NS",
    "NTPC.NS",
    "POWERGRID.NS",
    "ULTRACEMCO.NS",
    "ONGC.NS",
    "COALINDIA.NS",
    "TATASTEEL.NS",
    "ASIANPAINT.NS",
    "NESTLEIND.NS",
    "WIPRO.NS",
    "DRREDDY.NS",
    "CIPLA.NS",
    "TECHM.NS",
)

SECTOR_MAP: dict[str, str] = {
    "HDFCBANK.NS": "Financials",
    "ICICIBANK.NS": "Financials",
    "SBIN.NS": "Financials",
    "KOTAKBANK.NS": "Financials",
    "AXISBANK.NS": "Financials",
    "BAJFINANCE.NS": "Financials",
    "BAJAJFINSV.NS": "Financials",
    "TCS.NS": "IT Services",
    "INFY.NS": "IT Services",
    "HCLTECH.NS": "IT Services",
    "WIPRO.NS": "IT Services",
    "TECHM.NS": "IT Services",
    "RELIANCE.NS": "Energy & Oil",
    "ONGC.NS": "Energy & Oil",
    "NTPC.NS": "Utilities",
    "POWERGRID.NS": "Utilities",
    "COALINDIA.NS": "Metals & Mining",
    "TATASTEEL.NS": "Metals & Mining",
    "JSWSTEEL.NS": "Metals & Mining",
    "HINDALCO.NS": "Metals & Mining",
    "ITC.NS": "Consumer Staples",
    "HINDUNILVR.NS": "Consumer Staples",
    "NESTLEIND.NS": "Consumer Staples",
    "BRITANNIA.NS": "Consumer Staples",
    "TITAN.NS": "Consumer Discretionary",
    "ASIANPAINT.NS": "Consumer Discretionary",
    "MARUTI.NS": "Automobiles",
    "M&M.NS": "Automobiles",
    "EICHERMOT.NS": "Automobiles",
    "SUNPHARMA.NS": "Healthcare",
    "DRREDDY.NS": "Healthcare",
    "CIPLA.NS": "Healthcare",
    "DIVISLAB.NS": "Healthcare",
    "APOLLOHOSP.NS": "Healthcare",
    "LT.NS": "Industrials",
    "ULTRACEMCO.NS": "Materials",
    "GRASIM.NS": "Materials",
    "BHARTIARTL.NS": "Telecom",
    "ADANIPORTS.NS": "Infrastructure",
    "GOLDBEES.NS": "Gold ETF",
    "LIQUIDBEES.NS": "Liquid Debt",
}

SURVIVORSHIP_BIAS_NOTICE = (
    "Static NSE constituent universes constructed from current Nifty 50 leaders contain "
    "survivorship bias because delisted, merged, or index-demoted issuers over the 7-year "
    "backtest horizon are excluded. Fundamental ratios derived from annual income_stmt and "
    "balance_sheet filings apply a 90-day post-fiscal-year reporting lag to prevent "
    "point-in-time look-ahead bias, though historical restatements are not separately "
    "versioned by Yahoo Finance."
)


@dataclass(frozen=True)
class CorporateActionAnomaly:
    ticker: str
    event_date: pd.Timestamp
    daily_return: float
    previous_close: float
    close: float
    reason: str


@dataclass(frozen=True)
class DataAuditSummary:
    total_tickers: int
    total_trading_days: int
    missing_ratio_by_ticker: dict[str, float]
    non_positive_price_count: int
    anomalies: list[CorporateActionAnomaly]


def normalize_ticker(symbol: str, default_exchange: str = "NS") -> str:
    cleaned = symbol.strip().upper()
    if not cleaned:
        raise ValueError("Ticker symbol cannot be empty.")
    if cleaned.startswith("^") or cleaned.endswith(".NS") or cleaned.endswith(".BO"):
        return cleaned
    return f"{cleaned}.{default_exchange.upper()}"


def default_date_window(years: int = 7, reference_date: date | None = None) -> tuple[str, str]:
    end_dt = reference_date or date.today()
    start_dt = end_dt - timedelta(days=int(round(years * 365.25)))
    return start_dt.isoformat(), end_dt.isoformat()


def _extract_single_ticker_ohlcv(frame: pd.DataFrame, ticker: str) -> pd.DataFrame:
    if frame.empty:
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
    if isinstance(frame.columns, pd.MultiIndex):
        level_zero = list(frame.columns.get_level_values(0).unique())
        level_one = list(frame.columns.get_level_values(1).unique())
        if ticker in level_one:
            sub = frame.xs(ticker, axis=1, level=1)
        elif ticker in level_zero:
            sub = frame.xs(ticker, axis=1, level=0)
        else:
            sub = frame.copy()
            sub.columns = frame.columns.get_level_values(0)
    else:
        sub = frame.copy()
    rename_map = {
        "Open": "open",
        "High": "high",
        "Low": "low",
        "Close": "close",
        "Volume": "volume",
    }
    sub = sub.rename(columns=rename_map)
    required = ["open", "high", "low", "close", "volume"]
    available = [col for col in required if col in sub.columns]
    if "close" not in available:
        return pd.DataFrame(columns=required)
    cleaned = sub[available].copy()
    for col in required:
        if col not in cleaned.columns:
            cleaned[col] = np.nan
    cleaned = cleaned[required]
    cleaned.index = pd.to_datetime(cleaned.index).tz_localize(None)
    cleaned = cleaned.dropna(subset=["close"])
    cleaned = cleaned[cleaned["close"] > 0.0]
    cleaned = cleaned[~cleaned.index.duplicated(keep="last")].sort_index()
    return cleaned


def _lookup_statement_row(statement: pd.DataFrame, candidates: Iterable[str]) -> pd.Series | None:
    if statement is None or statement.empty:
        return None
    normalized_index = {str(idx).strip().lower(): idx for idx in statement.index}
    for name in candidates:
        key = name.strip().lower()
        if key in normalized_index:
            return statement.loc[normalized_index[key]]
    return None


def audit_price_series(
    prices: pd.DataFrame,
    jump_threshold: float = 0.35,
) -> DataAuditSummary:
    if prices.empty:
        return DataAuditSummary(
            total_tickers=0,
            total_trading_days=0,
            missing_ratio_by_ticker={},
            non_positive_price_count=0,
            anomalies=[],
        )
    missing_ratio = {
        str(col): float(prices[col].isna().mean())
        for col in prices.columns
    }
    non_positive_count = int((prices <= 0.0).sum().sum())
    returns = prices.pct_change(fill_method=None)
    anomalies: list[CorporateActionAnomaly] = []
    for ticker in prices.columns:
        ticker_returns = returns[ticker].dropna()
        extreme = ticker_returns[ticker_returns.abs() >= jump_threshold]
        for event_dt, ret_val in extreme.items():
            loc = prices.index.get_loc(event_dt)
            prev_close = float(prices[ticker].iloc[loc - 1]) if isinstance(loc, int) and loc > 0 else float("nan")
            curr_close = float(prices.loc[event_dt, ticker])
            anomalies.append(
                CorporateActionAnomaly(
                    ticker=str(ticker),
                    event_date=pd.Timestamp(event_dt),
                    daily_return=float(ret_val),
                    previous_close=prev_close,
                    close=curr_close,
                    reason="Extreme single-day move exceeding threshold; inspect split or corporate action adjustment.",
                )
            )
    anomalies.sort(key=lambda item: abs(item.daily_return), reverse=True)
    return DataAuditSummary(
        total_tickers=int(prices.shape[1]),
        total_trading_days=int(prices.shape[0]),
        missing_ratio_by_ticker=missing_ratio,
        non_positive_price_count=non_positive_count,
        anomalies=anomalies,
    )


class MarketDataCache:
    def __init__(
        self,
        db_path: str | Path = "data/nse_market_cache.sqlite",
        snapshot_dir: str | Path | None = None,
    ) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.snapshot_dir = Path(snapshot_dir) if snapshot_dir is not None else self.db_path.parent
        self._initialize_schema()
        self._bootstrap_from_parquet_snapshot_if_empty()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)

    def _bootstrap_from_parquet_snapshot_if_empty(self) -> None:
        with self._connect() as conn:
            price_count = int(conn.execute("SELECT COUNT(*) FROM ohlcv_prices").fetchone()[0])
            fund_count = int(conn.execute("SELECT COUNT(*) FROM fundamentals").fetchone()[0])

        price_snap = self.snapshot_dir / "nse_snapshot.parquet"
        if price_count == 0 and price_snap.exists():
            try:
                snap_df = pd.read_parquet(price_snap)
                if not snap_df.empty:
                    now_iso = datetime.now(timezone.utc).isoformat()
                    snap_df["date"] = pd.to_datetime(snap_df["date"]).dt.strftime("%Y-%m-%d")
                    rows = [
                        (
                            str(r.ticker),
                            str(r.date),
                            float(r.close),
                            float(r.close),
                            float(r.close),
                            float(r.close),
                            0.0,
                        )
                        for r in snap_df.itertuples(index=False)
                        if pd.notna(r.close) and float(r.close) > 0.0
                    ]
                    meta_rows = []
                    for ticker, grp in snap_df.groupby("ticker"):
                        meta_rows.append(
                            (
                                str(ticker),
                                str(grp["date"].min()),
                                str(grp["date"].max()),
                                int(len(grp)),
                                now_iso,
                            )
                        )
                    with self._connect() as conn:
                        conn.executemany(
                            """
                            INSERT OR REPLACE INTO ohlcv_prices
                                (ticker, date, open, high, low, close, volume)
                            VALUES (?, ?, ?, ?, ?, ?, ?)
                            """,
                            rows,
                        )
                        conn.executemany(
                            """
                            INSERT OR REPLACE INTO cache_metadata
                                (ticker, start_date, end_date, row_count, last_updated)
                            VALUES (?, ?, ?, ?, ?)
                            """,
                            meta_rows,
                        )
            except Exception:
                pass

        fund_snap = self.snapshot_dir / "nse_fundamentals_snapshot.parquet"
        if fund_count == 0 and fund_snap.exists():
            try:
                f_df = pd.read_parquet(fund_snap)
                if not f_df.empty:
                    f_rows = [
                        (
                            str(r.ticker),
                            pd.Timestamp(r.fiscal_date).strftime("%Y-%m-%d"),
                            pd.Timestamp(r.available_date).strftime("%Y-%m-%d"),
                            None if pd.isna(r.net_income) else float(r.net_income),
                            None if pd.isna(r.stockholders_equity) else float(r.stockholders_equity),
                            None if pd.isna(r.shares_outstanding) else float(r.shares_outstanding),
                            None if pd.isna(r.roe) else float(r.roe),
                            None if pd.isna(r.trailing_eps) else float(r.trailing_eps),
                            str(r.fetched_at),
                        )
                        for r in f_df.itertuples(index=False)
                    ]
                    with self._connect() as conn:
                        conn.executemany(
                            """
                            INSERT OR REPLACE INTO fundamentals (
                                ticker,
                                fiscal_date,
                                available_date,
                                net_income,
                                stockholders_equity,
                                shares_outstanding,
                                roe,
                                trailing_eps,
                                fetched_at
                            )
                            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            f_rows,
                        )
            except Exception:
                pass

    def export_parquet_snapshots(self, output_dir: str | Path | None = None) -> tuple[Path, Path]:
        target_dir = Path(output_dir) if output_dir is not None else self.snapshot_dir
        target_dir.mkdir(parents=True, exist_ok=True)
        price_path = target_dir / "nse_snapshot.parquet"
        fund_path = target_dir / "nse_fundamentals_snapshot.parquet"
        with self._connect() as conn:
            prices_df = pd.read_sql_query(
                "SELECT ticker, date, close FROM ohlcv_prices ORDER BY ticker ASC, date ASC",
                conn,
            )
            fund_df = pd.read_sql_query(
                """
                SELECT
                    ticker,
                    fiscal_date,
                    available_date,
                    net_income,
                    stockholders_equity,
                    shares_outstanding,
                    roe,
                    trailing_eps,
                    fetched_at
                FROM fundamentals
                ORDER BY ticker ASC, available_date ASC
                """,
                conn,
            )
        prices_df.to_parquet(price_path, index=False, compression="snappy")
        fund_df.to_parquet(fund_path, index=False, compression="snappy")
        return price_path, fund_path

    def _initialize_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS ohlcv_prices (
                    ticker TEXT NOT NULL,
                    date TEXT NOT NULL,
                    open REAL,
                    high REAL,
                    low REAL,
                    close REAL NOT NULL,
                    volume REAL,
                    PRIMARY KEY (ticker, date)
                );
                CREATE INDEX IF NOT EXISTS idx_ohlcv_ticker_date
                    ON ohlcv_prices (ticker, date);

                CREATE TABLE IF NOT EXISTS fundamentals (
                    ticker TEXT NOT NULL,
                    fiscal_date TEXT NOT NULL,
                    available_date TEXT NOT NULL,
                    net_income REAL,
                    stockholders_equity REAL,
                    shares_outstanding REAL,
                    roe REAL,
                    trailing_eps REAL,
                    fetched_at TEXT NOT NULL,
                    PRIMARY KEY (ticker, fiscal_date)
                );

                CREATE TABLE IF NOT EXISTS cache_metadata (
                    ticker TEXT PRIMARY KEY,
                    start_date TEXT NOT NULL,
                    end_date TEXT NOT NULL,
                    row_count INTEGER NOT NULL,
                    last_updated TEXT NOT NULL
                );
                """
            )

    def _ticker_cache_covers(
        self,
        ticker: str,
        start_date: str,
        end_date: str,
        max_staleness_days: int,
    ) -> bool:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT start_date, end_date, row_count, last_updated
                FROM cache_metadata
                WHERE ticker = ?
                """,
                (ticker,),
            ).fetchone()
        if row is None or int(row[2]) == 0:
            return False
        cached_start, cached_end, _, last_updated_raw = row
        last_updated = datetime.fromisoformat(last_updated_raw)
        age = datetime.now(timezone.utc) - last_updated
        if age.days > max_staleness_days:
            return False
        requested_start = pd.Timestamp(start_date)
        requested_end = pd.Timestamp(end_date)
        cov_start = pd.Timestamp(cached_start)
        cov_end = pd.Timestamp(cached_end)
        return cov_start <= requested_start + timedelta(days=10) and cov_end >= requested_end - timedelta(days=10)

    def save_ohlcv(self, ticker: str, ohlcv: pd.DataFrame, requested_start: str, requested_end: str) -> None:
        if ohlcv.empty:
            return
        rows = [
            (
                ticker,
                pd.Timestamp(idx).strftime("%Y-%m-%d"),
                None if pd.isna(row["open"]) else float(row["open"]),
                None if pd.isna(row["high"]) else float(row["high"]),
                None if pd.isna(row["low"]) else float(row["low"]),
                float(row["close"]),
                None if pd.isna(row["volume"]) else float(row["volume"]),
            )
            for idx, row in ohlcv.iterrows()
        ]
        now_iso = datetime.now(timezone.utc).isoformat()
        effective_start = min(requested_start, rows[0][1])
        effective_end = max(requested_end, rows[-1][1])
        with self._connect() as conn:
            conn.executemany(
                """
                INSERT OR REPLACE INTO ohlcv_prices
                    (ticker, date, open, high, low, close, volume)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
            conn.execute(
                """
                INSERT OR REPLACE INTO cache_metadata
                    (ticker, start_date, end_date, row_count, last_updated)
                VALUES (?, ?, ?, ?, ?)
                """,
                (ticker, effective_start, effective_end, len(rows), now_iso),
            )

    def load_cached_close_prices(
        self,
        tickers: Iterable[str],
        start_date: str,
        end_date: str,
    ) -> pd.DataFrame:
        normalized = [normalize_ticker(t) for t in tickers]
        if not normalized:
            return pd.DataFrame()
        placeholders = ",".join("?" for _ in normalized)
        query = f"""
            SELECT date, ticker, close
            FROM ohlcv_prices
            WHERE ticker IN ({placeholders})
              AND date >= ?
              AND date <= ?
            ORDER BY date ASC
        """
        with self._connect() as conn:
            df = pd.read_sql_query(query, conn, params=[*normalized, start_date, end_date])
        if df.empty:
            return pd.DataFrame()
        df["date"] = pd.to_datetime(df["date"])
        pivoted = df.pivot(index="date", columns="ticker", values="close").sort_index()
        ordered_cols = [t for t in normalized if t in pivoted.columns]
        return pivoted[ordered_cols]

    def fetch_and_cache_prices(
        self,
        tickers: Iterable[str],
        start_date: str | None = None,
        end_date: str | None = None,
        force_refresh: bool = False,
        max_staleness_days: int = 3,
    ) -> pd.DataFrame:
        default_start, default_end = default_date_window(years=7)
        start_str = start_date or default_start
        end_str = end_date or default_end
        normalized = list(dict.fromkeys(normalize_ticker(t) for t in tickers))
        stale_tickers = [
            t
            for t in normalized
            if force_refresh or not self._ticker_cache_covers(t, start_str, end_str, max_staleness_days)
        ]
        if stale_tickers:
            download_end = (pd.Timestamp(end_str) + timedelta(days=1)).strftime("%Y-%m-%d")
            raw = yf.download(
                tickers=stale_tickers if len(stale_tickers) > 1 else stale_tickers[0],
                start=start_str,
                end=download_end,
                auto_adjust=True,
                progress=False,
                threads=True,
                multi_level_index=len(stale_tickers) > 1,
            )
            for ticker in stale_tickers:
                extracted = _extract_single_ticker_ohlcv(raw, ticker)
                if extracted.empty:
                    single_raw = yf.download(
                        tickers=ticker,
                        start=start_str,
                        end=download_end,
                        auto_adjust=True,
                        progress=False,
                        multi_level_index=False,
                    )
                    extracted = _extract_single_ticker_ohlcv(single_raw, ticker)
                if not extracted.empty:
                    self.save_ohlcv(ticker, extracted, start_str, end_str)
        return self.load_cached_close_prices(normalized, start_str, end_str)

    def fetch_and_cache_fundamentals(
        self,
        tickers: Iterable[str],
        filing_lag_days: int = 90,
        force_refresh: bool = False,
        max_staleness_days: int = 14,
    ) -> pd.DataFrame:
        normalized = [
            t
            for t in dict.fromkeys(normalize_ticker(sym) for sym in tickers)
            if not t.startswith("^")
        ]
        existing = self.load_cached_fundamentals(normalized)
        now_utc = datetime.now(timezone.utc)
        stale_tickers: list[str] = []
        for ticker in normalized:
            if force_refresh or existing.empty or ticker not in set(existing["ticker"]):
                stale_tickers.append(ticker)
                continue
            ticker_rows = existing[existing["ticker"] == ticker]
            latest_fetch = pd.to_datetime(ticker_rows["fetched_at"]).max()
            if pd.isna(latest_fetch):
                stale_tickers.append(ticker)
                continue
            latest_dt = latest_fetch.to_pydatetime()
            if latest_dt.tzinfo is None:
                latest_dt = latest_dt.replace(tzinfo=timezone.utc)
            if (now_utc - latest_dt).days > max_staleness_days:
                stale_tickers.append(ticker)

        now_iso = now_utc.isoformat()
        for ticker in stale_tickers:
            records = self._fetch_ticker_fundamentals(ticker, filing_lag_days, now_iso)
            if records:
                with self._connect() as conn:
                    conn.executemany(
                        """
                        INSERT OR REPLACE INTO fundamentals (
                            ticker,
                            fiscal_date,
                            available_date,
                            net_income,
                            stockholders_equity,
                            shares_outstanding,
                            roe,
                            trailing_eps,
                            fetched_at
                        )
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        records,
                    )
        return self.load_cached_fundamentals(normalized)

    def _fetch_ticker_fundamentals(
        self,
        ticker: str,
        filing_lag_days: int,
        fetched_at_iso: str,
    ) -> list[tuple[object, ...]]:
        try:
            yf_ticker = yf.Ticker(ticker)
            income_stmt = yf_ticker.income_stmt
            balance_sheet = yf_ticker.balance_sheet
        except Exception:
            return []
        if income_stmt is None or income_stmt.empty:
            return []
        net_income_row = _lookup_statement_row(
            income_stmt,
            [
                "Net Income",
                "Net Income Common Stockholders",
                "Net Income Continuous Operations",
            ],
        )
        eps_row = _lookup_statement_row(
            income_stmt,
            ["Diluted EPS", "Basic EPS"],
        )
        shares_row = _lookup_statement_row(
            income_stmt,
            ["Diluted Average Shares", "Basic Average Shares"],
        )
        equity_row = _lookup_statement_row(
            balance_sheet,
            [
                "Stockholders Equity",
                "Common Stock Equity",
                "Total Equity Gross Minority Interest",
            ],
        )
        fallback_shares: float | None = None
        if shares_row is None or shares_row.isna().all():
            try:
                info_dict = yf_ticker.info
                if info_dict and info_dict.get("sharesOutstanding"):
                    fallback_shares = float(info_dict["sharesOutstanding"])
            except Exception:
                fallback_shares = None

        records: list[tuple[object, ...]] = []
        for col in income_stmt.columns:
            try:
                fiscal_dt = pd.Timestamp(col).tz_localize(None)
            except Exception:
                continue
            avail_dt = fiscal_dt + timedelta(days=filing_lag_days)
            net_income = (
                float(net_income_row[col])
                if net_income_row is not None and col in net_income_row.index and pd.notna(net_income_row[col])
                else None
            )
            equity = (
                float(equity_row[col])
                if equity_row is not None and col in equity_row.index and pd.notna(equity_row[col])
                else None
            )
            shares = (
                float(shares_row[col])
                if shares_row is not None and col in shares_row.index and pd.notna(shares_row[col])
                else fallback_shares
            )
            eps = (
                float(eps_row[col])
                if eps_row is not None and col in eps_row.index and pd.notna(eps_row[col])
                else None
            )
            if eps is None and net_income is not None and shares is not None and shares > 0.0:
                eps = net_income / shares
            roe: float | None = None
            if net_income is not None and equity is not None and equity > 0.0:
                roe = net_income / equity
            if net_income is None and equity is None and eps is None:
                continue
            records.append(
                (
                    ticker,
                    fiscal_dt.strftime("%Y-%m-%d"),
                    avail_dt.strftime("%Y-%m-%d"),
                    net_income,
                    equity,
                    shares,
                    roe,
                    eps,
                    fetched_at_iso,
                )
            )
        return records

    def load_cached_fundamentals(self, tickers: Iterable[str]) -> pd.DataFrame:
        normalized = [normalize_ticker(t) for t in tickers if not t.startswith("^")]
        if not normalized:
            return pd.DataFrame(
                columns=[
                    "ticker",
                    "fiscal_date",
                    "available_date",
                    "net_income",
                    "stockholders_equity",
                    "shares_outstanding",
                    "roe",
                    "trailing_eps",
                    "fetched_at",
                ]
            )
        placeholders = ",".join("?" for _ in normalized)
        query = f"""
            SELECT
                ticker,
                fiscal_date,
                available_date,
                net_income,
                stockholders_equity,
                shares_outstanding,
                roe,
                trailing_eps,
                fetched_at
            FROM fundamentals
            WHERE ticker IN ({placeholders})
            ORDER BY ticker ASC, available_date ASC
        """
        with self._connect() as conn:
            df = pd.read_sql_query(query, conn, params=normalized)
        if not df.empty:
            df["fiscal_date"] = pd.to_datetime(df["fiscal_date"])
            df["available_date"] = pd.to_datetime(df["available_date"])
        return df

    def cache_status(self) -> pd.DataFrame:
        with self._connect() as conn:
            return pd.read_sql_query(
                """
                SELECT ticker, start_date, end_date, row_count, last_updated
                FROM cache_metadata
                ORDER BY ticker ASC
                """,
                conn,
            )
