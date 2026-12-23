from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.data_loader import (
    MarketDataCache,
    audit_price_series,
    normalize_ticker,
    _extract_single_ticker_ohlcv,
)


def test_normalize_ticker_handles_nse_bse_and_indices() -> None:
    assert normalize_ticker("hdfcbank") == "HDFCBANK.NS"
    assert normalize_ticker("TCS.NS") == "TCS.NS"
    assert normalize_ticker("500325.bo") == "500325.BO"
    assert normalize_ticker("^nsei") == "^NSEI"


def test_extract_single_ticker_handles_multiindex_and_flat_frames() -> None:
    dates = pd.bdate_range("2024-01-01", periods=3)
    multi_cols = pd.MultiIndex.from_product(
        [["Open", "High", "Low", "Close", "Volume"], ["TCS.NS", "INFY.NS"]]
    )
    data = np.ones((3, len(multi_cols))) * 100.0
    frame = pd.DataFrame(data, index=dates, columns=multi_cols)

    extracted = _extract_single_ticker_ohlcv(frame, "TCS.NS")
    assert list(extracted.columns) == ["open", "high", "low", "close", "volume"]
    assert extracted.shape == (3, 5)
    assert float(extracted["close"].iloc[0]) == 100.0


def test_sqlite_cache_roundtrip_and_corporate_action_audit(tmp_path: Path) -> None:
    db_file = tmp_path / "test_cache.sqlite"
    cache = MarketDataCache(db_path=db_file)

    dates = pd.bdate_range("2024-01-01", periods=5)
    ohlcv = pd.DataFrame(
        {
            "open": [100.0, 101.0, 102.0, 160.0, 162.0],
            "high": [102.0, 103.0, 104.0, 165.0, 164.0],
            "low": [99.0, 100.0, 101.0, 155.0, 160.0],
            "close": [100.0, 101.0, 102.0, 160.0, 162.0],
            "volume": [1000.0, 1200.0, 1100.0, 5000.0, 1500.0],
        },
        index=dates,
    )
    cache.save_ohlcv("RELIANCE.NS", ohlcv, "2024-01-01", "2024-01-10")

    loaded = cache.load_cached_close_prices(["RELIANCE.NS"], "2024-01-01", "2024-01-10")
    assert loaded.shape == (5, 1)
    assert np.allclose(loaded["RELIANCE.NS"].to_numpy(), ohlcv["close"].to_numpy())

    status = cache.cache_status()
    assert status.shape[0] == 1
    assert status["ticker"].iloc[0] == "RELIANCE.NS"

    audit = audit_price_series(loaded, jump_threshold=0.35)
    assert audit.total_tickers == 1
    assert audit.non_positive_price_count == 0
    assert len(audit.anomalies) == 1
    assert audit.anomalies[0].ticker == "RELIANCE.NS"
