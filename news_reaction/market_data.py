from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path
from typing import Any

from .config import BENCHMARK_TICKER
from .storage import fetch_prices, upsert_prices


def download_daily_prices(
    tickers: list[str],
    start_session: str,
    end_session: str,
) -> list[dict[str, Any]]:
    try:
        import pandas as pd
        import yfinance as yf
    except ImportError as exc:
        raise RuntimeError("Install pandas and yfinance to download market data.") from exc

    unique_tickers = sorted({ticker.upper() for ticker in tickers if ticker})
    if not unique_tickers:
        return []

    start = date.fromisoformat(start_session)
    end = date.fromisoformat(end_session) + timedelta(days=1)
    data = yf.download(
        tickers=unique_tickers,
        start=start.isoformat(),
        end=end.isoformat(),
        auto_adjust=False,
        progress=False,
        group_by="ticker",
        threads=True,
    )
    if data.empty:
        return []

    rows: list[dict[str, Any]] = []
    if isinstance(data.columns, pd.MultiIndex):
        for ticker in unique_tickers:
            if ticker not in data.columns.get_level_values(0):
                continue
            frame = data[ticker].dropna(how="all")
            rows.extend(_frame_to_price_rows(ticker, frame))
    else:
        rows.extend(_frame_to_price_rows(unique_tickers[0], data.dropna(how="all")))
    return rows


def _frame_to_price_rows(ticker: str, frame) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for index, row in frame.iterrows():
        rows.append(
            {
                "ticker": ticker.upper(),
                "session_date": index.date().isoformat(),
                "open": float(row["Open"]),
                "high": float(row["High"]),
                "low": float(row["Low"]),
                "close": float(row["Close"]),
                "adj_close": float(row.get("Adj Close", row["Close"])),
                "volume": float(row.get("Volume", 0.0)),
            }
        )
    return rows


def ensure_price_data(
    db_path: Path,
    tickers: list[str],
    start_session: str,
    end_session: str,
    benchmark: str = BENCHMARK_TICKER,
) -> list[dict[str, Any]]:
    requested = sorted({ticker.upper() for ticker in tickers} | {benchmark.upper()})
    existing = fetch_prices(db_path, requested, start_session, end_session)
    existing_keys = {(row["ticker"], row["session_date"]) for row in existing}
    downloaded = download_daily_prices(requested, start_session, end_session)
    new_rows = [
        row
        for row in downloaded
        if (row["ticker"], row["session_date"]) not in existing_keys
    ]
    if new_rows:
        upsert_prices(new_rows, db_path)
    return fetch_prices(db_path, requested, start_session, end_session)
