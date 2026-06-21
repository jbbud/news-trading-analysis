from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from .config import ARTIFACTS_DIR, BENCHMARK_TICKER
from .market_data import ensure_price_data
from .storage import fetch_articles, fetch_prices, upsert_labels
from .trading_calendar import TradingCalendar, default_calendar


class LabelError(ValueError):
    pass


def index_prices(price_rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    indexed: dict[str, list[dict[str, Any]]] = {}
    for row in price_rows:
        indexed.setdefault(row["ticker"].upper(), []).append(row)
    for rows in indexed.values():
        rows.sort(key=lambda row: row["session_date"])
    return indexed


def _row_by_session(rows: list[dict[str, Any]], session_date: str) -> dict[str, Any]:
    for row in rows:
        if row["session_date"] == session_date:
            return row
    raise LabelError(f"Missing price row for session {session_date}")


def _price(row: dict[str, Any], field: str) -> float:
    value = row[field]
    if value is None:
        raise LabelError(f"Missing {field} price")
    return float(value)


def compute_forward_label(
    article: dict[str, Any],
    price_index: dict[str, list[dict[str, Any]]],
    horizon_days: int = 1,
    benchmark: str = BENCHMARK_TICKER,
    calendar: TradingCalendar | None = None,
) -> dict[str, Any]:
    if horizon_days < 1:
        raise ValueError("horizon_days must be >= 1")
    calendar = calendar or default_calendar()
    ticker = article["ticker"].upper()
    benchmark = benchmark.upper()
    entry_session = article["aligned_session"]
    entry_field = article.get("entry_price_field") or (
        "close" if article.get("publication_window") == "market_hours" else "open"
    )
    exit_session = (
        entry_session
        if entry_field == "open" and horizon_days == 1
        else calendar.advance_sessions(entry_session, horizon_days)
    )
    exit_field = "close"

    stock_rows = price_index.get(ticker, [])
    benchmark_rows = price_index.get(benchmark, [])
    stock_entry_row = _row_by_session(stock_rows, entry_session)
    stock_exit_row = _row_by_session(stock_rows, exit_session)
    bench_entry_row = _row_by_session(benchmark_rows, entry_session)
    bench_exit_row = _row_by_session(benchmark_rows, exit_session)

    entry_price = _price(stock_entry_row, entry_field)
    exit_price = _price(stock_exit_row, exit_field)
    benchmark_entry_price = _price(bench_entry_row, entry_field)
    benchmark_exit_price = _price(bench_exit_row, exit_field)
    stock_return = exit_price / entry_price - 1.0
    benchmark_return = benchmark_exit_price / benchmark_entry_price - 1.0
    abnormal_return = stock_return - benchmark_return
    post_news_volatility = abs(math.log(exit_price / entry_price))

    return {
        "article_id": article["article_id"],
        "ticker": ticker,
        "horizon_days": horizon_days,
        "entry_session": entry_session,
        "exit_session": exit_session,
        "entry_price": entry_price,
        "exit_price": exit_price,
        "benchmark_entry_price": benchmark_entry_price,
        "benchmark_exit_price": benchmark_exit_price,
        "stock_return": stock_return,
        "benchmark_return": benchmark_return,
        "abnormal_return": abnormal_return,
        "post_news_volatility": post_news_volatility,
    }


def build_labels(
    db_path: Path,
    horizon_days: int = 1,
    benchmark: str = BENCHMARK_TICKER,
    output_path: Path | None = None,
    fetch_missing_prices: bool = True,
) -> list[dict[str, Any]]:
    articles = fetch_articles(db_path)
    if not articles:
        return []

    calendar = default_calendar()
    min_session = min(article["aligned_session"] for article in articles)
    max_entry_session = max(article["aligned_session"] for article in articles)
    max_exit_session = calendar.advance_sessions(max_entry_session, horizon_days)
    tickers = sorted({article["ticker"].upper() for article in articles})

    if fetch_missing_prices:
        price_rows = ensure_price_data(db_path, tickers, min_session, max_exit_session, benchmark)
    else:
        price_rows = fetch_prices(db_path, sorted(set(tickers) | {benchmark}), min_session, max_exit_session)

    price_index = index_prices(price_rows)
    labels: list[dict[str, Any]] = []
    for article in articles:
        try:
            labels.append(
                compute_forward_label(
                    article=article,
                    price_index=price_index,
                    horizon_days=horizon_days,
                    benchmark=benchmark,
                    calendar=calendar,
                )
            )
        except LabelError as exc:
            print(f"Skipping label for {article['article_id']}: {exc}")

    upsert_labels(labels, db_path)
    if output_path is None:
        output_path = ARTIFACTS_DIR / "labels.parquet"
    write_parquet(labels, output_path)
    return labels


def write_parquet(rows: list[dict[str, Any]], output_path: Path) -> None:
    if not rows:
        return
    try:
        import pandas as pd
    except ImportError as exc:
        raise RuntimeError("Install pandas and pyarrow to write parquet artifacts.") from exc
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(output_path, index=False)
