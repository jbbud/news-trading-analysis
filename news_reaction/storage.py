from __future__ import annotations

import sqlite3
from collections.abc import Iterable
from contextlib import closing
from pathlib import Path
from typing import Any

from .config import DB_PATH, ensure_data_dirs


ARTICLE_COLUMNS = [
    "article_id",
    "ticker",
    "company",
    "url",
    "source",
    "headline",
    "body",
    "published_at_utc",
    "fetched_at_utc",
    "publication_window",
    "aligned_session",
    "entry_price_field",
    "entry_time_utc",
    "canonical_url",
    "body_hash",
]

PRICE_COLUMNS = [
    "ticker",
    "session_date",
    "open",
    "high",
    "low",
    "close",
    "adj_close",
    "volume",
]


def connect(db_path: Path | str = DB_PATH) -> sqlite3.Connection:
    ensure_data_dirs()
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: Path | str = DB_PATH) -> None:
    with closing(connect(db_path)) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS articles (
                article_id TEXT PRIMARY KEY,
                ticker TEXT NOT NULL,
                company TEXT,
                url TEXT NOT NULL,
                source TEXT NOT NULL,
                headline TEXT NOT NULL,
                body TEXT NOT NULL,
                published_at_utc TEXT NOT NULL,
                fetched_at_utc TEXT NOT NULL,
                publication_window TEXT NOT NULL,
                aligned_session TEXT NOT NULL,
                entry_price_field TEXT NOT NULL,
                entry_time_utc TEXT NOT NULL,
                canonical_url TEXT NOT NULL,
                body_hash TEXT NOT NULL,
                UNIQUE(ticker, canonical_url),
                UNIQUE(ticker, body_hash)
            );

            CREATE INDEX IF NOT EXISTS idx_articles_ticker_time
                ON articles(ticker, published_at_utc);

            CREATE TABLE IF NOT EXISTS prices (
                ticker TEXT NOT NULL,
                session_date TEXT NOT NULL,
                open REAL NOT NULL,
                high REAL NOT NULL,
                low REAL NOT NULL,
                close REAL NOT NULL,
                adj_close REAL,
                volume REAL,
                PRIMARY KEY (ticker, session_date)
            );

            CREATE TABLE IF NOT EXISTS labels (
                article_id TEXT NOT NULL,
                ticker TEXT NOT NULL,
                horizon_days INTEGER NOT NULL,
                entry_session TEXT NOT NULL,
                exit_session TEXT NOT NULL,
                entry_price REAL NOT NULL,
                exit_price REAL NOT NULL,
                benchmark_entry_price REAL NOT NULL,
                benchmark_exit_price REAL NOT NULL,
                stock_return REAL NOT NULL,
                benchmark_return REAL NOT NULL,
                abnormal_return REAL NOT NULL,
                post_news_volatility REAL NOT NULL,
                PRIMARY KEY (article_id, horizon_days)
            );
            """
        )
        conn.commit()


def _row_dict(row: sqlite3.Row | dict[str, Any]) -> dict[str, Any]:
    return dict(row)


def upsert_articles(rows: Iterable[dict[str, Any]], db_path: Path | str = DB_PATH) -> int:
    init_db(db_path)
    payload = [{column: row.get(column) for column in ARTICLE_COLUMNS} for row in rows]
    if not payload:
        return 0
    placeholders = ", ".join("?" for _ in ARTICLE_COLUMNS)
    insert_sql = f"""
        INSERT OR IGNORE INTO articles ({", ".join(ARTICLE_COLUMNS)})
        VALUES ({placeholders})
    """
    update_columns = [column for column in ARTICLE_COLUMNS if column != "article_id"]
    update_sql = f"""
        UPDATE articles
        SET {", ".join(f"{column}=?" for column in update_columns)}
        WHERE article_id=?
    """
    with closing(connect(db_path)) as conn:
        conn.executemany(insert_sql, [[row[column] for column in ARTICLE_COLUMNS] for row in payload])
        conn.executemany(
            update_sql,
            [[row[column] for column in update_columns] + [row["article_id"]] for row in payload],
        )
        conn.commit()
        return conn.total_changes


def fetch_articles(
    db_path: Path | str = DB_PATH,
    tickers: Iterable[str] | None = None,
    start: str | None = None,
    end: str | None = None,
) -> list[dict[str, Any]]:
    init_db(db_path)
    clauses: list[str] = []
    params: list[Any] = []
    ticker_list = sorted({ticker.upper() for ticker in tickers or []})
    if ticker_list:
        clauses.append(f"ticker IN ({', '.join('?' for _ in ticker_list)})")
        params.extend(ticker_list)
    if start:
        clauses.append("published_at_utc >= ?")
        params.append(start)
    if end:
        clauses.append("published_at_utc <= ?")
        params.append(end)
    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    sql = f"SELECT * FROM articles {where} ORDER BY published_at_utc"
    with closing(connect(db_path)) as conn:
        return [_row_dict(row) for row in conn.execute(sql, params).fetchall()]


def upsert_prices(rows: Iterable[dict[str, Any]], db_path: Path | str = DB_PATH) -> int:
    init_db(db_path)
    payload = [{column: row.get(column) for column in PRICE_COLUMNS} for row in rows]
    if not payload:
        return 0
    placeholders = ", ".join("?" for _ in PRICE_COLUMNS)
    update_clause = ", ".join(
        f"{column}=excluded.{column}" for column in PRICE_COLUMNS if column not in {"ticker", "session_date"}
    )
    sql = f"""
        INSERT INTO prices ({", ".join(PRICE_COLUMNS)})
        VALUES ({placeholders})
        ON CONFLICT(ticker, session_date) DO UPDATE SET {update_clause}
    """
    with closing(connect(db_path)) as conn:
        conn.executemany(sql, [[row[column] for column in PRICE_COLUMNS] for row in payload])
        conn.commit()
        return conn.total_changes


def fetch_prices(
    db_path: Path | str = DB_PATH,
    tickers: Iterable[str] | None = None,
    start_session: str | None = None,
    end_session: str | None = None,
) -> list[dict[str, Any]]:
    init_db(db_path)
    clauses: list[str] = []
    params: list[Any] = []
    ticker_list = sorted({ticker.upper() for ticker in tickers or []})
    if ticker_list:
        clauses.append(f"ticker IN ({', '.join('?' for _ in ticker_list)})")
        params.extend(ticker_list)
    if start_session:
        clauses.append("session_date >= ?")
        params.append(start_session)
    if end_session:
        clauses.append("session_date <= ?")
        params.append(end_session)
    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    sql = f"SELECT * FROM prices {where} ORDER BY ticker, session_date"
    with closing(connect(db_path)) as conn:
        return [_row_dict(row) for row in conn.execute(sql, params).fetchall()]


def upsert_labels(rows: Iterable[dict[str, Any]], db_path: Path | str = DB_PATH) -> int:
    init_db(db_path)
    columns = [
        "article_id",
        "ticker",
        "horizon_days",
        "entry_session",
        "exit_session",
        "entry_price",
        "exit_price",
        "benchmark_entry_price",
        "benchmark_exit_price",
        "stock_return",
        "benchmark_return",
        "abnormal_return",
        "post_news_volatility",
    ]
    payload = [{column: row.get(column) for column in columns} for row in rows]
    if not payload:
        return 0
    placeholders = ", ".join("?" for _ in columns)
    update_clause = ", ".join(
        f"{column}=excluded.{column}" for column in columns if column not in {"article_id", "horizon_days"}
    )
    sql = f"""
        INSERT INTO labels ({", ".join(columns)})
        VALUES ({placeholders})
        ON CONFLICT(article_id, horizon_days) DO UPDATE SET {update_clause}
    """
    with closing(connect(db_path)) as conn:
        conn.executemany(sql, [[row[column] for column in columns] for row in payload])
        conn.commit()
        return conn.total_changes


def fetch_labels(
    db_path: Path | str = DB_PATH,
    horizon_days: int | None = None,
) -> list[dict[str, Any]]:
    init_db(db_path)
    params: list[Any] = []
    where = ""
    if horizon_days is not None:
        where = "WHERE horizon_days = ?"
        params.append(horizon_days)
    sql = f"SELECT * FROM labels {where} ORDER BY article_id"
    with closing(connect(db_path)) as conn:
        return [_row_dict(row) for row in conn.execute(sql, params).fetchall()]
