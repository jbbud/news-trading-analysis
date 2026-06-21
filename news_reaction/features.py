from __future__ import annotations

import math
from collections import defaultdict
from datetime import timedelta
from pathlib import Path
from typing import Any

from .config import ARTIFACTS_DIR, MARKET_TIMEZONE
from .storage import fetch_articles, fetch_prices
from .text_features import (
    classify_event_type,
    clean_text,
    classify_topic,
    embed_texts,
    extract_event_flags,
    extract_event_type_flags,
    extract_named_entities,
    score_sentiment,
)
from .universe import load_sp500_universe, universe_map
from .trading_calendar import market_timezone
from .utils import parse_utc_datetime


def build_features(db_path: Path, output_path: Path | None = None) -> list[dict[str, Any]]:
    articles = fetch_articles(db_path)
    if not articles:
        return []
    tickers = sorted({article["ticker"].upper() for article in articles})
    first_session = min(article["aligned_session"] for article in articles)
    last_session = max(article["aligned_session"] for article in articles)
    price_rows = fetch_prices(db_path, tickers, end_session=last_session)
    metadata = universe_map(load_sp500_universe())
    rows = build_feature_rows(articles, price_rows, metadata)
    if output_path is None:
        output_path = ARTIFACTS_DIR / "features.parquet"
    write_parquet(rows, output_path)
    return rows


def build_feature_rows(
    articles: list[dict[str, Any]],
    price_rows: list[dict[str, Any]],
    company_metadata: dict[str, dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    company_metadata = company_metadata or {}
    price_index = _index_prices(price_rows)
    article_history = _article_history(articles)
    headlines = [article.get("headline", "") for article in articles]
    embeddings, embedding_model = embed_texts(headlines)
    rows: list[dict[str, Any]] = []

    for article, embedding in zip(articles, embeddings, strict=True):
        ticker = article["ticker"].upper()
        combined_text = clean_text(f"{article.get('headline', '')}. {article.get('body', '')}")
        sentiment = score_sentiment(combined_text)
        event_flags = extract_event_flags(combined_text)
        event_type_flags = extract_event_type_flags(combined_text)
        ner = extract_named_entities(combined_text)
        market_features = _market_features(price_index.get(ticker, []), article["aligned_session"])
        time_features = _time_features(article["published_at_utc"])
        metadata = company_metadata.get(ticker, {})
        recent_count = _recent_news_count(article_history[ticker], article["published_at_utc"])
        feature_row: dict[str, Any] = {
            "article_id": article["article_id"],
            "ticker": ticker,
            "company": article.get("company") or metadata.get("company", ""),
            "source": article.get("source", ""),
            "headline": article.get("headline", ""),
            "body": article.get("body", ""),
            "published_at_utc": article["published_at_utc"],
            "publication_window": article["publication_window"],
            "aligned_session": article["aligned_session"],
            "entry_price_field": article.get("entry_price_field", ""),
            "topic": classify_topic(combined_text),
            "event_type": classify_event_type(combined_text),
            "sector": metadata.get("sector", ""),
            "market_cap": float(metadata.get("market_cap") or 0.0),
            "market_cap_bucket": _market_cap_bucket(metadata.get("market_cap")),
            "headline_char_count": len(article.get("headline", "")),
            "body_char_count": len(article.get("body", "")),
            "word_count": len(combined_text.split()),
            "recent_news_count_7d": recent_count,
            "embedding_model": embedding_model,
            **sentiment,
            **event_flags,
            **event_type_flags,
            **ner,
            **market_features,
            **time_features,
        }
        for index, value in enumerate(embedding):
            feature_row[f"headline_embedding_{index:03d}"] = float(value)
        rows.append(feature_row)
    return rows


def _index_prices(price_rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    indexed: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in price_rows:
        indexed[row["ticker"].upper()].append(row)
    for rows in indexed.values():
        rows.sort(key=lambda row: row["session_date"])
    return dict(indexed)


def _market_features(rows: list[dict[str, Any]], aligned_session: str) -> dict[str, float]:
    prior_rows = [row for row in rows if row["session_date"] < aligned_session]
    closes = [float(row["close"]) for row in prior_rows if row.get("close") is not None]
    volumes = [float(row.get("volume") or 0.0) for row in prior_rows]

    prior_return_1d = _return_over(closes, 1)
    prior_return_5d = _return_over(closes, 5)
    trailing_volatility_10d = _realized_volatility(closes[-11:])
    volume_zscore_20d = _volume_zscore(volumes[-21:])
    prior_volume = volumes[-1] if volumes else 0.0
    trailing_volatility = trailing_volatility_10d
    return {
        "prior_return_1d": prior_return_1d,
        "prior_return_5d": prior_return_5d,
        "trailing_volatility_10d": trailing_volatility,
        "pre_news_volatility": trailing_volatility,
        "volume_zscore_20d": volume_zscore_20d,
        "prior_close": closes[-1] if closes else 0.0,
        "prior_volume": prior_volume,
        "liquidity": math.log1p(max(0.0, prior_volume)),
    }


def _return_over(closes: list[float], periods: int) -> float:
    if len(closes) <= periods:
        return 0.0
    start = closes[-periods - 1]
    end = closes[-1]
    if start == 0:
        return 0.0
    return end / start - 1.0


def _realized_volatility(closes: list[float]) -> float:
    if len(closes) < 2:
        return 0.0
    returns = [
        math.log(closes[index] / closes[index - 1])
        for index in range(1, len(closes))
        if closes[index - 1] > 0 and closes[index] > 0
    ]
    if not returns:
        return 0.0
    mean_return = sum(returns) / len(returns)
    variance = sum((value - mean_return) ** 2 for value in returns) / len(returns)
    return math.sqrt(variance)


def _volume_zscore(volumes: list[float]) -> float:
    if len(volumes) < 3:
        return 0.0
    history = volumes[:-1]
    current = volumes[-1]
    mean_volume = sum(history) / len(history)
    variance = sum((value - mean_volume) ** 2 for value in history) / len(history)
    std = math.sqrt(variance)
    if std == 0:
        return 0.0
    return (current - mean_volume) / std


def _time_features(published_at_utc: str) -> dict[str, float | int]:
    local_dt = parse_utc_datetime(published_at_utc).astimezone(market_timezone())
    minutes = local_dt.hour * 60 + local_dt.minute
    return {
        "published_hour_local": float(local_dt.hour + local_dt.minute / 60),
        "published_minutes_local": int(minutes),
        "time_of_day": _time_of_day_bucket(minutes),
        "published_day_of_week": int(local_dt.weekday()),
        "is_monday": int(local_dt.weekday() == 0),
        "is_friday": int(local_dt.weekday() == 4),
    }


def _time_of_day_bucket(minutes: int) -> str:
    if minutes < 9 * 60 + 30:
        return "pre_market"
    if minutes < 10 * 60 + 30:
        return "market_open"
    if minutes < 15 * 60:
        return "midday"
    if minutes < 16 * 60:
        return "market_close"
    return "after_close"


def _article_history(articles: list[dict[str, Any]]) -> dict[str, list[str]]:
    history: dict[str, list[str]] = defaultdict(list)
    for article in articles:
        history[article["ticker"].upper()].append(article["published_at_utc"])
    for values in history.values():
        values.sort()
    return dict(history)


def _recent_news_count(history: list[str], published_at_utc: str) -> int:
    current = parse_utc_datetime(published_at_utc)
    lower = current - timedelta(days=7)
    count = 0
    for timestamp in history:
        parsed = parse_utc_datetime(timestamp)
        if lower <= parsed < current:
            count += 1
    return count


def _market_cap_bucket(market_cap: Any) -> str:
    try:
        value = float(market_cap)
    except (TypeError, ValueError):
        return "unknown"
    if value <= 0:
        return "unknown"
    if value >= 200_000_000_000:
        return "mega"
    if value >= 10_000_000_000:
        return "large"
    if value >= 2_000_000_000:
        return "mid"
    return "small"


def write_parquet(rows: list[dict[str, Any]], output_path: Path) -> None:
    if not rows:
        return
    try:
        import pandas as pd
    except ImportError as exc:
        raise RuntimeError("Install pandas and pyarrow to write parquet artifacts.") from exc
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(output_path, index=False)
