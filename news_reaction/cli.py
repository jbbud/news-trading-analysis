from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from .config import ARTIFACTS_DIR, DB_PATH, ensure_data_dirs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="news-reaction")
    parser.add_argument("--db", type=Path, default=DB_PATH, help="SQLite database path.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    ingest = subparsers.add_parser("ingest-news", help="Fetch and parse GlobeNewswire releases.")
    ingest.add_argument("--start", help="Inclusive UTC start date, YYYY-MM-DD.")
    ingest.add_argument("--end", help="Inclusive UTC end date, YYYY-MM-DD.")
    ingest.add_argument("--max-articles-per-ticker", type=int, default=5)
    ingest.add_argument(
        "--max-discovery-releases",
        type=int,
        default=500,
        help="Maximum sitemap release URLs to inspect; use 0 for all releases in the start/end window.",
    )
    ingest.add_argument("--discovery-lookback-days", type=int, default=30)
    ingest.add_argument("--discovery-mode", choices=["recent", "ticker-url"], default="recent")
    ingest.add_argument("--headline-gate", dest="headline_gate", action="store_true", default=True)
    ingest.add_argument("--no-headline-gate", dest="headline_gate", action="store_false")
    ingest.add_argument("--cache-article-html", action="store_true")
    ingest.add_argument("--tickers", help="Comma-separated tickers. Defaults to S&P 500 universe.")
    ingest.add_argument("--urls-file", type=Path, help="CSV or line-delimited GlobeNewswire URL file.")
    ingest.add_argument("--source", default="globenewswire", choices=["globenewswire"])

    labels = subparsers.add_parser("build-labels", help="Build forward labels.")
    labels.add_argument("--horizon", type=int, default=1)
    labels.add_argument("--benchmark", default="SPY")
    labels.add_argument("--no-fetch-prices", action="store_true")

    features = subparsers.add_parser("build-features", help="Build feature parquet.")
    features.add_argument("--output", type=Path, default=ARTIFACTS_DIR / "features.parquet")

    train = subparsers.add_parser("train-models", help="Train time-split models.")
    train.add_argument("--target", choices=["return", "volatility", "both"], default="both")
    train.add_argument("--horizon", type=int, default=1)
    train.add_argument(
        "--model-family",
        choices=["hist_gradient_boosting", "random_forest", "logistic"],
        default="hist_gradient_boosting",
    )
    train.add_argument(
        "--event-modeling",
        choices=["event_specific", "pooled"],
        default="event_specific",
    )
    train.add_argument("--min-event-train-rows", type=int, default=75)
    train.add_argument("--large-move-quantile", type=float, default=0.75)
    train.add_argument("--calibration-method", choices=["sigmoid", "isotonic"], default="sigmoid")
    train.add_argument("--calibration-fraction", type=float, default=0.2)
    train.add_argument("--transaction-cost-bps", type=float, default=10.0)
    train.add_argument("--split-date", help="UTC split date, YYYY-MM-DD.")
    train.add_argument(
        "--validation-mode",
        choices=["single_holdout", "walk_forward"],
        default="walk_forward",
    )
    train.add_argument("--n-splits", type=int, default=5)
    train.add_argument("--embargo-days", type=int, default=None)
    train.add_argument("--features", type=Path, default=ARTIFACTS_DIR / "features.parquet")
    train.add_argument("--labels", type=Path, default=ARTIFACTS_DIR / "labels.parquet")

    subparsers.add_parser("run-app", help="Launch the Streamlit dashboard.")

    args = parser.parse_args(argv)
    ensure_data_dirs()

    if args.command == "ingest-news":
        from .ingestion import ingest_news
        from .universe import load_sp500_universe, universe_map

        universe_rows = load_sp500_universe()
        all_metadata = universe_map(universe_rows)
        if args.tickers:
            tickers = [ticker.strip().upper() for ticker in args.tickers.split(",") if ticker.strip()]
        else:
            tickers = [row["ticker"] for row in universe_rows]
        company_metadata = {ticker: all_metadata.get(ticker, {}) for ticker in tickers}
        rows = ingest_news(
            tickers=tickers,
            start=args.start,
            end=args.end,
            max_articles_per_ticker=args.max_articles_per_ticker,
            db_path=args.db,
            urls_file=args.urls_file,
            source=args.source,
            discovery_mode=args.discovery_mode,
            discovery_lookback_days=args.discovery_lookback_days,
            max_discovery_releases=args.max_discovery_releases,
            company_metadata=company_metadata,
            headline_gate=args.headline_gate,
            cache_article_html=args.cache_article_html,
        )
        print(f"Ingested or updated {len(rows)} article rows.")
        return 0

    if args.command == "build-labels":
        from .labels import build_labels

        rows = build_labels(
            db_path=args.db,
            horizon_days=args.horizon,
            benchmark=args.benchmark,
            fetch_missing_prices=not args.no_fetch_prices,
        )
        print(f"Built {len(rows)} label rows.")
        return 0

    if args.command == "build-features":
        from .features import build_features

        rows = build_features(db_path=args.db, output_path=args.output)
        print(f"Built {len(rows)} feature rows at {args.output}.")
        return 0

    if args.command == "train-models":
        from .modeling import train_models

        metrics = train_models(
            features_path=args.features,
            labels_path=args.labels,
            target=args.target,
            horizon_days=args.horizon,
            model_family=args.model_family,
            event_modeling=args.event_modeling,
            min_event_train_rows=args.min_event_train_rows,
            large_move_quantile=args.large_move_quantile,
            calibration_method=args.calibration_method,
            calibration_fraction=args.calibration_fraction,
            transaction_cost_bps=args.transaction_cost_bps,
            split_date=args.split_date,
            validation_mode=args.validation_mode,
            n_splits=args.n_splits,
            embargo_days=args.embargo_days,
        )
        print("Training complete.")
        print(metrics)
        return 0

    if args.command == "run-app":
        app_path = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"
        command = [sys.executable, "-m", "streamlit", "run", str(app_path)]
        return subprocess.call(command)

    parser.print_help()
    return 1
