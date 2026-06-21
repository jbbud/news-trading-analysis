# News Trading Analysis

This is a Python 3.13 MVP for modeling how company-specific GlobeNewswire releases relate to
next-window abnormal return and post-news volatility.

The project is intentionally research-first:

- GlobeNewswire ingestion is conservative: public release pages only, robots checks, rate limiting, headline-gated fetching, and no API bypassing.
- Labels are trading-calendar-aware and benchmarked against SPY.
- Features combine interpretable text signals, event-type flags, local headline embeddings, and market metadata.
- Training uses time-based splits only.
- Streamlit provides a compact dashboard for articles, labels, predictions, and finance diagnostics.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

The code can run some unit tests without the heavy dependencies installed, but the full
pipeline requires the packages above.

Headline embeddings use `sentence-transformers` from the local model cache by default.
Set `NEWS_REACTION_ALLOW_MODEL_DOWNLOAD=1` before `build-features` if you want the app
to download the configured embedding model automatically; otherwise it falls back to a
deterministic hash embedding.

## Pipeline

```powershell
python -m news_reaction ingest-news --start 2025-01-01 --end 2025-03-31 --max-discovery-releases 500 --discovery-lookback-days 30
python -m news_reaction build-labels --horizon 1
python -m news_reaction build-features
python -m news_reaction train-models --target both
streamlit run app/streamlit_app.py
```

`train-models` defaults to a guarded chronological 80/20 holdout chosen from the
available feature/label rows, then runs walk-forward validation on the training period.
Use `--split-date YYYY-MM-DD` to pin the final holdout boundary for a fixed experiment,
or `--validation-mode single_holdout` to skip the extra folds. Use `--horizon 1` or
`--horizon 3` to train against the matching label horizon.

Feature generation writes explicit event and market context columns such as `event_type`,
`is_earnings`, `is_guidance`, `is_mna`, `is_litigation`, `is_product_news`,
`is_analyst_rating`, `is_macro`, `sector`, `market_cap_bucket`,
`pre_news_volatility`, `liquidity`, and `time_of_day`.

Training now uses a two-stage setup by default: a market-moving classifier estimates
large-move probability, then event-specific direction models are used when each event
type has enough training rows, with pooled fallback otherwise. Direction probabilities
are calibrated on a trailing training slice before validation/test scoring. Metrics
include large-move AUC/F1, direction AUC/F1, calibration bins, Brier/log loss,
confidence-lift diagnostics, probability deciles, top-decile net return, long-short
spread after costs, monthly performance, event-type performance, event gates from
walk-forward validation, and strategy drawdown.

Useful training controls:

```powershell
python -m news_reaction train-models --target both --horizon 1 --model-family hist_gradient_boosting --event-modeling event_specific --min-event-train-rows 75
```

By default, ingestion scans recent GlobeNewswire sitemap releases newest-first, parses
release URL slugs as headline candidates, fetches full article HTML only when the
headline matches a target ticker/company, and creates one article row per matched
S&P 500 ticker. Use `--tickers` to restrict matching to a smaller universe:

```powershell
python -m news_reaction ingest-news --tickers AAPL,MSFT,NVDA --start 2025-01-01 --end 2025-03-31
```

Use `--max-discovery-releases 0` to inspect every sitemap release in the `--start` /
`--end` window instead of stopping after the default 500 candidates:

```powershell
python -m news_reaction ingest-news --start 2025-01-01 --end 2025-03-31 --max-discovery-releases 0
```

For a slower recall check that parses every candidate release before ticker matching:

```powershell
python -m news_reaction ingest-news --no-headline-gate --start 2025-01-01 --end 2025-03-31
```

For a safer first run, provide known GlobeNewswire release URLs:

```powershell
python -m news_reaction ingest-news --urls-file urls.csv --start 2025-01-01 --end 2025-03-31
```

`urls.csv` can contain either a `url` column or one URL per line. A `ticker` column is
recommended when URLs are not discovered from ticker-specific searches.

Example:

```csv
ticker,company,url
AAPL,Apple Inc.,https://www.globenewswire.com/news-release/YYYY/MM/DD/0000000/0/en/example-release.html
```

The older ticker-in-URL sitemap filter is still available for comparison:

```powershell
python -m news_reaction ingest-news --discovery-mode ticker-url --tickers AAPL,MSFT --max-articles-per-ticker 5
```

## Data Layout

- `data/news_reaction.sqlite`: durable app/query state.
- `data/raw_html/`: optional debug cache used only with `--cache-article-html`.
- `data/artifacts/features.parquet`: model-ready feature matrix.
- `data/artifacts/labels.parquet`: forward abnormal-return and volatility labels.
- `data/artifacts/predictions.parquet`: model predictions and split metadata.
- `data/artifacts/metrics.json`: ML and finance diagnostics.
- `models/`: trained model artifacts.

## Notes

GlobeNewswire HTML and Yahoo Finance data access can change over time. The ingestion layer is
designed to skip blocked, empty, or disallowed pages rather than bypass access controls.
`yfinance` is for research and personal use; check Yahoo's terms before using downloaded
data commercially.
