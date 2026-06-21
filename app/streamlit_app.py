from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "data" / "news_reaction.sqlite"
ARTIFACTS_DIR = ROOT / "data" / "artifacts"


st.set_page_config(page_title="News Reaction Monitor", layout="wide")
st.markdown(
    """
    <style>
    .block-container { padding-top: 1.6rem; padding-bottom: 2rem; }
    [data-testid="stMetricValue"] { font-size: 1.45rem; }
    div[data-testid="stDataFrame"] { border: 1px solid #e7e7e7; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def load_articles() -> pd.DataFrame:
    if not DB_PATH.exists():
        return pd.DataFrame()
    with sqlite3.connect(DB_PATH) as conn:
        return pd.read_sql_query(
            """
            SELECT article_id, ticker, company, source, headline, body, published_at_utc,
                   publication_window, aligned_session, entry_price_field, canonical_url
            FROM articles
            ORDER BY published_at_utc DESC
            """,
            conn,
        )


@st.cache_data(show_spinner=False)
def load_parquet(name: str) -> pd.DataFrame:
    path = ARTIFACTS_DIR / name
    if not path.exists():
        return pd.DataFrame()
    return pd.read_parquet(path)


@st.cache_data(show_spinner=False)
def load_metrics() -> dict:
    path = ARTIFACTS_DIR / "metrics.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def safe_merge() -> pd.DataFrame:
    articles = load_articles()
    labels = load_parquet("labels.parquet")
    predictions = load_parquet("predictions.parquet")
    features = load_parquet("features.parquet")
    if articles.empty:
        return pd.DataFrame()

    data = articles.copy()
    if not labels.empty:
        data = data.merge(labels, on=["article_id", "ticker"], how="left")
    if not features.empty:
        feature_cols = [
            "article_id",
            "topic",
            "event_type",
            "sentiment_compound",
            "recent_news_count_7d",
            "prior_return_1d",
            "trailing_volatility_10d",
            "pre_news_volatility",
            "liquidity",
            "sector",
            "market_cap_bucket",
            "time_of_day",
        ]
        feature_cols = [column for column in feature_cols if column in features.columns]
        data = data.merge(features[feature_cols], on="article_id", how="left")
    if not predictions.empty:
        prediction_cols = [
            "article_id",
            "predicted_abnormal_return",
            "predicted_post_news_volatility",
            "large_move_label",
            "predicted_large_move_probability",
            "predicted_positive_abnormal_probability",
            "calibrated_positive_probability",
            "calibrated_direction",
            "confidence_score",
            "model_scope",
            "event_model_used",
            "event_trade_allowed",
            "position_score",
            "suggested_trade_sign",
            "strategy_net_abnormal_return",
            "split",
        ]
        prediction_cols = [column for column in prediction_cols if column in predictions.columns]
        data = data.merge(predictions[prediction_cols], on="article_id", how="left")
    data["published_at_utc"] = pd.to_datetime(data["published_at_utc"], utc=True)
    return data


def format_pct(value) -> str:
    if pd.isna(value):
        return ""
    return f"{float(value) * 100:.2f}%"


st.title("News Reaction Monitor")

data = safe_merge()
if data.empty:
    st.info(
        "No articles are loaded yet. Run ingestion, label construction, feature generation, and training from the CLI."
    )
    st.code(
        "\n".join(
            [
                "python -m news_reaction ingest-news --start 2025-01-01 --end 2025-03-31 --max-articles-per-ticker 5",
                "python -m news_reaction build-labels --horizon 1",
                "python -m news_reaction build-features",
                "python -m news_reaction train-models --target both --split-date 2025-03-01",
            ]
        ),
        language="powershell",
    )
    st.stop()

with st.sidebar:
    st.header("Filters")
    tickers = sorted(data["ticker"].dropna().unique().tolist())
    selected_tickers = st.multiselect("Ticker", tickers, default=tickers[: min(10, len(tickers))])
    event_column = "event_type" if "event_type" in data.columns else "topic"
    event_types = sorted(data.get(event_column, pd.Series(dtype=str)).dropna().unique().tolist())
    selected_event_types = st.multiselect("Event Type", event_types, default=event_types)
    min_date = data["published_at_utc"].dt.date.min()
    max_date = data["published_at_utc"].dt.date.max()
    date_range = st.date_input("Published", value=(min_date, max_date), min_value=min_date, max_value=max_date)
    confidence_floor = st.slider("Min confidence", 0.0, 1.0, 0.0, 0.05)

filtered = data.copy()
if selected_tickers:
    filtered = filtered[filtered["ticker"].isin(selected_tickers)]
if selected_event_types and event_column in filtered.columns:
    filtered = filtered[filtered[event_column].isin(selected_event_types)]
if isinstance(date_range, tuple) and len(date_range) == 2:
    start_date, end_date = date_range
    filtered = filtered[
        (filtered["published_at_utc"].dt.date >= start_date)
        & (filtered["published_at_utc"].dt.date <= end_date)
    ]
if "confidence_score" in filtered.columns:
    filtered = filtered[filtered["confidence_score"].fillna(0.0) >= confidence_floor]

metric_columns = st.columns(5)
metric_columns[0].metric("Articles", f"{len(filtered):,}")
metric_columns[1].metric("Tickers", f"{filtered['ticker'].nunique():,}")
metric_columns[2].metric(
    "Avg Abnormal Return",
    format_pct(filtered.get("abnormal_return", pd.Series(dtype=float)).mean()),
)
metric_columns[3].metric(
    "Avg Volatility",
    format_pct(filtered.get("post_news_volatility", pd.Series(dtype=float)).mean()),
)
metric_columns[4].metric(
    "Avg Confidence",
    f"{filtered.get('confidence_score', pd.Series(dtype=float)).mean():.2f}",
)

overview, article_view, evaluation = st.tabs(["Overview", "Article", "Evaluation"])

with overview:
    visible_cols = [
        "published_at_utc",
        "ticker",
        event_column,
        "headline",
        "abnormal_return",
        "post_news_volatility",
        "predicted_abnormal_return",
        "predicted_post_news_volatility",
        "predicted_large_move_probability",
        "calibrated_positive_probability",
        "confidence_score",
        "event_trade_allowed",
        "position_score",
        "split",
    ]
    visible_cols = [column for column in visible_cols if column in filtered.columns]
    st.dataframe(
        filtered[visible_cols].sort_values("published_at_utc", ascending=False),
        use_container_width=True,
        hide_index=True,
        column_config={
            "abnormal_return": st.column_config.NumberColumn("Abnormal Return", format="%.4f"),
            "post_news_volatility": st.column_config.NumberColumn("Volatility", format="%.4f"),
            "predicted_abnormal_return": st.column_config.NumberColumn("Pred. Return", format="%.4f"),
            "predicted_post_news_volatility": st.column_config.NumberColumn("Pred. Vol", format="%.4f"),
            "predicted_large_move_probability": st.column_config.NumberColumn("Move Prob", format="%.3f"),
            "calibrated_positive_probability": st.column_config.NumberColumn("Up Prob", format="%.3f"),
            "confidence_score": st.column_config.ProgressColumn("Confidence", min_value=0, max_value=1),
            "position_score": st.column_config.ProgressColumn("Position", min_value=0, max_value=1),
        },
    )

    chart_cols = st.columns(2)
    if "abnormal_return" in filtered.columns:
        returns_chart = (
            filtered.dropna(subset=["abnormal_return"])
            .set_index("published_at_utc")
            .sort_index()[["abnormal_return"]]
        )
        chart_cols[0].line_chart(returns_chart)
    if "post_news_volatility" in filtered.columns:
        volatility_chart = (
            filtered.dropna(subset=["post_news_volatility"])
            .set_index("published_at_utc")
            .sort_index()[["post_news_volatility"]]
        )
        chart_cols[1].line_chart(volatility_chart)

with article_view:
    if filtered.empty:
        st.warning("No rows match the selected filters.")
    else:
        options = filtered.sort_values("published_at_utc", ascending=False)
        selected_article_id = st.selectbox(
            "Article",
            options["article_id"].tolist(),
            format_func=lambda article_id: options.loc[
                options["article_id"] == article_id, ["ticker", "headline"]
            ].iloc[0].pipe(lambda row: f"{row['ticker']} - {row['headline'][:110]}"),
        )
        row = filtered[filtered["article_id"] == selected_article_id].iloc[0]
        st.subheader(row["headline"])
        meta_cols = st.columns(4)
        meta_cols[0].metric("Ticker", row["ticker"])
        meta_cols[1].metric("Window", row.get("publication_window", ""))
        meta_cols[2].metric("Aligned Session", row.get("aligned_session", ""))
        meta_cols[3].metric("Event", row.get(event_column, ""))

        result_cols = st.columns(4)
        result_cols[0].metric("Actual AR", format_pct(row.get("abnormal_return")))
        result_cols[1].metric("Predicted AR", format_pct(row.get("predicted_abnormal_return")))
        result_cols[2].metric("Actual Vol", format_pct(row.get("post_news_volatility")))
        result_cols[3].metric("Predicted Vol", format_pct(row.get("predicted_post_news_volatility")))

        st.write(row.get("body", ""))
        detail_cols = st.columns(2)
        detail_cols[0].json(
            {
                "published_at_utc": str(row.get("published_at_utc")),
                "entry_price_field": row.get("entry_price_field"),
                "sector": row.get("sector"),
                "market_cap_bucket": row.get("market_cap_bucket"),
                "time_of_day": row.get("time_of_day"),
                "sentiment_compound": row.get("sentiment_compound"),
                "recent_news_count_7d": row.get("recent_news_count_7d"),
            }
        )
        detail_cols[1].json(
            {
                "prior_return_1d": row.get("prior_return_1d"),
                "trailing_volatility_10d": row.get("trailing_volatility_10d"),
                "pre_news_volatility": row.get("pre_news_volatility"),
                "liquidity": row.get("liquidity"),
                "confidence_score": row.get("confidence_score"),
                "large_move_probability": row.get("predicted_large_move_probability"),
                "calibrated_positive_probability": row.get("calibrated_positive_probability"),
                "event_model_used": row.get("event_model_used"),
                "event_trade_allowed": row.get("event_trade_allowed"),
                "position_score": row.get("position_score"),
                "url": row.get("canonical_url"),
            }
        )

with evaluation:
    metrics = load_metrics()
    if not metrics:
        st.info("No training metrics have been written yet.")
    else:
        diagnostics = metrics.get("finance_diagnostics", {})
        direction = metrics.get("direction", {})
        large_move = metrics.get("large_move", {})
        eval_cols = st.columns(6)
        eval_cols[0].metric("AUC", f"{direction.get('auc', '')}")
        eval_cols[1].metric(
            "Move AUC",
            f"{large_move.get('auc', '')}",
        )
        eval_cols[2].metric(
            "Top Hit Rate",
            f"{diagnostics.get('high_confidence_direction_accuracy', 0.0):.2f}",
        )
        eval_cols[3].metric(
            "Top Net Return",
            format_pct(diagnostics.get("top_decile_avg_net_return")),
        )
        eval_cols[4].metric(
            "Long-Short Spread",
            format_pct(diagnostics.get("long_short_spread_after_costs")),
        )
        eval_cols[5].metric(
            "Max Drawdown",
            format_pct(diagnostics.get("max_strategy_drawdown")),
        )

        table_cols = st.columns(2)
        if diagnostics.get("decile_returns"):
            table_cols[0].subheader("Probability Deciles")
            table_cols[0].dataframe(pd.DataFrame(diagnostics["decile_returns"]), hide_index=True)
        if diagnostics.get("event_type_performance"):
            table_cols[1].subheader("Event Types")
            table_cols[1].dataframe(pd.DataFrame(diagnostics["event_type_performance"]), hide_index=True)
        event_gates = metrics.get("event_gates") or metrics.get("cross_validation", {}).get("event_gates", {})
        if event_gates:
            st.subheader("Event Gates")
            gate_rows = [
                {"event_type": event_type, **payload}
                for event_type, payload in event_gates.items()
            ]
            st.dataframe(pd.DataFrame(gate_rows), hide_index=True)
        if diagnostics.get("monthly_performance"):
            st.subheader("Monthly Performance")
            st.dataframe(pd.DataFrame(diagnostics["monthly_performance"]), hide_index=True)
        if diagnostics.get("confidence_buckets"):
            st.subheader("Confidence Buckets")
            st.dataframe(pd.DataFrame(diagnostics["confidence_buckets"]), hide_index=True)
        if direction.get("calibration_bins"):
            st.subheader("Calibration")
            st.dataframe(pd.DataFrame(direction["calibration_bins"]), hide_index=True)
        with st.expander("Raw Metrics"):
            st.json(metrics)
