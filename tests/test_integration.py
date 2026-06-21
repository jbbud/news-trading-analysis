from __future__ import annotations

import importlib.util
import tempfile
import unittest
from pathlib import Path

from news_reaction.features import build_feature_rows
from news_reaction.ingestion import build_article_row, parse_globenewswire_article_html
from news_reaction.labels import compute_forward_label, index_prices
from news_reaction.storage import fetch_articles, upsert_articles, upsert_prices
from news_reaction.trading_calendar import TradingCalendar


FIXTURE = Path(__file__).parent / "fixtures" / "globenewswire_release.html"


class PipelineIntegrationTests(unittest.TestCase):
    def test_fixture_pipeline_through_features_and_label(self) -> None:
        html = FIXTURE.read_text(encoding="utf-8")
        parsed = parse_globenewswire_article_html(
            html,
            "https://www.globenewswire.com/news-release/2024/01/02/2800000/0/en/Apple-Announces-Analyst-Day-and-Strong-Services-Momentum.html",
        )
        article = build_article_row(parsed, "AAPL", "Apple Inc.", calendar=TradingCalendar())
        prices = [
            {
                "ticker": "AAPL",
                "session_date": "2023-12-29",
                "open": 90.0,
                "high": 91.0,
                "low": 89.0,
                "close": 90.0,
                "adj_close": 90.0,
                "volume": 100.0,
            },
            {
                "ticker": "AAPL",
                "session_date": "2024-01-02",
                "open": 100.0,
                "high": 111.0,
                "low": 99.0,
                "close": 110.0,
                "adj_close": 110.0,
                "volume": 1000.0,
            },
            {
                "ticker": "SPY",
                "session_date": "2024-01-02",
                "open": 100.0,
                "high": 106.0,
                "low": 99.0,
                "close": 105.0,
                "adj_close": 105.0,
                "volume": 2000.0,
            },
        ]
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "test.sqlite"
            upsert_articles([article], db_path)
            upsert_prices(prices, db_path)
            stored_articles = fetch_articles(db_path)

        self.assertEqual(len(stored_articles), 1)
        label = compute_forward_label(stored_articles[0], index_prices(prices), calendar=TradingCalendar())
        features = build_feature_rows(
            stored_articles,
            prices,
            {"AAPL": {"company": "Apple Inc.", "sector": "Information Technology", "market_cap": 3e12}},
        )
        self.assertAlmostEqual(label["abnormal_return"], 0.05)
        self.assertIn(features[0]["topic"], {"analyst", "earnings", "guidance"})

    @unittest.skipUnless(
        importlib.util.find_spec("pandas")
        and importlib.util.find_spec("sklearn")
        and importlib.util.find_spec("streamlit"),
        "full data-science stack is not installed",
    )
    def test_full_stack_dependencies_available(self) -> None:
        self.assertIsNotNone(importlib.util.find_spec("pandas"))


if __name__ == "__main__":
    unittest.main()
