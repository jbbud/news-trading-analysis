from __future__ import annotations

import unittest

from news_reaction.features import build_feature_rows
from news_reaction.text_features import (
    classify_event_type,
    classify_topic,
    embed_texts,
    extract_event_flags,
    extract_event_type_flags,
    score_sentiment,
)


class FeatureTests(unittest.TestCase):
    def test_event_flags_and_topic(self) -> None:
        text = "Apple shares rise after analyst upgrade and stronger earnings guidance."
        flags = extract_event_flags(text)
        type_flags = extract_event_type_flags(text)
        self.assertEqual(flags["event_analyst"], 1)
        self.assertEqual(flags["event_earnings"], 1)
        self.assertEqual(type_flags["is_analyst_rating"], 1)
        self.assertEqual(type_flags["is_earnings"], 1)
        self.assertIn(classify_topic(text), {"analyst", "earnings", "guidance"})
        self.assertIn(classify_event_type(text), {"analyst_rating", "earnings", "guidance"})

    def test_sentiment_fallback_shape(self) -> None:
        scores = score_sentiment("Strong growth beat estimates, but lawsuit risk remains.")
        self.assertEqual(set(scores), {"sentiment_neg", "sentiment_neu", "sentiment_pos", "sentiment_compound"})
        self.assertGreaterEqual(scores["sentiment_compound"], -1.0)
        self.assertLessEqual(scores["sentiment_compound"], 1.0)

    def test_embedding_shape(self) -> None:
        vectors, model_name = embed_texts(["Apple shares rise", "Tesla shares fall"], dims=16)
        self.assertEqual(len(vectors), 2)
        self.assertEqual(len(vectors[0]), 16)
        self.assertTrue(model_name)

    def test_build_feature_rows_uses_prior_market_data_only(self) -> None:
        articles = [
            {
                "article_id": "a1",
                "ticker": "AAPL",
                "company": "Apple Inc.",
                "source": "GlobeNewswire",
                "headline": "Apple shares rise after analyst upgrade",
                "body": "Apple shares rose before the open after a major analyst upgraded the stock.",
                "published_at_utc": "2024-01-02T13:00:00+00:00",
                "publication_window": "pre_market",
                "aligned_session": "2024-01-02",
                "entry_price_field": "open",
            }
        ]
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
        ]
        rows = build_feature_rows(
            articles,
            prices,
            {"AAPL": {"company": "Apple Inc.", "sector": "Information Technology", "market_cap": 3e12}},
        )
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["prior_close"], 90.0)
        self.assertEqual(rows[0]["sector"], "Information Technology")
        self.assertEqual(rows[0]["market_cap_bucket"], "mega")
        self.assertEqual(rows[0]["event_type"], "analyst_rating")
        self.assertEqual(rows[0]["is_analyst_rating"], 1)
        self.assertEqual(rows[0]["pre_news_volatility"], rows[0]["trailing_volatility_10d"])
        self.assertIn(rows[0]["time_of_day"], {"pre_market", "market_open", "midday", "market_close"})
        self.assertIn("liquidity", rows[0])
        self.assertIn("headline_embedding_000", rows[0])


if __name__ == "__main__":
    unittest.main()
