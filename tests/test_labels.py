from __future__ import annotations

import math
import unittest

from news_reaction.labels import compute_forward_label, index_prices
from news_reaction.trading_calendar import TradingCalendar


class LabelMathTests(unittest.TestCase):
    def setUp(self) -> None:
        self.calendar = TradingCalendar()
        self.price_index = index_prices(
            [
                {
                    "ticker": "AAA",
                    "session_date": "2024-01-02",
                    "open": 100.0,
                    "high": 111.0,
                    "low": 99.0,
                    "close": 110.0,
                    "adj_close": 110.0,
                    "volume": 1000.0,
                },
                {
                    "ticker": "AAA",
                    "session_date": "2024-01-03",
                    "open": 112.0,
                    "high": 121.0,
                    "low": 111.0,
                    "close": 120.0,
                    "adj_close": 120.0,
                    "volume": 1100.0,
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
                {
                    "ticker": "SPY",
                    "session_date": "2024-01-03",
                    "open": 106.0,
                    "high": 109.0,
                    "low": 105.0,
                    "close": 108.0,
                    "adj_close": 108.0,
                    "volume": 2100.0,
                },
            ]
        )

    def test_pre_market_one_day_label_uses_same_session_open_to_close(self) -> None:
        article = {
            "article_id": "a1",
            "ticker": "AAA",
            "publication_window": "pre_market",
            "aligned_session": "2024-01-02",
            "entry_price_field": "open",
        }
        label = compute_forward_label(article, self.price_index, calendar=self.calendar)
        self.assertEqual(label["exit_session"], "2024-01-02")
        self.assertAlmostEqual(label["stock_return"], 0.10)
        self.assertAlmostEqual(label["benchmark_return"], 0.05)
        self.assertAlmostEqual(label["abnormal_return"], 0.05)
        self.assertAlmostEqual(label["post_news_volatility"], abs(math.log(1.10)))

    def test_market_hours_one_day_label_uses_close_to_next_close(self) -> None:
        article = {
            "article_id": "a2",
            "ticker": "AAA",
            "publication_window": "market_hours",
            "aligned_session": "2024-01-02",
            "entry_price_field": "close",
        }
        label = compute_forward_label(article, self.price_index, calendar=self.calendar)
        self.assertEqual(label["exit_session"], "2024-01-03")
        self.assertAlmostEqual(label["stock_return"], 120.0 / 110.0 - 1.0)
        self.assertAlmostEqual(label["benchmark_return"], 108.0 / 105.0 - 1.0)


if __name__ == "__main__":
    unittest.main()
