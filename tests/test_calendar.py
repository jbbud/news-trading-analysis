from __future__ import annotations

import unittest
from datetime import datetime, timezone

from news_reaction.trading_calendar import TradingCalendar


class TradingCalendarTests(unittest.TestCase):
    def setUp(self) -> None:
        self.calendar = TradingCalendar()

    def test_pre_market_aligns_to_same_session_open(self) -> None:
        alignment = self.calendar.align_publication_time(
            datetime(2024, 1, 2, 13, 0, tzinfo=timezone.utc)
        )
        self.assertEqual(alignment.publication_window, "pre_market")
        self.assertEqual(alignment.aligned_session, "2024-01-02")
        self.assertEqual(alignment.entry_price_field, "open")

    def test_market_hours_aligns_to_same_session_close(self) -> None:
        alignment = self.calendar.align_publication_time(
            datetime(2024, 1, 2, 15, 0, tzinfo=timezone.utc)
        )
        self.assertEqual(alignment.publication_window, "market_hours")
        self.assertEqual(alignment.aligned_session, "2024-01-02")
        self.assertEqual(alignment.entry_price_field, "close")

    def test_after_close_aligns_to_next_session_open(self) -> None:
        alignment = self.calendar.align_publication_time(
            datetime(2024, 1, 2, 22, 0, tzinfo=timezone.utc)
        )
        self.assertEqual(alignment.publication_window, "after_close")
        self.assertEqual(alignment.aligned_session, "2024-01-03")
        self.assertEqual(alignment.entry_price_field, "open")

    def test_weekend_aligns_to_next_monday(self) -> None:
        alignment = self.calendar.align_publication_time(
            datetime(2024, 1, 6, 17, 0, tzinfo=timezone.utc)
        )
        self.assertEqual(alignment.publication_window, "non_trading")
        self.assertEqual(alignment.aligned_session, "2024-01-08")

    def test_holiday_aligns_to_next_session(self) -> None:
        alignment = self.calendar.align_publication_time(
            datetime(2024, 7, 4, 15, 0, tzinfo=timezone.utc)
        )
        self.assertEqual(alignment.publication_window, "non_trading")
        self.assertEqual(alignment.aligned_session, "2024-07-05")

    def test_early_close_after_close_logic(self) -> None:
        alignment = self.calendar.align_publication_time(
            datetime(2024, 7, 3, 18, 0, tzinfo=timezone.utc)
        )
        self.assertEqual(alignment.publication_window, "after_close")
        self.assertEqual(alignment.aligned_session, "2024-07-05")


if __name__ == "__main__":
    unittest.main()
