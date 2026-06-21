from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone, tzinfo
from functools import lru_cache
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from .config import MARKET_CALENDAR, MARKET_TIMEZONE
from .utils import parse_utc_datetime


@dataclass(frozen=True)
class MarketSession:
    session_date: date
    market_open_utc: datetime
    market_close_utc: datetime


@dataclass(frozen=True)
class Alignment:
    publication_window: str
    aligned_session: str
    entry_price_field: str
    entry_time_utc: str


class NewYorkFallbackTz(tzinfo):
    """Small fallback for Windows environments without IANA tzdata installed."""

    def tzname(self, dt: datetime | None) -> str:
        return "EDT" if self._is_dst(dt) else "EST"

    def utcoffset(self, dt: datetime | None) -> timedelta:
        return timedelta(hours=-4 if self._is_dst(dt) else -5)

    def dst(self, dt: datetime | None) -> timedelta:
        return timedelta(hours=1 if self._is_dst(dt) else 0)

    def fromutc(self, dt: datetime) -> datetime:
        naive_utc = dt.replace(tzinfo=None)
        dst_local = naive_utc + timedelta(hours=-4)
        if self._is_dst_local(dst_local):
            return dst_local.replace(tzinfo=self)
        return (naive_utc + timedelta(hours=-5)).replace(tzinfo=self)

    def _is_dst(self, dt: datetime | None) -> bool:
        if dt is None:
            return False
        return self._is_dst_local(dt.replace(tzinfo=None))

    @staticmethod
    def _is_dst_local(local_dt: datetime) -> bool:
        year = local_dt.year
        march = date(year, 3, 1)
        first_sunday_delta = (6 - march.weekday()) % 7
        second_sunday = march + timedelta(days=first_sunday_delta + 7)
        november = date(year, 11, 1)
        first_november_sunday = november + timedelta(days=(6 - november.weekday()) % 7)
        dst_start = datetime.combine(second_sunday, time(2, 0))
        dst_end = datetime.combine(first_november_sunday, time(2, 0))
        return dst_start <= local_dt < dst_end


def market_timezone() -> tzinfo:
    try:
        return ZoneInfo(MARKET_TIMEZONE)
    except ZoneInfoNotFoundError:
        return NewYorkFallbackTz()


EARLY_CLOSES = {
    date(2024, 7, 3),
    date(2024, 11, 29),
    date(2024, 12, 24),
    date(2025, 7, 3),
    date(2025, 11, 28),
    date(2025, 12, 24),
    date(2026, 7, 3),
    date(2026, 11, 27),
    date(2026, 12, 24),
}

HOLIDAYS = {
    date(2024, 1, 1),
    date(2024, 1, 15),
    date(2024, 2, 19),
    date(2024, 3, 29),
    date(2024, 5, 27),
    date(2024, 6, 19),
    date(2024, 7, 4),
    date(2024, 9, 2),
    date(2024, 11, 28),
    date(2024, 12, 25),
    date(2025, 1, 1),
    date(2025, 1, 9),
    date(2025, 1, 20),
    date(2025, 2, 17),
    date(2025, 4, 18),
    date(2025, 5, 26),
    date(2025, 6, 19),
    date(2025, 7, 4),
    date(2025, 9, 1),
    date(2025, 11, 27),
    date(2025, 12, 25),
    date(2026, 1, 1),
    date(2026, 1, 19),
    date(2026, 2, 16),
    date(2026, 4, 3),
    date(2026, 5, 25),
    date(2026, 6, 19),
    date(2026, 7, 3),
    date(2026, 9, 7),
    date(2026, 11, 26),
    date(2026, 12, 25),
}


class TradingCalendar:
    def __init__(self, calendar_name: str = MARKET_CALENDAR) -> None:
        self.calendar_name = calendar_name
        self.market_tz = market_timezone()
        self._calendar = self._load_pandas_market_calendar(calendar_name)

    @staticmethod
    def _load_pandas_market_calendar(calendar_name: str):
        try:
            import pandas_market_calendars as mcal
        except ImportError:
            return None
        return mcal.get_calendar(calendar_name)

    def get_session(self, session_date: date) -> MarketSession | None:
        if self._calendar is not None:
            schedule = self._calendar.schedule(start_date=session_date, end_date=session_date)
            if schedule.empty:
                return None
            row = schedule.iloc[0]
            return MarketSession(
                session_date=session_date,
                market_open_utc=row["market_open"].to_pydatetime().astimezone(timezone.utc),
                market_close_utc=row["market_close"].to_pydatetime().astimezone(timezone.utc),
            )

        if session_date.weekday() >= 5 or session_date in HOLIDAYS:
            return None
        open_local = datetime.combine(session_date, time(9, 30), self.market_tz)
        close_hour = 13 if session_date in EARLY_CLOSES else 16
        close_local = datetime.combine(session_date, time(close_hour, 0), self.market_tz)
        return MarketSession(
            session_date=session_date,
            market_open_utc=open_local.astimezone(timezone.utc),
            market_close_utc=close_local.astimezone(timezone.utc),
        )

    def next_session(self, after_date: date, include_same_day: bool = False) -> MarketSession:
        candidate = after_date if include_same_day else after_date + timedelta(days=1)
        for _ in range(14):
            session = self.get_session(candidate)
            if session is not None:
                return session
            candidate += timedelta(days=1)
        raise RuntimeError(f"No market session found within 14 days after {after_date}")

    def session_dates(self, start: date, end: date) -> list[str]:
        sessions: list[str] = []
        candidate = start
        while candidate <= end:
            if self.get_session(candidate) is not None:
                sessions.append(candidate.isoformat())
            candidate += timedelta(days=1)
        return sessions

    def advance_sessions(self, session_date: str | date, count: int) -> str:
        current = date.fromisoformat(session_date) if isinstance(session_date, str) else session_date
        if count < 0:
            raise ValueError("count must be non-negative")
        if count == 0:
            session = self.get_session(current)
            if session is None:
                session = self.next_session(current, include_same_day=True)
            return session.session_date.isoformat()
        session = self.next_session(current, include_same_day=False)
        for _ in range(1, count):
            session = self.next_session(session.session_date, include_same_day=False)
        return session.session_date.isoformat()

    def align_publication_time(self, published_at: str | datetime) -> Alignment:
        published_utc = parse_utc_datetime(published_at)
        local_dt = published_utc.astimezone(self.market_tz)
        local_date = local_dt.date()
        same_day_session = self.get_session(local_date)

        if same_day_session is None:
            next_session = self.next_session(local_date, include_same_day=False)
            return Alignment(
                publication_window="non_trading",
                aligned_session=next_session.session_date.isoformat(),
                entry_price_field="open",
                entry_time_utc=next_session.market_open_utc.isoformat(),
            )

        if published_utc < same_day_session.market_open_utc:
            return Alignment(
                publication_window="pre_market",
                aligned_session=same_day_session.session_date.isoformat(),
                entry_price_field="open",
                entry_time_utc=same_day_session.market_open_utc.isoformat(),
            )

        if same_day_session.market_open_utc <= published_utc <= same_day_session.market_close_utc:
            return Alignment(
                publication_window="market_hours",
                aligned_session=same_day_session.session_date.isoformat(),
                entry_price_field="close",
                entry_time_utc=same_day_session.market_close_utc.isoformat(),
            )

        next_session = self.next_session(local_date, include_same_day=False)
        return Alignment(
            publication_window="after_close",
            aligned_session=next_session.session_date.isoformat(),
            entry_price_field="open",
            entry_time_utc=next_session.market_open_utc.isoformat(),
        )


@lru_cache(maxsize=1)
def default_calendar() -> TradingCalendar:
    return TradingCalendar()


def align_publication_time(published_at: str | datetime) -> Alignment:
    return default_calendar().align_publication_time(published_at)
