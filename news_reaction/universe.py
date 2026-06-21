from __future__ import annotations

from pathlib import Path
from typing import Any

from .config import REFERENCE_DIR

SP500_WIKIPEDIA_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"

SEED_UNIVERSE = [
    {"ticker": "AAPL", "company": "Apple Inc.", "sector": "Information Technology"},
    {"ticker": "MSFT", "company": "Microsoft Corporation", "sector": "Information Technology"},
    {"ticker": "NVDA", "company": "Nvidia Corporation", "sector": "Information Technology"},
    {"ticker": "AMZN", "company": "Amazon.com Inc.", "sector": "Consumer Discretionary"},
    {"ticker": "META", "company": "Meta Platforms Inc.", "sector": "Communication Services"},
    {"ticker": "GOOGL", "company": "Alphabet Inc.", "sector": "Communication Services"},
    {"ticker": "BRK-B", "company": "Berkshire Hathaway Inc.", "sector": "Financials"},
    {"ticker": "LLY", "company": "Eli Lilly and Company", "sector": "Health Care"},
    {"ticker": "JPM", "company": "JPMorgan Chase & Co.", "sector": "Financials"},
    {"ticker": "XOM", "company": "Exxon Mobil Corporation", "sector": "Energy"},
    {"ticker": "UNH", "company": "UnitedHealth Group Incorporated", "sector": "Health Care"},
    {"ticker": "AVGO", "company": "Broadcom Inc.", "sector": "Information Technology"},
    {"ticker": "V", "company": "Visa Inc.", "sector": "Financials"},
    {"ticker": "PG", "company": "Procter & Gamble Company", "sector": "Consumer Staples"},
    {"ticker": "MA", "company": "Mastercard Incorporated", "sector": "Financials"},
    {"ticker": "HD", "company": "Home Depot Inc.", "sector": "Consumer Discretionary"},
    {"ticker": "COST", "company": "Costco Wholesale Corporation", "sector": "Consumer Staples"},
    {"ticker": "MRK", "company": "Merck & Co. Inc.", "sector": "Health Care"},
    {"ticker": "ABBV", "company": "AbbVie Inc.", "sector": "Health Care"},
    {"ticker": "CRM", "company": "Salesforce Inc.", "sector": "Information Technology"},
]


def load_sp500_universe(cache_path: Path | None = None, refresh: bool = False) -> list[dict[str, Any]]:
    cache_path = cache_path or (REFERENCE_DIR / "sp500.csv")
    if cache_path.exists() and not refresh:
        return _read_cached_universe(cache_path)
    try:
        import pandas as pd
    except ImportError:
        return SEED_UNIVERSE.copy()

    try:
        tables = pd.read_html(SP500_WIKIPEDIA_URL)
        table = tables[0]
        rows = [
            {
                "ticker": str(row["Symbol"]).replace(".", "-").upper(),
                "company": str(row["Security"]),
                "sector": str(row["GICS Sector"]),
            }
            for _, row in table.iterrows()
        ]
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(cache_path, index=False)
        return rows
    except Exception:
        if cache_path.exists():
            return _read_cached_universe(cache_path)
        return SEED_UNIVERSE.copy()


def _read_cached_universe(path: Path) -> list[dict[str, Any]]:
    try:
        import pandas as pd
    except ImportError:
        return SEED_UNIVERSE.copy()
    table = pd.read_csv(path)
    return [
        {
            "ticker": str(row["ticker"]).upper(),
            "company": str(row.get("company", "")),
            "sector": str(row.get("sector", "")),
        }
        for _, row in table.iterrows()
    ]


def universe_map(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {row["ticker"].upper(): row for row in rows}
