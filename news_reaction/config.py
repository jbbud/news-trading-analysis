from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_HTML_DIR = DATA_DIR / "raw_html"
ARTIFACTS_DIR = DATA_DIR / "artifacts"
REFERENCE_DIR = DATA_DIR / "reference"
MODELS_DIR = PROJECT_ROOT / "models"
DB_PATH = DATA_DIR / "news_reaction.sqlite"

BENCHMARK_TICKER = "SPY"
MARKET_CALENDAR = "NYSE"
MARKET_TIMEZONE = "America/New_York"
DEFAULT_USER_AGENT = "news-reaction-research/0.1"
DEFAULT_RATE_LIMIT_SECONDS = 2.0
DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
HASH_EMBEDDING_DIMS = 64

EVENT_KEYWORDS: dict[str, tuple[str, ...]] = {
    "earnings": (
        "earnings",
        "profit",
        "revenue",
        "quarter",
        "eps",
        "beat estimates",
        "missed estimates",
    ),
    "lawsuit": (
        "lawsuit",
        "sued",
        "litigation",
        "settlement",
        "antitrust",
        "court",
        "probe",
    ),
    "analyst": (
        "upgrade",
        "downgrade",
        "price target",
        "analyst",
        "initiates",
        "overweight",
        "underweight",
    ),
    "product": (
        "launch",
        "unveils",
        "product",
        "release",
        "shipment",
        "approval",
        "fda",
    ),
    "merger": (
        "merger",
        "acquisition",
        "acquire",
        "buyout",
        "takeover",
        "deal",
        "stake",
    ),
    "guidance": (
        "guidance",
        "forecast",
        "outlook",
        "raises forecast",
        "cuts forecast",
        "warns",
    ),
    "regulation": (
        "regulator",
        "regulatory",
        "sec",
        "ftc",
        "doj",
        "ban",
        "rule",
        "investigation",
    ),
    "layoffs": (
        "layoff",
        "layoffs",
        "job cuts",
        "restructuring",
        "cost cuts",
    ),
    "capital_return": (
        "dividend",
        "buyback",
        "repurchase",
        "shareholder return",
        "special dividend",
    ),
}

EVENT_TYPE_KEYWORDS: dict[str, tuple[str, ...]] = {
    "earnings": EVENT_KEYWORDS["earnings"]
    + (
        "results",
        "fiscal",
        "quarterly",
        "annual",
        "net income",
        "operating income",
    ),
    "guidance": EVENT_KEYWORDS["guidance"]
    + (
        "raises guidance",
        "lowers guidance",
        "cuts guidance",
        "raises outlook",
        "lowers outlook",
        "updates outlook",
        "preliminary results",
    ),
    "mna": (
        "merger",
        "acquisition",
        "acquire",
        "acquires",
        "acquired",
        "buyout",
        "takeover",
        "deal",
        "stake",
        "strategic alternatives",
        "joint venture",
        "divestiture",
    ),
    "litigation": EVENT_KEYWORDS["lawsuit"]
    + (
        "class action",
        "complaint",
        "penalty",
        "fine",
        "subpoena",
        "consent order",
    ),
    "product_news": EVENT_KEYWORDS["product"]
    + (
        "commercial launch",
        "partnership",
        "contract",
        "customer win",
        "new platform",
        "clinical trial",
        "phase 1",
        "phase 2",
        "phase 3",
    ),
    "analyst_rating": EVENT_KEYWORDS["analyst"]
    + (
        "rating",
        "buy rating",
        "sell rating",
        "hold rating",
        "coverage",
        "initiated coverage",
    ),
    "macro": (
        "inflation",
        "federal reserve",
        "fed",
        "interest rate",
        "interest rates",
        "tariff",
        "trade policy",
        "recession",
        "gdp",
        "jobs report",
        "unemployment",
        "oil prices",
        "currency",
        "foreign exchange",
        "macro",
    ),
    "regulation": EVENT_KEYWORDS["regulation"],
    "layoffs": EVENT_KEYWORDS["layoffs"],
    "capital_return": EVENT_KEYWORDS["capital_return"],
}

POSITIVE_WORDS = {
    "beat",
    "beats",
    "surge",
    "surges",
    "gain",
    "gains",
    "rise",
    "rises",
    "strong",
    "growth",
    "upgrade",
    "raises",
    "record",
    "profit",
    "tops",
    "approval",
    "wins",
}

NEGATIVE_WORDS = {
    "miss",
    "misses",
    "fall",
    "falls",
    "drop",
    "drops",
    "weak",
    "loss",
    "downgrade",
    "cuts",
    "lawsuit",
    "probe",
    "warning",
    "warns",
    "layoffs",
    "slump",
    "plunge",
}


def ensure_data_dirs() -> None:
    for path in (DATA_DIR, RAW_HTML_DIR, ARTIFACTS_DIR, REFERENCE_DIR, MODELS_DIR):
        path.mkdir(parents=True, exist_ok=True)
