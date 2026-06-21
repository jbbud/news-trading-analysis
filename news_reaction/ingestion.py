from __future__ import annotations

import csv
import json
import re
import time
import urllib.robotparser
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from html.parser import HTMLParser
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urljoin, urlparse

from .config import DEFAULT_RATE_LIMIT_SECONDS, DEFAULT_USER_AGENT, RAW_HTML_DIR
from .storage import upsert_articles
from .trading_calendar import TradingCalendar, default_calendar
from .utils import (
    canonicalize_url,
    normalize_whitespace,
    parse_utc_datetime,
    stable_hash,
    utc_now,
)

GLOBENEWSWIRE_HOSTS = {"www.globenewswire.com", "globenewswire.com"}
GLOBENEWSWIRE_SITEMAP_HOSTS = {"sitemaps.globenewswire.com"}
GLOBENEWSWIRE_ROBOTS_URL = "https://www.globenewswire.com/robots.txt"
GLOBENEWSWIRE_NEWS_SITEMAP = "https://sitemaps.globenewswire.com/news-en.xml"


@dataclass(frozen=True)
class ParsedArticle:
    url: str
    canonical_url: str
    source: str
    headline: str
    body: str
    published_at_utc: str


@dataclass(frozen=True)
class SitemapEntry:
    url: str
    last_modified_utc: str | None = None


class _FallbackArticleParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.in_title = False
        self.in_script = False
        self.current_tag: str | None = None
        self.script_attrs: dict[str, str] = {}
        self.title_parts: list[str] = []
        self.paragraphs: list[str] = []
        self.scripts: list[str] = []
        self.meta: dict[str, str] = {}
        self.links: dict[str, str] = {}

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = {key.lower(): value or "" for key, value in attrs}
        self.current_tag = tag.lower()
        if tag.lower() == "title":
            self.in_title = True
        if tag.lower() == "script":
            self.in_script = True
            self.script_attrs = attr_map
        if tag.lower() == "meta":
            key = (attr_map.get("property") or attr_map.get("name") or "").lower()
            if key and attr_map.get("content"):
                self.meta[key] = attr_map["content"]
        if tag.lower() == "link":
            rel = attr_map.get("rel", "").lower()
            if rel == "canonical" and attr_map.get("href"):
                self.links["canonical"] = attr_map["href"]

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() == "title":
            self.in_title = False
        if tag.lower() == "script":
            self.in_script = False
            self.script_attrs = {}
        self.current_tag = None

    def handle_data(self, data: str) -> None:
        text = normalize_whitespace(data)
        if not text:
            return
        if self.in_title:
            self.title_parts.append(text)
        elif self.in_script and self.script_attrs.get("type") == "application/ld+json":
            self.scripts.append(data)
        elif self.current_tag in {"p", "li"}:
            self.paragraphs.append(text)


def _json_ld_objects(payload: Any) -> list[dict[str, Any]]:
    if isinstance(payload, dict):
        objects = [payload]
        graph = payload.get("@graph")
        if isinstance(graph, list):
            objects.extend(item for item in graph if isinstance(item, dict))
        return objects
    if isinstance(payload, list):
        return [item for item in payload if isinstance(item, dict)]
    return []


def _extract_json_ld(html: str) -> list[dict[str, Any]]:
    objects: list[dict[str, Any]] = []
    try:
        from bs4 import BeautifulSoup
    except ImportError:
        parser = _FallbackArticleParser()
        parser.feed(html)
        scripts = parser.scripts
    else:
        soup = BeautifulSoup(html, "lxml")
        scripts = [
            script.string or script.get_text()
            for script in soup.find_all("script", type="application/ld+json")
        ]

    for raw in scripts:
        if not raw:
            continue
        try:
            objects.extend(_json_ld_objects(json.loads(raw)))
        except json.JSONDecodeError:
            continue
    return objects


def _article_from_json_ld(objects: list[dict[str, Any]]) -> dict[str, Any]:
    for obj in objects:
        kind = obj.get("@type")
        kinds = kind if isinstance(kind, list) else [kind]
        if any(value in {"NewsArticle", "Article", "ReportageNewsArticle"} for value in kinds):
            return obj
    return {}


def _parse_article_html(
    html: str,
    url: str,
    source: str,
    body_selectors: tuple[str, ...],
) -> ParsedArticle:
    canonical_url = canonicalize_url(url)
    objects = _extract_json_ld(html)
    json_article = _article_from_json_ld(objects)

    try:
        from bs4 import BeautifulSoup
    except ImportError:
        parser = _FallbackArticleParser()
        parser.feed(html)
        headline = normalize_whitespace(
            json_article.get("headline")
            or parser.meta.get("og:title")
            or " ".join(parser.title_parts)
        )
        body = normalize_whitespace(json_article.get("articleBody") or " ".join(parser.paragraphs))
        published = (
            json_article.get("datePublished")
            or parser.meta.get("article:published_time")
            or parser.meta.get("datepublished")
            or parser.meta.get("date")
        )
        canonical_url = canonicalize_url(parser.links.get("canonical") or canonical_url)
    else:
        soup = BeautifulSoup(html, "lxml")
        canonical_tag = soup.find("link", rel="canonical")
        if canonical_tag and canonical_tag.get("href"):
            canonical_url = canonicalize_url(canonical_tag["href"])

        headline = normalize_whitespace(json_article.get("headline") or "")
        if not headline:
            h1 = soup.find("h1")
            headline = normalize_whitespace(h1.get_text(" ") if h1 else "")
        if not headline:
            meta_title = (
                soup.find("meta", property="og:title")
                or soup.find("meta", attrs={"name": "title"})
                or soup.find("meta", attrs={"name": "twitter:title"})
            )
            headline = normalize_whitespace(meta_title.get("content", "") if meta_title else "")

        body = normalize_whitespace(json_article.get("articleBody") or "")
        if not body:
            paragraphs: list[str] = []
            for selector in body_selectors:
                nodes = soup.select(selector)
                if not nodes:
                    continue
                if any(node.name in {"p", "li"} for node in nodes):
                    paragraphs = [normalize_whitespace(node.get_text(" ")) for node in nodes]
                else:
                    paragraphs = [
                        normalize_whitespace(child.get_text(" "))
                        for node in nodes
                        for child in node.find_all(["p", "li"])
                    ]
                    if not paragraphs:
                        paragraphs = [normalize_whitespace(node.get_text(" ")) for node in nodes]
                paragraphs = [paragraph for paragraph in paragraphs if paragraph]
                if paragraphs:
                    break
            body = normalize_whitespace(" ".join(paragraphs))

        published = json_article.get("datePublished")
        if not published:
            meta_time = (
                soup.find("meta", property="article:published_time")
                or soup.find("meta", attrs={"name": "datePublished"})
                or soup.find("meta", attrs={"name": "pubdate"})
                or soup.find("meta", attrs={"name": "date"})
            )
            published = meta_time.get("content") if meta_time else None
        if not published:
            time_tag = soup.find("time")
            published = time_tag.get("datetime") if time_tag else None

    if not headline:
        raise ValueError(f"Could not parse headline from {url}")
    if not body:
        raise ValueError(f"Could not parse article body from {url}")
    if not published:
        raise ValueError(f"Could not parse publication timestamp from {url}")

    return ParsedArticle(
        url=url,
        canonical_url=canonical_url,
        source=source,
        headline=headline,
        body=body,
        published_at_utc=parse_utc_datetime(str(published)).isoformat(),
    )


def parse_globenewswire_article_html(html: str, url: str) -> ParsedArticle:
    return _parse_article_html(
        html=html,
        url=url,
        source="GlobeNewswire",
        body_selectors=(
            "[itemprop='articleBody']",
            "div.main-body-container",
            "div.release-body",
            "div.article-body",
            "div.news-release-content",
            "div#release-body",
            "article",
            "main",
        ),
    )


def parse_cnbc_article_html(html: str, url: str) -> ParsedArticle:
    return _parse_article_html(
        html=html,
        url=url,
        source="CNBC",
        body_selectors=(
            "div.ArticleBody-articleBody p",
            "div[data-module='ArticleBody'] p",
            "article p",
        ),
    )


class ConservativeGlobeNewswireClient:
    def __init__(
        self,
        user_agent: str = DEFAULT_USER_AGENT,
        rate_limit_seconds: float = DEFAULT_RATE_LIMIT_SECONDS,
        html_dir: Path = RAW_HTML_DIR,
        sitemap_url: str = GLOBENEWSWIRE_NEWS_SITEMAP,
    ) -> None:
        self.user_agent = user_agent
        self.rate_limit_seconds = rate_limit_seconds
        self.html_dir = html_dir
        self.sitemap_url = sitemap_url
        self._last_fetch = 0.0
        self._robots: urllib.robotparser.RobotFileParser | None = None

    def _requests(self):
        try:
            import requests
        except ImportError as exc:
            raise RuntimeError("Install requests to fetch GlobeNewswire pages.") from exc
        return requests

    def robots(self) -> urllib.robotparser.RobotFileParser:
        if self._robots is not None:
            return self._robots
        parser = urllib.robotparser.RobotFileParser()
        parser.set_url(GLOBENEWSWIRE_ROBOTS_URL)
        try:
            parser.read()
        except Exception:
            parser.parse([])
        self._robots = parser
        return parser

    def can_fetch(self, url: str) -> bool:
        parsed = urlparse(url)
        host = parsed.netloc.lower()
        if host not in GLOBENEWSWIRE_HOSTS | GLOBENEWSWIRE_SITEMAP_HOSTS:
            return False
        if "pdf=1" in parsed.query.lower():
            return False
        if host in GLOBENEWSWIRE_SITEMAP_HOSTS:
            return True
        return self.robots().can_fetch(self.user_agent, url)

    def fetch(self, url: str, cache: bool = False) -> str:
        canonical = canonicalize_url(url)
        cache_path = self.html_dir / f"{stable_hash(canonical)}.html"
        if cache and cache_path.exists():
            return cache_path.read_text(encoding="utf-8")

        if not self.can_fetch(canonical):
            raise PermissionError(f"robots.txt disallows fetching {canonical}")

        elapsed = time.monotonic() - self._last_fetch
        if elapsed < self.rate_limit_seconds:
            time.sleep(self.rate_limit_seconds - elapsed)

        requests = self._requests()
        response = requests.get(canonical, headers={"User-Agent": self.user_agent}, timeout=20)
        self._last_fetch = time.monotonic()
        response.raise_for_status()
        html = response.text
        if cache:
            self.html_dir.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(html, encoding="utf-8")
        return html

    def discover_urls_for_ticker(self, ticker: str, limit: int) -> list[str]:
        sitemap_urls = self.discover_release_urls_from_sitemaps(max_child_sitemaps=4)
        ticker_pattern = re.compile(rf"(^|[^a-z0-9]){re.escape(ticker.lower())}([^a-z0-9]|$)")
        candidates = [
            url
            for url in sitemap_urls
            if is_globenewswire_release_url(url) and ticker_pattern.search(url.lower())
        ]
        return _dedupe_urls(candidates)[:limit]

    def discover_release_urls_from_sitemaps(self, max_child_sitemaps: int = 4) -> list[str]:
        entries = self.discover_recent_release_entries(
            lookback_days=3650,
            max_release_count=10_000,
            max_child_sitemaps=max_child_sitemaps,
        )
        return [entry.url for entry in entries]

    def discover_recent_release_entries(
        self,
        lookback_days: int = 30,
        max_release_count: int | None = 500,
        max_child_sitemaps: int | None = None,
        reference_dt: datetime | None = None,
        start_dt: datetime | None = None,
    ) -> list[SitemapEntry]:
        if max_release_count is not None and max_release_count < 0:
            raise ValueError("max_release_count must be >= 0; use 0 for no release cap")
        unlimited_releases = max_release_count in {None, 0}
        reference = reference_dt or utc_now()
        reference = parse_utc_datetime(reference)
        since = reference - timedelta(days=lookback_days)
        if start_dt is not None:
            parsed_start = parse_utc_datetime(start_dt)
            since = parsed_start if unlimited_releases else max(since, parsed_start)

        root_xml = self.fetch(self.sitemap_url)
        root_entries = extract_sitemap_entries(root_xml)
        releases = [
            entry
            for entry in root_entries
            if is_globenewswire_release_url(entry.url)
            and since <= sitemap_sort_datetime(entry) <= reference
        ]
        child_sitemaps = [
            entry
            for entry in root_entries
            if urlparse(entry.url).netloc.lower() in GLOBENEWSWIRE_SITEMAP_HOSTS
            and entry.url.endswith(".xml")
            and sitemap_entry_overlaps_window(entry, since, reference)
        ]
        child_sitemaps.sort(key=sitemap_sort_datetime, reverse=True)
        if max_child_sitemaps is not None:
            child_sitemaps = child_sitemaps[:max_child_sitemaps]

        for sitemap_entry in child_sitemaps:
            try:
                child_xml = self.fetch(sitemap_entry.url)
            except Exception:
                continue
            for entry in extract_sitemap_entries(child_xml):
                if not is_globenewswire_release_url(entry.url):
                    continue
                entry_dt = sitemap_sort_datetime(entry)
                if entry_dt < since or entry_dt > reference:
                    continue
                releases.append(entry)
            if not unlimited_releases and len(releases) >= max_release_count:
                break

        deduped = dedupe_sitemap_entries(releases)
        deduped.sort(key=sitemap_sort_datetime, reverse=True)
        if unlimited_releases:
            return deduped
        return deduped[:max_release_count]


def extract_sitemap_entries(xml_text: str) -> list[SitemapEntry]:
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return []
    entries: list[SitemapEntry] = []
    for parent in root:
        loc: str | None = None
        lastmod: str | None = None
        for child in parent:
            tag = child.tag.rsplit("}", 1)[-1].lower()
            if tag == "loc" and child.text:
                loc = canonicalize_url(child.text)
            elif tag == "lastmod" and child.text:
                lastmod = _parse_optional_utc_iso(child.text)
        if loc:
            entries.append(SitemapEntry(url=loc, last_modified_utc=lastmod))
    if entries:
        return entries

    locations: list[SitemapEntry] = []
    for element in root.iter():
        if element.tag.endswith("loc") and element.text:
            locations.append(SitemapEntry(url=canonicalize_url(element.text)))
    return locations


def extract_sitemap_locations(xml_text: str) -> list[str]:
    return [entry.url for entry in extract_sitemap_entries(xml_text)]


def extract_globenewswire_links(html: str, base_url: str) -> list[str]:
    try:
        from bs4 import BeautifulSoup
    except ImportError:
        hrefs = re.findall(r"href=[\"']([^\"']+)[\"']", html, flags=re.I)
    else:
        soup = BeautifulSoup(html, "lxml")
        hrefs = [anchor.get("href", "") for anchor in soup.find_all("a")]

    urls: list[str] = []
    for href in hrefs:
        if not href:
            continue
        url = canonicalize_url(urljoin(base_url, href))
        if is_globenewswire_release_url(url):
            urls.append(url)
    return _dedupe_urls(urls)


def is_globenewswire_release_url(url: str) -> bool:
    parsed = urlparse(url)
    return (
        parsed.netloc.lower() in GLOBENEWSWIRE_HOSTS
        and "/news-release/" in parsed.path
        and parsed.path.endswith(".html")
        and "pdf=1" not in parsed.query.lower()
    )


def release_headline_from_url(url: str) -> str:
    parsed = urlparse(url)
    slug = Path(parsed.path).name
    if slug.lower().endswith(".html"):
        slug = slug[:-5]
    slug = unquote(slug)
    slug = re.sub(r"[-_]+", " ", slug)
    return normalize_whitespace(slug)


def dedupe_sitemap_entries(entries: list[SitemapEntry]) -> list[SitemapEntry]:
    deduped: list[SitemapEntry] = []
    seen: set[str] = set()
    for entry in entries:
        canonical = canonicalize_url(entry.url)
        if canonical in seen:
            continue
        seen.add(canonical)
        deduped.append(SitemapEntry(url=canonical, last_modified_utc=entry.last_modified_utc))
    return deduped


def sitemap_sort_datetime(entry: SitemapEntry) -> datetime:
    if entry.last_modified_utc:
        return parse_utc_datetime(entry.last_modified_utc)
    url_date = release_date_from_url(entry.url)
    if url_date:
        return datetime.combine(url_date, datetime.max.time(), tzinfo=timezone.utc)
    month_bounds = sitemap_month_bounds(entry.url)
    if month_bounds:
        return datetime.combine(month_bounds[1], datetime.max.time(), tzinfo=timezone.utc)
    return datetime.min.replace(tzinfo=timezone.utc)


def sitemap_entry_overlaps_window(entry: SitemapEntry, start_dt: datetime, end_dt: datetime) -> bool:
    month_bounds = sitemap_month_bounds(entry.url)
    if month_bounds:
        month_start = datetime.combine(month_bounds[0], datetime.min.time(), tzinfo=timezone.utc)
        month_end = datetime.combine(month_bounds[1], datetime.max.time(), tzinfo=timezone.utc)
        return month_start <= end_dt and month_end >= start_dt
    entry_dt = sitemap_sort_datetime(entry)
    return start_dt <= entry_dt <= end_dt


def sitemap_month_bounds(url: str) -> tuple[date, date] | None:
    match = re.search(r"/(\d{4})-(\d{2})\.xml$", url)
    if not match:
        return None
    year = int(match.group(1))
    month = int(match.group(2))
    if month == 12:
        next_month = date(year + 1, 1, 1)
    else:
        next_month = date(year, month + 1, 1)
    start = date(year, month, 1)
    return start, next_month - timedelta(days=1)


def release_date_from_url(url: str) -> date | None:
    match = re.search(r"/news-release/(\d{4})/(\d{2})/(\d{2})/", url)
    if not match:
        return None
    return date(int(match.group(1)), int(match.group(2)), int(match.group(3)))


def _parse_optional_utc_iso(value: str) -> str | None:
    try:
        return parse_utc_datetime(value).isoformat()
    except Exception:
        return None


def _dedupe_urls(urls: list[str]) -> list[str]:
    deduped: list[str] = []
    seen: set[str] = set()
    for url in urls:
        canonical = canonicalize_url(url)
        if canonical in seen:
            continue
        seen.add(canonical)
        deduped.append(canonical)
    return deduped


def read_url_file(path: Path) -> list[dict[str, str]]:
    text = path.read_text(encoding="utf-8-sig").strip()
    if not text:
        return []
    first_line = text.splitlines()[0]
    if "," in first_line and "url" in first_line.lower():
        rows: list[dict[str, str]] = []
        reader = csv.DictReader(text.splitlines())
        for row in reader:
            if row.get("url"):
                rows.append({key: value for key, value in row.items() if value})
        return rows
    return [{"url": line.strip()} for line in text.splitlines() if line.strip()]


def build_article_row(
    parsed: ParsedArticle,
    ticker: str,
    company: str | None = None,
    calendar: TradingCalendar | None = None,
    fetched_at: datetime | None = None,
) -> dict[str, Any]:
    calendar = calendar or default_calendar()
    fetched = fetched_at or utc_now()
    alignment = calendar.align_publication_time(parsed.published_at_utc)
    body_hash = stable_hash(normalize_whitespace(parsed.body).lower())
    article_id = stable_hash(f"{ticker.upper()}|{parsed.canonical_url}|{body_hash}")[:32]
    return {
        "article_id": article_id,
        "ticker": ticker.upper(),
        "company": company or "",
        "url": parsed.url,
        "source": parsed.source,
        "headline": parsed.headline,
        "body": parsed.body,
        "published_at_utc": parsed.published_at_utc,
        "fetched_at_utc": fetched.isoformat(),
        "publication_window": alignment.publication_window,
        "aligned_session": alignment.aligned_session,
        "entry_price_field": alignment.entry_price_field,
        "entry_time_utc": alignment.entry_time_utc,
        "canonical_url": parsed.canonical_url,
        "body_hash": body_hash,
    }


def infer_ticker(candidate: dict[str, str], parsed: ParsedArticle, tickers: list[str]) -> str:
    matches = infer_tickers(
        candidate=candidate,
        parsed=parsed,
        tickers=tickers,
        company_metadata=None,
        allow_single_ticker_fallback=True,
        include_body=True,
        allow_plain_ticker=False,
    )
    return matches[0] if len(matches) == 1 else ""


def infer_tickers(
    candidate: dict[str, str],
    parsed: ParsedArticle,
    tickers: list[str],
    company_metadata: dict[str, dict[str, Any]] | None = None,
    allow_single_ticker_fallback: bool = False,
    include_body: bool = True,
    allow_plain_ticker: bool = False,
) -> list[str]:
    explicit = (candidate.get("ticker") or candidate.get("symbol") or "").upper()
    if explicit:
        return [explicit]
    normalized_tickers = sorted({ticker.upper() for ticker in tickers})
    if allow_single_ticker_fallback and len(normalized_tickers) == 1:
        return [normalized_tickers[0]]

    text = parsed.headline if not include_body else f"{parsed.headline}\n{parsed.body}"
    matches: set[str] = set()
    for ticker in normalized_tickers:
        if ticker_has_explicit_market_mention(text, ticker) or (
            allow_plain_ticker and ticker_has_plain_ticker_mention(text, ticker)
        ):
            matches.add(ticker)
            continue
        metadata = (company_metadata or {}).get(ticker, {})
        company = str(metadata.get("company") or "")
        if company and company_name_appears(text, company):
            matches.add(ticker)
    return sorted(matches)


def infer_tickers_from_headline(
    headline: str,
    tickers: list[str],
    company_metadata: dict[str, dict[str, Any]] | None = None,
) -> list[str]:
    parsed = ParsedArticle(
        url="",
        canonical_url="",
        source="",
        headline=headline,
        body="",
        published_at_utc="1970-01-01T00:00:00+00:00",
    )
    return infer_tickers(
        candidate={},
        parsed=parsed,
        tickers=tickers,
        company_metadata=company_metadata,
        include_body=False,
        allow_plain_ticker=True,
    )


def ticker_has_explicit_market_mention(text: str, ticker: str) -> bool:
    variants = {ticker, ticker.replace("-", "."), ticker.replace(".", "-")}
    for variant in variants:
        escaped = re.escape(variant)
        patterns = [
            rf"(?<![A-Z0-9])\${escaped}\b",
            rf"\b(?:NASDAQ|NYSE|NYSE AMERICAN|NYSEAMERICAN|AMEX|CBOE|OTC)\s*:\s*{escaped}\b",
            rf"\b{escaped}\s+(?:shares|stock|common stock)\b",
        ]
        if any(re.search(pattern, text, flags=re.IGNORECASE) for pattern in patterns):
            return True
    return False


def ticker_has_plain_ticker_mention(text: str, ticker: str) -> bool:
    if len(ticker) < 2:
        return False
    variants = {ticker, ticker.replace("-", "."), ticker.replace(".", "-")}
    for variant in variants:
        escaped = re.escape(variant)
        if re.search(rf"(?<![A-Z0-9]){escaped}(?![A-Z0-9])", text):
            return True
    return False


def company_name_appears(text: str, company: str) -> bool:
    aliases = company_aliases(company)
    if not aliases:
        return False
    normalized_text = normalize_company_text(text)
    for alias in aliases:
        pattern = rf"(?<![a-z0-9]){re.escape(alias)}(?![a-z0-9])"
        if re.search(pattern, normalized_text):
            return True
    return False


def company_aliases(company: str) -> list[str]:
    normalized = normalize_company_text(company)
    aliases = {normalized}
    stripped = re.sub(
        r"\b(incorporated|inc|corporation|corp|company|co|plc|ltd|limited|class a|class b|common stock)\b",
        "",
        normalized,
    )
    stripped = normalize_whitespace(stripped).lower()
    if len(stripped) >= 4:
        aliases.add(stripped)
    return sorted(alias for alias in aliases if len(alias) >= 4)


def normalize_company_text(text: str) -> str:
    text = text.lower().replace("&", " and ")
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return normalize_whitespace(text)


def ingest_news(
    tickers: list[str],
    start: str | None,
    end: str | None,
    max_articles_per_ticker: int,
    db_path: Path,
    urls_file: Path | None = None,
    source: str = "globenewswire",
    discovery_mode: str = "recent",
    discovery_lookback_days: int = 30,
    max_discovery_releases: int = 500,
    company_metadata: dict[str, dict[str, Any]] | None = None,
    headline_gate: bool = True,
    cache_article_html: bool = False,
) -> list[dict[str, Any]]:
    if source.lower() != "globenewswire":
        raise ValueError("Only GlobeNewswire ingestion is currently supported.")

    client = ConservativeGlobeNewswireClient()
    calendar = default_calendar()
    rows: list[dict[str, Any]] = []
    start_dt = parse_utc_datetime(f"{start}T00:00:00+00:00") if start else None
    end_dt = parse_utc_datetime(f"{end}T23:59:59+00:00") if end else None
    normalized_tickers = [ticker.upper() for ticker in tickers]

    company_metadata = {ticker.upper(): metadata for ticker, metadata in (company_metadata or {}).items()}

    if urls_file:
        candidates = read_url_file(urls_file)
    elif discovery_mode == "recent":
        entries = client.discover_recent_release_entries(
            lookback_days=discovery_lookback_days,
            max_release_count=max_discovery_releases,
            reference_dt=end_dt,
            start_dt=start_dt,
        )
        candidates = [{"url": entry.url, "sitemap_last_modified_utc": entry.last_modified_utc or ""} for entry in entries]
    elif discovery_mode == "ticker-url":
        candidates = []
        for ticker in normalized_tickers:
            for url in client.discover_urls_for_ticker(ticker, max_articles_per_ticker):
                candidates.append({"ticker": ticker, "url": url})
    else:
        raise ValueError("discovery_mode must be 'recent' or 'ticker-url'")

    for candidate in candidates:
        url = candidate["url"]
        try:
            if headline_gate and not urls_file and "ticker" not in candidate and "symbol" not in candidate:
                headline_candidate = release_headline_from_url(url)
                gate_tickers = infer_tickers_from_headline(
                    headline=headline_candidate,
                    tickers=normalized_tickers,
                    company_metadata=company_metadata,
                )
                if not gate_tickers:
                    print(
                        "Skipping "
                        f"{url}: could not infer ticker from headline; "
                        "no target ticker symbol or company name matched"
                    )
                    continue
                candidate["headline_gate_tickers"] = ",".join(gate_tickers)

            html = client.fetch(url, cache=cache_article_html)
            parsed = parse_globenewswire_article_html(html, url)
            matched_tickers = infer_tickers(
                candidate=candidate,
                parsed=parsed,
                tickers=normalized_tickers,
                company_metadata=company_metadata,
                allow_single_ticker_fallback=bool(urls_file),
                include_body=bool(urls_file) or not headline_gate,
                allow_plain_ticker=not bool(urls_file),
            )
            if not matched_tickers:
                hint = (
                    "add a ticker column to the URL file"
                    if urls_file
                    else "no target ticker symbol or company name matched"
                )
                print(f"Skipping {url}: could not infer ticker; {hint}")
                continue
            published = parse_utc_datetime(parsed.published_at_utc)
            if start_dt and published < start_dt:
                continue
            if end_dt and published > end_dt:
                continue
            for ticker in matched_tickers:
                rows.append(
                    build_article_row(
                        parsed=parsed,
                        ticker=ticker,
                        company=candidate.get("company") or company_metadata.get(ticker, {}).get("company") or "",
                        calendar=calendar,
                    )
                )
        except Exception as exc:
            print(f"Skipping {url}: {exc}")
            continue

    upsert_articles(rows, db_path)
    return rows
