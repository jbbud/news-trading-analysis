from __future__ import annotations

import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from news_reaction.ingestion import (
    ConservativeGlobeNewswireClient,
    ParsedArticle,
    build_article_row,
    extract_sitemap_entries,
    extract_globenewswire_links,
    extract_sitemap_locations,
    infer_ticker,
    infer_tickers,
    infer_tickers_from_headline,
    ingest_news,
    is_globenewswire_release_url,
    parse_globenewswire_article_html,
    release_headline_from_url,
)
from news_reaction.storage import fetch_articles, upsert_articles
from news_reaction.trading_calendar import TradingCalendar


FIXTURE = Path(__file__).parent / "fixtures" / "globenewswire_release.html"
ROOT_SITEMAP_URL = "https://sitemaps.globenewswire.com/news-en.xml"
JUNE_SITEMAP_URL = "https://sitemaps.globenewswire.com/news/en/2026-06.xml"
MAY_SITEMAP_URL = "https://sitemaps.globenewswire.com/news/en/2026-05.xml"
RELEASE_A = "https://www.globenewswire.com/news-release/2026/06/20/1000000/0/en/Apple-and-Microsoft-Partner-on-Services.html"
RELEASE_B = "https://www.globenewswire.com/news-release/2026/06/18/1000001/0/en/Unmatched-Private-Company-Release.html"
OLD_RELEASE = "https://www.globenewswire.com/news-release/2026/05/01/999999/0/en/Old-Apple-Release.html"


class FakeGlobeNewswireClient(ConservativeGlobeNewswireClient):
    def __init__(self, pages: dict[str, str]) -> None:
        super().__init__(rate_limit_seconds=0)
        self.pages = pages
        self.fetch_calls: list[str] = []

    def fetch(self, url: str, cache: bool = False) -> str:
        self.fetch_calls.append(url)
        return self.pages[url]


def release_html(headline: str, published_at: str, body: str, canonical_url: str = RELEASE_A) -> str:
    return f"""
    <!doctype html>
    <html>
    <head>
      <link rel="canonical" href="{canonical_url}">
      <script type="application/ld+json">
      {{
        "@context": "https://schema.org",
        "@type": "NewsArticle",
        "headline": "{headline}",
        "datePublished": "{published_at}",
        "articleBody": "{body}"
      }}
      </script>
    </head>
    <body><main><h1>{headline}</h1><p>{body}</p></main></body>
    </html>
    """


class IngestionTests(unittest.TestCase):
    def test_release_headline_from_url(self) -> None:
        self.assertEqual(
            release_headline_from_url(RELEASE_A),
            "Apple and Microsoft Partner on Services",
        )

    def test_parse_globenewswire_article_html(self) -> None:
        html = FIXTURE.read_text(encoding="utf-8")
        parsed = parse_globenewswire_article_html(
            html,
            "https://www.globenewswire.com/news-release/2024/01/02/2800000/0/en/Apple-Announces-Analyst-Day-and-Strong-Services-Momentum.html",
        )
        self.assertEqual(parsed.source, "GlobeNewswire")
        self.assertEqual(parsed.headline, "Apple Announces Analyst Day and Strong Services Momentum")
        self.assertIn("Apple Inc. (NASDAQ: AAPL)", parsed.body)
        self.assertEqual(parsed.published_at_utc, "2024-01-02T13:00:00+00:00")
        self.assertNotIn("utm_campaign", parsed.canonical_url)

    def test_globenewswire_url_helpers(self) -> None:
        html = """
        <a href="/news-release/2024/01/02/2800000/0/en/Apple-Release.html">release</a>
        <a href="/api/blocked">blocked</a>
        <a href="/news-release/2024/01/02/2800000/0/en/Apple-Release.html?pdf=1">pdf</a>
        """
        links = extract_globenewswire_links(html, "https://www.globenewswire.com")
        self.assertEqual(
            links,
            ["https://www.globenewswire.com/news-release/2024/01/02/2800000/0/en/Apple-Release.html"],
        )
        self.assertTrue(is_globenewswire_release_url(links[0]))

    def test_sitemap_locations(self) -> None:
        xml = """
        <urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
          <url>
            <loc>https://www.globenewswire.com/news-release/2024/01/02/2800000/0/en/AAPL-release.html</loc>
            <lastmod>2024-01-02T13:00:00Z</lastmod>
          </url>
        </urlset>
        """
        entries = extract_sitemap_entries(xml)
        self.assertEqual(entries[0].last_modified_utc, "2024-01-02T13:00:00+00:00")
        self.assertEqual(
            extract_sitemap_locations(xml),
            ["https://www.globenewswire.com/news-release/2024/01/02/2800000/0/en/AAPL-release.html"],
        )

    def test_recent_sitemap_discovery_sorts_and_filters(self) -> None:
        pages = {
            ROOT_SITEMAP_URL: f"""
            <sitemapindex xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
              <sitemap><loc>{JUNE_SITEMAP_URL}</loc><lastmod>2026-06-21T00:00:00Z</lastmod></sitemap>
              <sitemap><loc>{MAY_SITEMAP_URL}</loc><lastmod>2026-05-31T00:00:00Z</lastmod></sitemap>
            </sitemapindex>
            """,
            JUNE_SITEMAP_URL: f"""
            <urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
              <url><loc>{RELEASE_B}</loc><lastmod>2026-06-18T12:00:00Z</lastmod></url>
              <url><loc>{RELEASE_A}</loc><lastmod>2026-06-20T12:00:00Z</lastmod></url>
            </urlset>
            """,
            MAY_SITEMAP_URL: f"""
            <urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
              <url><loc>{OLD_RELEASE}</loc><lastmod>2026-05-01T12:00:00Z</lastmod></url>
            </urlset>
            """,
        }
        client = FakeGlobeNewswireClient(pages)
        entries = client.discover_recent_release_entries(
            lookback_days=30,
            max_release_count=10,
            reference_dt="2026-06-21T00:00:00+00:00",
        )
        self.assertEqual([entry.url for entry in entries], [RELEASE_A, RELEASE_B])

    def test_recent_sitemap_discovery_zero_limit_uses_full_start_end_window(self) -> None:
        pages = {
            ROOT_SITEMAP_URL: f"""
            <sitemapindex xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
              <sitemap><loc>{JUNE_SITEMAP_URL}</loc><lastmod>2026-06-21T00:00:00Z</lastmod></sitemap>
              <sitemap><loc>{MAY_SITEMAP_URL}</loc><lastmod>2026-05-31T00:00:00Z</lastmod></sitemap>
            </sitemapindex>
            """,
            JUNE_SITEMAP_URL: f"""
            <urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
              <url><loc>{RELEASE_B}</loc><lastmod>2026-06-18T12:00:00Z</lastmod></url>
              <url><loc>{RELEASE_A}</loc><lastmod>2026-06-20T12:00:00Z</lastmod></url>
            </urlset>
            """,
            MAY_SITEMAP_URL: f"""
            <urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
              <url><loc>{OLD_RELEASE}</loc><lastmod>2026-05-01T12:00:00Z</lastmod></url>
            </urlset>
            """,
        }
        client = FakeGlobeNewswireClient(pages)
        entries = client.discover_recent_release_entries(
            lookback_days=30,
            max_release_count=0,
            reference_dt="2026-06-21T23:59:59+00:00",
            start_dt="2026-05-01T00:00:00+00:00",
        )
        self.assertEqual([entry.url for entry in entries], [RELEASE_A, RELEASE_B, OLD_RELEASE])

    def test_article_row_and_duplicate_storage(self) -> None:
        html = FIXTURE.read_text(encoding="utf-8")
        parsed = parse_globenewswire_article_html(
            html,
            "https://www.globenewswire.com/news-release/2024/01/02/2800000/0/en/Apple-Announces-Analyst-Day-and-Strong-Services-Momentum.html",
        )
        row = build_article_row(parsed, "AAPL", "Apple Inc.", calendar=TradingCalendar())
        duplicate = dict(row)
        duplicate["article_id"] = "different-id-same-body"
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "test.sqlite"
            upsert_articles([row, duplicate], db_path)
            rows = fetch_articles(db_path)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["ticker"], "AAPL")
        self.assertEqual(rows[0]["publication_window"], "pre_market")

    def test_infer_ticker_from_release_body(self) -> None:
        html = FIXTURE.read_text(encoding="utf-8")
        parsed = parse_globenewswire_article_html(
            html,
            "https://www.globenewswire.com/news-release/2024/01/02/2800000/0/en/Apple-Announces-Analyst-Day-and-Strong-Services-Momentum.html",
        )
        self.assertEqual(infer_ticker({}, parsed, ["MSFT", "AAPL"]), "AAPL")

    def test_infer_tickers_from_exchange_symbols_and_company_names(self) -> None:
        parsed = ParsedArticle(
            url=RELEASE_A,
            canonical_url=RELEASE_A,
            source="GlobeNewswire",
            headline="Apple and Microsoft expand partnership",
            body="Apple Inc. (NASDAQ: AAPL) and Microsoft Corporation announced a cloud services deal.",
            published_at_utc="2026-06-20T12:00:00+00:00",
        )
        matches = infer_tickers(
            {},
            parsed,
            ["AAPL", "MSFT", "NVDA"],
            {
                "AAPL": {"company": "Apple Inc."},
                "MSFT": {"company": "Microsoft Corporation"},
                "NVDA": {"company": "NVIDIA Corporation"},
            },
        )
        self.assertEqual(matches, ["AAPL", "MSFT"])

    def test_infer_tickers_from_headline(self) -> None:
        matches = infer_tickers_from_headline(
            "Apple and $MSFT Shares Rise After Services Deal",
            ["AAPL", "MSFT", "NVDA"],
            {
                "AAPL": {"company": "Apple Inc."},
                "MSFT": {"company": "Microsoft Corporation"},
                "NVDA": {"company": "NVIDIA Corporation"},
            },
        )
        self.assertEqual(matches, ["AAPL", "MSFT"])

    def test_infer_tickers_returns_empty_for_no_match(self) -> None:
        parsed = ParsedArticle(
            url=RELEASE_B,
            canonical_url=RELEASE_B,
            source="GlobeNewswire",
            headline="Private company announces financing",
            body="A private company announced financing with no listed stock symbol.",
            published_at_utc="2026-06-18T12:00:00+00:00",
        )
        self.assertEqual(infer_tickers({}, parsed, ["AAPL"], {"AAPL": {"company": "Apple Inc."}}), [])

    def test_recent_ingestion_creates_one_row_per_matched_ticker(self) -> None:
        pages = {
            ROOT_SITEMAP_URL: f"""
            <sitemapindex xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
              <sitemap><loc>{JUNE_SITEMAP_URL}</loc><lastmod>2026-06-21T00:00:00Z</lastmod></sitemap>
            </sitemapindex>
            """,
            JUNE_SITEMAP_URL: f"""
            <urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
              <url><loc>{RELEASE_A}</loc><lastmod>2026-06-20T12:00:00Z</lastmod></url>
              <url><loc>{RELEASE_B}</loc><lastmod>2026-06-18T12:00:00Z</lastmod></url>
            </urlset>
            """,
            RELEASE_A: release_html(
                "Apple and Microsoft expand partnership",
                "2026-06-20T12:00:00Z",
                "Apple Inc. (NASDAQ: AAPL) and Microsoft Corporation announced a cloud services deal.",
                canonical_url=RELEASE_A,
            ),
            RELEASE_B: release_html(
                "Private company announces financing",
                "2026-06-18T12:00:00Z",
                "A private company announced financing with no listed stock symbol.",
                canonical_url=RELEASE_B,
            ),
        }
        fake_client = FakeGlobeNewswireClient(pages)
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "test.sqlite"
            with patch("news_reaction.ingestion.ConservativeGlobeNewswireClient", return_value=fake_client):
                output = io.StringIO()
                with contextlib.redirect_stdout(output):
                    rows = ingest_news(
                        tickers=["AAPL", "MSFT"],
                        start="2026-06-01",
                        end="2026-06-21",
                        max_articles_per_ticker=5,
                        db_path=db_path,
                        discovery_mode="recent",
                        discovery_lookback_days=30,
                        max_discovery_releases=10,
                        company_metadata={
                            "AAPL": {"company": "Apple Inc."},
                            "MSFT": {"company": "Microsoft Corporation"},
                        },
                    )
            stored = fetch_articles(db_path)
        self.assertEqual(sorted(row["ticker"] for row in rows), ["AAPL", "MSFT"])
        self.assertEqual(sorted(row["ticker"] for row in stored), ["AAPL", "MSFT"])
        self.assertIn(RELEASE_A, fake_client.fetch_calls)
        self.assertNotIn(RELEASE_B, fake_client.fetch_calls)
        self.assertIn("no target ticker symbol or company name matched", output.getvalue())

    def test_no_headline_gate_allows_body_only_match(self) -> None:
        pages = {
            ROOT_SITEMAP_URL: f"""
            <sitemapindex xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
              <sitemap><loc>{JUNE_SITEMAP_URL}</loc><lastmod>2026-06-21T00:00:00Z</lastmod></sitemap>
            </sitemapindex>
            """,
            JUNE_SITEMAP_URL: f"""
            <urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
              <url><loc>{RELEASE_B}</loc><lastmod>2026-06-18T12:00:00Z</lastmod></url>
            </urlset>
            """,
            RELEASE_B: release_html(
                "Private company announces financing",
                "2026-06-18T12:00:00Z",
                "The financing involves Apple Inc. (NASDAQ: AAPL) as a strategic partner.",
                canonical_url=RELEASE_B,
            ),
        }
        fake_client = FakeGlobeNewswireClient(pages)
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "test.sqlite"
            with patch("news_reaction.ingestion.ConservativeGlobeNewswireClient", return_value=fake_client):
                rows = ingest_news(
                    tickers=["AAPL"],
                    start="2026-06-01",
                    end="2026-06-21",
                    max_articles_per_ticker=5,
                    db_path=db_path,
                    discovery_mode="recent",
                    headline_gate=False,
                    company_metadata={"AAPL": {"company": "Apple Inc."}},
                )
        self.assertEqual([row["ticker"] for row in rows], ["AAPL"])
        self.assertIn(RELEASE_B, fake_client.fetch_calls)

    def test_manual_url_explicit_ticker_bypasses_headline_gate(self) -> None:
        pages = {
            RELEASE_B: release_html(
                "Private company announces financing",
                "2026-06-18T12:00:00Z",
                "A private company announced financing with no listed stock symbol.",
                canonical_url=RELEASE_B,
            )
        }
        fake_client = FakeGlobeNewswireClient(pages)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            urls_file = tmp_path / "urls.csv"
            urls_file.write_text(f"ticker,company,url\nAAPL,Apple Inc.,{RELEASE_B}\n", encoding="utf-8")
            db_path = tmp_path / "test.sqlite"
            with patch("news_reaction.ingestion.ConservativeGlobeNewswireClient", return_value=fake_client):
                rows = ingest_news(
                    tickers=["AAPL"],
                    start="2026-06-01",
                    end="2026-06-21",
                    max_articles_per_ticker=5,
                    db_path=db_path,
                    urls_file=urls_file,
                    headline_gate=True,
                    company_metadata={"AAPL": {"company": "Apple Inc."}},
                )
        self.assertEqual([row["ticker"] for row in rows], ["AAPL"])
        self.assertIn(RELEASE_B, fake_client.fetch_calls)

    def test_fetch_does_not_cache_article_html_unless_enabled(self) -> None:
        class Response:
            text = "<html><body>ok</body></html>"

            @staticmethod
            def raise_for_status() -> None:
                return None

        class Requests:
            @staticmethod
            def get(url, headers, timeout):
                return Response()

        with tempfile.TemporaryDirectory() as tmp:
            html_dir = Path(tmp)
            client = ConservativeGlobeNewswireClient(rate_limit_seconds=0, html_dir=html_dir)
            client.can_fetch = lambda url: True
            with patch.object(client, "_requests", return_value=Requests):
                client.fetch(RELEASE_A, cache=False)
                self.assertEqual(list(html_dir.glob("*.html")), [])
                client.fetch(RELEASE_A, cache=True)
                self.assertEqual(len(list(html_dir.glob("*.html"))), 1)


if __name__ == "__main__":
    unittest.main()
