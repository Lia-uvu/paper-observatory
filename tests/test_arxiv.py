from __future__ import annotations

import sys
import unittest
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "engine" / "src"))

from observatory.sources.arxiv import build_query_url, parse_feed  # noqa: E402


class ArxivAdapterTests(unittest.TestCase):
    def test_parse_feed_normalizes_paper_card_and_preserves_metadata(self) -> None:
        fixture = (ROOT / "tests" / "fixtures" / "arxiv_feed.xml").read_bytes()
        result = parse_feed(fixture, request_url="https://example.test/query")

        self.assertEqual(result.total_results, 1)
        self.assertEqual(result.request_url, "https://example.test/query")
        item = result.items[0]
        self.assertEqual(item.item_id, "arxiv:2605.30232")
        self.assertEqual(item.version, "v2")
        self.assertEqual(
            item.headline,
            "How's it going? Reinforcement learning recruits a functional welfare axis",
        )
        self.assertEqual(item.content, "We study a functional welfare representation in language models.")
        self.assertEqual(item.source_tags, ("cs.AI", "cs.LG"))
        self.assertEqual(item.authors[0].affiliation, "Example Lab")
        self.assertEqual(item.metadata["primary_category"], "cs.AI")
        self.assertEqual(item.metadata["doi"], "10.0000/example")

    def test_query_url_scopes_dates_and_sorting(self) -> None:
        url = build_query_url(
            'all:"model welfare"',
            since=datetime(2026, 7, 1, tzinfo=timezone.utc),
            until=datetime(2026, 7, 8, 23, 59, tzinfo=timezone.utc),
            max_results=25,
        )
        self.assertIn("submittedDate%3A%5B202607010000+TO+202607082359%5D", url)
        self.assertIn("max_results=25", url)
        self.assertIn("sortBy=submittedDate", url)


if __name__ == "__main__":
    unittest.main()

