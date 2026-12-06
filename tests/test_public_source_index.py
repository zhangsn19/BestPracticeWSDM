import sqlite3
from datetime import UTC, date, datetime, timedelta
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from public_source_index import SourceIndex, build, citation_urls, rank_urls
from validate_public_sources import read_post, score_posts


class HistoricalSourceTests(TestCase):
    def test_cutoff_context_exclusion_and_exact_urls(self):
        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        day = date(2026, 11, 2)
        now = datetime(2026, 11, 2, tzinfo=UTC)
        cutoff = int((now - timedelta(hours=48)).timestamp() * 1000)

        def note(nid, post, text):
            return {
                "noteId": nid,
                "tweetId": post,
                "createdAtMillis": cutoff - 2,
                "classification": "MISINFORMED_OR_POTENTIALLY_MISLEADING",
                "summary": text,
            }

        source = "https://example.org/record"
        rows = [
            note("1", "101", "Meridian turbine bearing " + source),
            note("2", "102", "Archipelago holiday https://example.org/2"),
            note("3", "103", "Meridian turbine https://example.org/future"),
        ]
        history = [
            {
                "noteId": str(i),
                "createdAtMillis": cutoff - 2,
                "firstNonNMRStatus": "CURRENTLY_RATED_HELPFUL",
                "timestampMillisOfFirstNonNMRStatus": cutoff if i == 3 else cutoff - 1,
            }
            for i in range(1, 4)
        ]
        self.assertEqual(build(db, rows, history, day), 2)
        index = SourceIndex(db)
        post = SimpleNamespace(
            post=SimpleNamespace(
                post_id="other", text="Meridian turbine", created_at=now
            ),
            quoted_post=None,
            in_reply_to_post=None,
        )
        self.assertEqual(index.lookup(post), [("101", source)])
        post.quoted_post = SimpleNamespace(post_id="101", text="")
        self.assertEqual(index.lookup(post), [])
        post.quoted_post = None
        post.post.created_at -= timedelta(seconds=1)
        self.assertEqual(index.lookup(post), [])
        self.assertEqual(
            citation_urls(
                "https://x.co/user https://u:p@example.com/x https://t.co/a https://example.org/"
            ),
            ["https://x.co/user"],
        )

    def test_repeated_source_ranking_deduplicates_each_donor_post(self):
        hits = [("1", ["a"]), ("2", ["b"]), ("3", ["b"]), ("2", ["c"]), ("2", ["c"])]
        self.assertEqual([u for _, u in rank_urls(hits, "rank")], ["a", "b", "c"])
        self.assertEqual([u for _, u in rank_urls(hits, "repeat")], ["b", "a", "c"])
        result = score_posts(
            [({"target"}, {"rank": ["other"], "repeat": ["a", "target"]})]
        )
        self.assertEqual(result["repeat_only"], 1)
        self.assertEqual(result["repeat"]["mean_reciprocal_rank"], 0.5)

    @patch("validate_public_sources.fetch_excerpt", return_value={"excerpt": "Text"})
    def test_lookup_uses_public_embed_status_url(self, fetch):
        self.assertEqual(read_post("123"), ("available", "Text"))
        fetch.assert_called_once_with("https://x.com/i/status/123")
