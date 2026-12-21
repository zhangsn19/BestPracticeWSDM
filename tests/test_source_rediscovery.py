"""No credentials, live models, public writes, or real post IDs in these checks."""

import json
import os
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import compete
import ranked_once
import rsi
import writer_session
from data_models import Post, PostWithContext
from draft import Draft
from note_writer import rediscovery as rd


def example(pid, now):
    return PostWithContext(
        post=Post(
            post_id=pid,
            author_id="101",
            created_at=datetime.fromtimestamp(now - 120, UTC),
            text="Hillside public library no longer opens Saturdays",
            media=[],
        ),
        suggested_source_links_with_counts=[{"url": "https://news.example/same"}],
    )


class DiscoveryTests(TestCase):
    def test_web_attempt_requires_a_new_readable_body_and_reuses_verification(self):
        official = "https://library.example/hours"
        with (
            patch.object(
                rd, "plan", return_value=[("Hillside hours", "en"), ("hours", "en")]
            ),
            patch.object(rd, "recovery_lookup") as news,
            patch(
                "note_writer.web_lookup.lookup",
                return_value=[
                    "https://news.example/same",
                    "https://news.example/unreadable",
                    official,
                ],
            ) as web,
            patch.object(
                rd.paratera,
                "read_page",
                side_effect=lambda u, q: "Hillside hours" if u == official else None,
            ),
            patch.object(writer_session, "direct", return_value=None),
            patch.object(ranked_once, "record") as log,
        ):

            def assess(*args, **kwargs):
                self.assertEqual(kwargs["prior_urls"], (official,))
                return Draft(
                    "positive",
                    SimpleNamespace(note_text="Evidence https://news.example/same"),
                    0.7,
                )

            result = ranked_once.research(
                assess,
                self.item,
                Path("unused"),
                "policy",
                "model",
                True,
                rediscover=True,
                web_recovery=True,
                helper_blocks=set(),
            )
            self.assertIsNone(result.note)
            news.assert_not_called()
            web.assert_called_once_with("Hillside hours")
            self.assertTrue(log.call_args.kwargs["web_recovery"])
            self.assertEqual(log.call_args.kwargs["new_pages_opened"], 1)

    def test_only_explicit_news_misses_allow_a_web_attempt(self):
        events = [{"event": "draft_attempt", "post_id": n} for n in "1234567"]
        for n, count in zip("12345", (0, 1, 0, 0, 0)):
            events.append(
                {
                    "event": "alternate_research",
                    "rediscovery": True,
                    "post_id": n,
                    "new_pages_opened": count,
                }
            )
        events.extend(
            [
                {"event": "submitted", "post_id": "3"},
                {"event": "submission_error", "reason": "post_full", "post_id": "4"},
                {
                    "event": "evaluation_error",
                    "reason": "IneligibleEvaluationError",
                    "post_id": "5",
                },
                {"event": "alternate_research", "post_id": "6", "new_pages_opened": 0},
                {"event": "alternate_research", "rediscovery": True, "post_id": "7"},
            ]
        )
        self.assertEqual(rd.eligible(events, unread_only=True), {"1"})

    def test_fresh_draft_reaches_normal_scoring_with_a_negative_score(self):
        source = "https://news.example/revised-timetable"
        draft = Draft(
            "nonpositive",
            SimpleNamespace(note_text="New timetable " + source),
            -0.21,
            True,
        )
        with (
            patch.object(rd, "discover", return_value=[source]),
            patch.object(writer_session, "direct", return_value=draft) as helper,
            patch.object(ranked_once, "record"),
        ):
            result = ranked_once.research(
                None,
                self.item,
                Path("unused"),
                "policy",
                "model",
                True,
                helper_blocks=set(),
                rediscover=True,
            )
        self.assertIs(result, draft)
        self.assertEqual(helper.call_args.args[2], [source])

    def test_known_urls_include_previously_rejected_previews_only_on_same_post(self):
        events = [
            {
                "event": "draft_preview",
                "post_id": k,
                "note_text": "Fact https://sample.example/" + url,
            }
            for k, url in (("1", "first"), ("2", "elsewhere"), ("1", "other"))
        ]
        self.assertEqual(
            rd.known_urls(events, {"1"})["1"],
            ("https://sample.example/first", "https://sample.example/other"),
        )

    def setUp(self):
        self.item = example("101", 1700000000)

    def test_new_pages_only_and_localized_queries(self):
        def lookup(q, *, language):
            if language == "fr":
                return [
                    "https://news.example/same",
                    "https://www.news.example/old/?utm_campaign=test",
                    "https://news.example/missing",
                ]
            return ["https://news.example/fresh", "https://news.example/fresh#anchor"]

        with (
            patch.object(
                rd,
                "plan",
                return_value=[
                    ("bibliothèque municipale", "fr"),
                    ("library hours", "en"),
                ],
            ),
            patch.object(rd, "recovery_lookup", side_effect=lookup) as issue,
            patch.object(
                rd.paratera,
                "read_page",
                side_effect=lambda u, t: (
                    "The Hillside public library" if u.endswith("fresh") else None
                ),
            ) as fetch,
        ):
            metrics = {}
            found = rd.discover(
                self.item, ["https://news.example/old"], "model", metrics
            )
            self.assertEqual(found, ["https://news.example/fresh"])
            self.assertEqual(issue.call_count, 2)
            self.assertEqual(fetch.call_count, 2)
            self.assertEqual(metrics["pages_read"], 1)

    def test_empty_or_untrusted_search_results_do_not_authorize_drafts(self):
        with (
            patch.object(rd, "plan", return_value=[("library hours", "en")]),
            patch.object(
                rd,
                "recovery_lookup",
                return_value=["http://bad.example/item", "https://news.example/x"],
            ),
            patch.object(rd.paratera, "read_page", return_value=None),
            patch.object(writer_session, "direct") as direct,
            patch.object(ranked_once, "record") as log,
        ):
            result = ranked_once.research(
                None,
                self.item,
                Path("unused"),
                "policy",
                "model",
                True,
                helper_blocks=set(),
                rediscover=True,
            )
            direct.assert_not_called()
            self.assertIsNone(result.note)
            self.assertEqual(result.outcome, "NOT ENOUGH EVIDENCE")
            self.assertEqual(log.call_args.kwargs["pages_read"], 0)
            self.assertIsNone(rd.paratera.fresh_research.get())

    def test_plan_never_sends_a_supplied_url_or_handle_to_discovery(self):
        with patch.object(
            rd.llm_util,
            "get_grok_search_json_response",
            return_value={
                "query": "@alice https://invalid.example/q library hours",
                "language": "en",
                "alternative": "Library hours",
                "alternative_language": "EN",
            },
        ):
            terms = rd.plan(self.item, "model")
        self.assertEqual(len(terms), 1)
        self.assertEqual(terms[0][0].lower(), "library hours")

    def test_url_anchors_and_tracking_parameters_do_not_make_new_evidence(self):
        self.assertEqual(
            rd.identity("https://www.example.org/doc?q=7&utm_source=copy#p"),
            rd.identity("https://example.org/doc/?q=7"),
        )
        self.assertNotEqual(
            rd.identity("https://example.org/doc?q=7"),
            rd.identity("https://example.org/doc?q=8"),
        )

    def test_no_cached_text_or_unrelated_citation_replaces_fresh_source(self):
        with (
            patch.object(rd, "discover", return_value=["https://news.example/new"]),
            patch.object(writer_session, "direct", return_value=None),
            patch.object(ranked_once, "record"),
        ):

            def assess(*args, **kw):
                self.assertEqual(kw["prior_urls"], ("https://news.example/new",))
                return Draft(
                    "positive",
                    SimpleNamespace(note_text="Date https://news.example/old"),
                    0.75,
                )

            out = ranked_once.research(
                assess,
                self.item,
                Path("unused"),
                "policy",
                "model",
                True,
                prior_urls=("https://news.example/old",),
                helper_blocks=set(),
                rediscover=True,
            )
            self.assertIsNone(out.note)

    def test_extra_attempt_once_preserves_cooldown_and_submission_guards(self):
        db = rsi.connect(":memory:")
        self.addCleanup(db.close)
        compete.initialize(db)
        now = compete.START + 12000
        root = Path(self.enterContext(TemporaryDirectory()))
        log = root / "log.jsonl"
        args = SimpleNamespace(
            log=log,
            workers=4,
            model="test",
            public_quota_model=None,
            public_scope_publisher=[],
            public_source_rediscovery=True,
        )
        items = [example(pid, now) for pid in ("11", "12", "13", "14", "15")]
        db.execute(
            "CREATE TABLE ranked_once_attempt(post TEXT PRIMARY KEY,checked REAL)"
        )
        db.execute(
            "CREATE TABLE ranked_narrow_retry(post TEXT PRIMARY KEY,checked REAL)"
        )
        for pid in ("11", "12", "13", "14", "15"):
            db.execute("INSERT INTO ranked_once_attempt VALUES (?,?)", (pid, now - 900))
            db.execute("INSERT INTO ranked_narrow_retry VALUES (?,?)", (pid, now - 600))
            compete.record(
                log,
                event="draft_attempt",
                mode="public",
                post_id=pid,
                outcome="NO NOTE NEEDED" if pid == "15" else "NOT ENOUGH EVIDENCE",
            )
        compete.record(
            log,
            event="evaluation_error",
            post_id="12",
            reason="IneligibleEvaluationError",
        )
        compete.record(log, event="submission_error", post_id="13", reason="post_full")
        compete.record(log, event="submitted", post_id="14", mode="public")
        serving = SimpleNamespace(serving_policy="", generation=1)

        def attempt():
            return ranked_once.run(
                db,
                args,
                items,
                None,
                None,
                None,
                now + 90,
                serving,
                4,
                96 * 3600,
                pace={},
            )

        with (
            patch.dict(os.environ, NOTE_SCORE_RETRY="1"),
            patch("ranked_once.time.time", return_value=now),
            writer_session.activate(),
            patch(
                "ranked_once.research",
                side_effect=lambda *a, **kw: Draft("NOT ENOUGH EVIDENCE"),
            ) as worker,
            patch("ranked_once.reader_post_batch", return_value={}),
        ):
            args.public_source_rediscovery = False
            self.assertEqual(attempt(), 0)
            args.public_source_rediscovery = True
            self.assertEqual(attempt(), 2)
            self.assertEqual(
                {call.args[1].post.post_id for call in worker.call_args_list},
                {"11", "15"},
            )
            self.assertTrue(
                all(call.kwargs.get("rediscover") for call in worker.call_args_list)
            )
            self.assertEqual(attempt(), 0)
            for pid, count in (("11", 0), ("15", 2)):
                compete.record(
                    log,
                    event="alternate_research",
                    post_id=pid,
                    rediscovery=True,
                    new_pages_opened=count,
                )
            self.assertEqual(attempt(), 0)
            args.public_web_recovery = True
            with patch("note_writer.web_lookup.available", return_value=False):
                self.assertEqual(attempt(), 0)
            with patch("note_writer.web_lookup.available", return_value=True):
                self.assertEqual(attempt(), 1)
                self.assertTrue(worker.call_args.kwargs["web_recovery"])
                self.assertEqual(worker.call_args.args[1].post.post_id, "11")
                self.assertEqual(attempt(), 0)
            self.assertEqual(
                db.execute("SELECT max(checked) FROM ranked_narrow_retry").fetchone()[
                    0
                ],
                now - 600,
            )
            # The first ordinary retry after the cooldown must not require
            # tables belonging to the separate, disabled wide-retry mode.
            db.execute(
                "UPDATE ranked_narrow_retry SET checked=? WHERE post='11'",
                (now - 22000,),
            )
            self.assertEqual(attempt(), 1)
            self.assertFalse(worker.call_args.kwargs.get("rediscover", False))
            self.assertFalse(worker.call_args.kwargs.get("web_recovery", False))
        events = [json.loads(line) for line in log.read_text().splitlines()]
        self.assertEqual(
            next(r for r in events if r["event"] == "public_quota_batch")[
                "rediscovery"
            ],
            2,
        )
