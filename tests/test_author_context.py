from argparse import Namespace
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import author_context
import compete
import quality
import rsi
from cnapi.get_api_eligible_posts import (
    _parse_posts_eligible_response,
    get_eligible_page,
    get_original_for_review,
)
from data_models import ProposedMisleadingNote


class AuthorContextTests(TestCase):
    @patch("cnapi.get_api_eligible_posts.run_xurl")
    def test_public_feed_skips_media_even_when_attachment_details_are_missing(self, api):
        row = {"id": "1", "author_id": "a", "text": "Example", "created_at": "2026-12-12T00:00:00Z"}
        pictured = dict(row, attachments={"media_keys": ["photo"]})
        api.return_value = {
            "data": [pictured, dict(row, id="2", referenced_tweets=[{"type": "quoted", "id": "1"}]),
                     dict(row, id="3", referenced_tweets=[{"type": "replied_to", "id": "1"}]),
                     dict(row, id="4")],
            "includes": {"tweets": [pictured]}, "meta": {"next_token": "more"},
        }
        public, cursor = get_eligible_page(100, test_mode=False)
        self.assertEqual(([item.post.post_id for item in public], cursor), (["4"], "more"))
        test, _ = get_eligible_page(100, test_mode=True)
        self.assertEqual(len(test), 4)
        self.assertTrue(get_original_for_review("2").has_media_attachments)

    @patch("cnapi.get_api_eligible_posts.run_xurl")
    def test_flagged_original_or_reference_is_filtered_and_page_cursor_survives(self, api):
        row = {"id": "1", "author_id": "a", "text": "Example", "created_at": "2026-12-12T00:00:00Z"}
        flagged = dict(row, possibly_sensitive=True)
        raw = {"data": [flagged, dict(row, id="2", referenced_tweets=[{"type": "quoted", "id": "1"}]),
                        dict(row, id="3", referenced_tweets=[{"type": "replied_to", "id": "1"}])],
               "includes": {"tweets": [flagged]}, "meta": {"next_token": "more"}}
        api.return_value = raw
        with patch.dict("os.environ", NOTE_WRITER_SKIP_SENSITIVE="1"):
            self.assertEqual(get_eligible_page(100, test_mode=False), ([], "more"))
            self.assertIn("possibly_sensitive", api.call_args.args[0][1])
            self.assertIsNone(get_original_for_review("2"))
            self.assertIn("possibly_sensitive", api.call_args.args[0][1])
            self.assertEqual(len(_parse_posts_eligible_response({"data": [row, dict(row, id="4", possibly_sensitive=False)]})), 2)
        with patch.dict("os.environ", NOTE_WRITER_SKIP_SENSITIVE="0"):
            self.assertEqual(len(_parse_posts_eligible_response(raw)), 3)

    @patch("cnapi.get_api_eligible_posts.run_xurl")
    def test_join_original_and_quoted_authors_without_changing_control(self, api):
        raw = {
            "id": "1",
            "author_id": "a",
            "text": "Our office opened today.",
            "created_at": "2026-12-02T08:00:00Z",
        }
        api.return_value = {
            "data": [dict(raw, referenced_tweets=[{"type": "quoted", "id": "2"}])],
            "includes": {
                "tweets": [dict(raw, id="2", author_id="b")],
                "users": [
                    {"id": "a", "name": "A", "username": "Office_A"},
                    {"id": "b", "name": "B", "username": "Office_B"},
                ],
            },
        }
        [context], _ = get_eligible_page(12, include_authors=True)
        self.assertIn("referenced_tweets.id.author_id", api.call_args.args[0][1])
        self.assertEqual(
            [(row["role"], row["username"]) for row in author_context.labels(context)],
            [("original", "Office_A"), ("quoted", "Office_B")],
        )
        from note_writer.write_note import _get_post_with_context_description_for_prompt

        self.assertNotIn(
            "Office_A", _get_post_with_context_description_for_prompt(context)
        )
        [without_users] = _parse_posts_eligible_response({"data": [raw]})
        self.assertEqual(author_context.labels(without_users), [])
        self.assertIsNone(without_users.post.impression_count)
        [with_metrics] = _parse_posts_eligible_response({
            "data": [dict(raw, public_metrics={"impression_count": 0})]
        })
        self.assertEqual(with_metrics.post.impression_count, 0)

    @patch("compete.get_notes_written", return_value=[])
    @patch("compete.get_eligible_page")
    @patch("compete.assess")
    @patch("compete.submit_note", return_value={"data": {"id": "103"}})
    def test_idle_worker_serves_preassigned_arm_across_errors_and_restart(
        self, submit, assess, feed, notes
    ):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        folder = Path(temp.name)
        db = rsi.connect(folder / "test.db")
        self.addCleanup(db.close)
        compete.initialize(db)
        trial = rsi.policy(db, "fixture")
        args = Namespace(
            model="fixture",
            posts=8,
            workers=4,
            log=folder / "run",
            public_corpus=False,
            publish_when_admitted=False,
            test_author_context=True,
        )
        raw = [
            {
                "id": str(i),
                "author_id": "a",
                "text": "Our library will be open.",
                "created_at": datetime.now(UTC).isoformat(),
            }
            for i in range(1, 5)
        ]
        posts = _parse_posts_eligible_response(
            {"data": raw, "includes": {"users": [{"id": "a", "username": "Library"}]}}
        )
        db.executemany(
            "INSERT INTO work VALUES('test/fixture',?,NULL)",
            [(p.post.post_id,) for p in posts],
        )
        rsi.observe(db, trial, "3", "skipped", "skipped")
        db.execute(
            "INSERT INTO quality_assignments(generation,mode,post,arm) VALUES(?,'test','4','incumbent')",
            (trial.generation,),
        )
        feed.return_value = posts, None
        first = True

        def evaluate(post, log, hint, **kw):
            pid = post.post.post_id
            if "Library" in hint:
                if pid == "1" and first:
                    return compete.Draft("error")
                return compete.Draft(
                    "positive",
                    ProposedMisleadingNote(
                        post_id=pid,
                        note_text="Official opening is tomorrow. https://example.org/notice",
                        misleading_tags=["factual_error"],
                    ),
                    0.5,
                    True,
                )
            return compete.Draft("NO NOTE NEEDED")

        assess.side_effect = evaluate
        compete.batch(db, args)
        self.assertEqual(assess.call_count, 4)
        submit.assert_not_called()  # Post 2's positive shadow is ineligible.
        first = False
        with db:
            db.execute("UPDATE work SET retry_at=0 WHERE retry_at IS NOT NULL")
        other = rsi.connect(folder / "test.db")
        self.addCleanup(other.close)
        compete.batch(other, args)
        self.assertEqual(assess.call_count, 5)
        self.assertEqual(submit.call_args.args[0].post_id, "1")
        self.assertTrue(submit.call_args.kwargs["test_mode"])
        compete.batch(other, args)
        self.assertEqual(assess.call_count, 5)
        notes.return_value = [
            {
                "id": "103",
                "info": {"post_id": "1"},
                "test_result": {
                    "evaluation_outcome": [
                        {"evaluator_type": k, "evaluator_score_bucket": "High"}
                        for k in quality.REQUIRED
                    ]
                },
            }
        ]
        report = compete.sync(other, args.log, "test")["author_context_trial"][
            "fixture"
        ]
        self.assertEqual(report["assigned"], 2)
        self.assertEqual(
            (report["paired"]["comparable"], report["paired"]["errors"]), (1, 1)
        )
        self.assertEqual(
            report["serving_arms"]["attributed"]["official_three_high"]["successful"], 1
        )
        self.assertEqual(
            report["serving_arms"]["control"]["official_three_high"]["submitted"], 0
        )
        self.assertEqual(other.execute("SELECT count(*) FROM pairs").fetchone()[0], 1)
