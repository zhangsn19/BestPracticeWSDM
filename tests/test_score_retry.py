import json
from argparse import Namespace
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import compete
import quality
import rsi
import score_retry
from data_models import Post, PostWithContext, ProposedMisleadingNote


class ScoreRetryTests(TestCase):
    @patch("compete.get_notes_written", return_value=[])
    @patch("compete.get_eligible_page")
    @patch("compete.submit_note", return_value={"data": {"id": "103"}})
    @patch("compete.evaluate", return_value=0.4)
    @patch("compete.research_post_and_write_note")
    def test_same_research_across_strata_deduplicates_and_reconciles_after_restart(
        self, research, precheck, submit, feed, notes
    ):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        folder = Path(temporary.name)
        db = rsi.connect(folder / "db")
        self.addCleanup(db.close)
        compete.initialize(db)
        trial = rsi.policy(db, "fixture")
        log = folder / "events.jsonl"
        audit = folder / "audit.json"
        audit.write_text(
            json.dumps(
                {
                    "first_score_threshold": -0.75,
                    "checked_at_utc": "2026-12-03T00:00:00Z",
                }
            )
        )
        original = "The field guide was published in 2001. https://example.org/1"
        digest = sha256(original.encode()).hexdigest()
        events = [
            {
                "event": "draft_attempt",
                "verified": True,
                "at": "2026-12-02T00:00:00Z",
                "mode": "test",
                "post_id": str(i),
                "draft_hash": digest,
                "score": score,
            }
            for i, score in enumerate((-0.4, -2, -0.4, 1), 1)
        ]
        log.write_text("".join(json.dumps(e) + "\n" for e in events))
        posts = [
            PostWithContext(
                post=Post(
                    post_id=str(i),
                    author_id="10",
                    created_at=datetime.now(UTC),
                    text="A field guide",
                    media=[],
                )
            )
            for i in range(1, 5)
        ]
        feed.return_value = posts, None
        db.executemany(
            "INSERT INTO work VALUES ('test/fixture',?,NULL)",
            [(p.post.post_id,) for p in posts],
        )
        rsi.observe(db, trial, "3", "skipped", "skipped")
        args = Namespace(
            model="fixture",
            posts=4,
            workers=2,
            public_corpus=False,
            publish_when_admitted=False,
            log=log,
            score_retry=score_retry.load(db, "fixture", audit, log),
        )

        def draft(post, **kwargs):
            pid = post.post.post_id
            self.assertEqual(kwargs["research_hint"], score_retry.INSTRUCTION)
            note = ProposedMisleadingNote(
                post_id=pid,
                note_text=original if pid == "2" else original.replace("2001", "2002"),
                misleading_tags=["factual_error"],
            )
            return SimpleNamespace(note=note, draft=note.note_text, error=None)

        research.side_effect = draft
        compete.batch(db, args)
        self.assertEqual(research.call_count, 2)
        precheck.assert_called_once()
        self.assertEqual(submit.call_args.args[0].post_id, "1")
        self.assertTrue(submit.call_args.kwargs["test_mode"])
        reopened = rsi.connect(folder / "db")
        self.addCleanup(reopened.close)
        args.score_retry = score_retry.load(reopened, "fixture", folder / "absent", log)
        self.assertEqual(args.score_retry.threshold, -0.75)
        compete.batch(reopened, args)
        submit.assert_called_once()
        self.assertEqual(research.call_count, 2)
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
        result = compete.sync(reopened, log, "test")["score_stratified_research"][
            "fixture"
        ]
        self.assertEqual(result["lower"]["unchanged"], 1)
        self.assertEqual(result["nearer"]["official_three_high"]["successful"], 1)
        self.assertEqual(
            reopened.execute("SELECT count(*) FROM pairs").fetchone()[0], 1
        )
