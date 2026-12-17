from datetime import UTC, datetime
from pathlib import Path
from contextlib import ExitStack
from tempfile import TemporaryDirectory
from unittest import TestCase

import compete
import replay_fresh_abstentions as replay
import rsi
from data_models import Post, PostWithContext, Media


class FreshAbstentionTests(TestCase):
    def post(self, pid):
        return PostWithContext(
            post=Post(
                post_id=pid,
                author_id="42",
                text="An assertion.",
                created_at=datetime.now(UTC),
                media=[],
            )
        )

    def test_freeze_keeps_missing_context_but_excludes_existing_drafts_and_submissions(
        self,
    ):
        with TemporaryDirectory() as d, ExitStack() as connections:
            db = rsi.connect(Path(d) / "test.sqlite")
            connections.callback(db.close)
            compete.initialize(db)
            db.execute(
                "INSERT INTO experiments VALUES(1,'test',NULL,'','','screen','public')"
            )
            for pid, views, age in (
                ("1", 100000, 1),
                ("2", 120000, 60),
                ("3", 99999, 1),
                ("4", 200000, 14400),
                ("5", 200000, 1),
                ("6", 200000, 1),
            ):
                db.execute(
                    "INSERT INTO public_feed_impressions VALUES(?,?,?,?)",
                    (pid, 15000, 15000 - age, views),
                )
                db.execute(
                    "INSERT INTO public_attempts VALUES(0,?,?)", (pid, int(pid == "6"))
                )
            db.execute(
                "INSERT INTO submissions(mode,post,stage) VALUES('public','5','sending')"
            )
            events = [
                dict(
                    event="draft_attempt",
                    mode="public",
                    stage="initial",
                    research_model="test",
                    post_id="1",
                    outcome="NO NOTE NEEDED",
                    attached_images=0,
                )
            ]
            rows = replay.freeze(db, "test", {"1": self.post("1")}, events, 15000)[
                "rows"
            ]
            self.assertEqual([r["id"] for r in rows], ["1", "2"])
            self.assertEqual(rows[0]["intake"], "NO NOTE NEEDED")
            self.assertIsNone(rows[1]["context"])

    def test_only_observed_inputs_enter_their_paired_comparison(self):
        p = self.post("1")
        base = rsi.ResearchStrategy(
            instruction="Check the record.", image_query=True, reader_query=True
        )
        self.assertEqual(set(replay.policies(p, base)), {"repeat"})
        p.note_request_suggestions = [{"suggestion": "Consult the date."}]
        self.assertEqual(set(replay.policies(p, base)), {"repeat", "reader_text"})
        p.post.media = [
            Media(
                media_key="k",
                media_type="photo",
                url="https://pbs.twimg.com/media/x.jpg",
            )
        ]
        for arm, policy in replay.policies(p, base).items():
            s = rsi.ResearchStrategy.decode(policy)
            self.assertEqual(
                (s.use_attached_media, s.use_request_suggestions),
                (arm in ("images", "both"), arm in ("reader_text", "both")),
            )
            self.assertFalse(s.image_query or s.reader_query)
        abstain = dict(outcome="NO NOTE NEEDED", drafted=False, verified=False)
        qualified = dict(outcome="positive", drafted=True, verified=True)
        failed = dict(outcome="error", drafted=False, verified=False)
        result = replay.summary(
            [
                ("NO NOTE NEEDED", {"repeat": abstain, "images": qualified}),
                ("NOT ENOUGH EVIDENCE", {"repeat": qualified, "reader_text": failed}),
            ]
        )
        self.assertEqual(result["comparisons"]["images"]["wins"], 1)
        self.assertEqual(result["comparisons"]["reader_text"]["errors"], 1)
        self.assertEqual(result["comparisons"]["both"]["posts"], 0)
