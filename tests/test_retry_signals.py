import json
from argparse import Namespace
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import compete
import quality
import research_plan
import research_trait
import retry_signals
import rsi
from data_models import Post, PostWithContext, ProposedMisleadingNote


class RetrySignalsTests(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.log = self.root / "competition.jsonl"
        self.db = rsi.connect(self.root / "db")
        self.addCleanup(self.db.close)
        compete.initialize(self.db)
        self.trial = rsi.policy(self.db, "writer")
        self.at = datetime(2026, 12, 1, tzinfo=UTC).timestamp()

    def write_events(self, events):
        self.log.write_text(
            json.dumps({"event": "started", "model": "writer"})
            + "\n"
            + "".join(json.dumps(e) + "\n" for e in events)
        )

    def event(self, post, seq, outcome, stage="initial", **extras):
        return {
            "event": "draft_attempt",
            "mode": "test",
            "stage": stage,
            "post_id": post,
            "at": datetime.fromtimestamp(self.at + seq, UTC).isoformat(),
            "outcome": outcome,
            **extras,
        }

    def test_receipts_need_correct_model_time_hash_and_two_completed_initial_decisions(
        self,
    ):
        events = []
        for p in ("1", "2", "3", "4", "5"):
            events += [
                self.event(p, 0, "positive", research_model="other"),
                self.event(p, 1, "error"),
                self.event(p, 2, "DRAFT FAILED EVIDENCE CHECK"),
                self.event(p, 3, "NOT ENOUGH EVIDENCE"),
            ]
            if p != "5":
                events += [
                    self.event(
                        p,
                        4,
                        "positive",
                        verified=True,
                        draft_hash="a",
                        stage="rewrite" if p == "2" else "initial",
                    )
                ]
                self.db.execute(
                    """INSERT INTO submissions(mode,post,at,note_id,stage,draft_digest,receipt_digest)
                                VALUES('test',?,?,?,'confirmed','a',?)""",
                    (p, self.at + (2 if p == "4" else 5), p, "b" if p == "3" else "a"),
                )
                self.db.execute(
                    "INSERT INTO official_quality VALUES('test',?,1,'high',0)", (p,)
                )
        self.write_events(events)
        stats, unsubmitted = retry_signals.history(self.db, "writer", self.log)
        self.assertEqual(unsubmitted, {"5": "prior_evidence_failure"})
        group = stats["prior_evidence_failure"]
        self.assertEqual(group["posts"], 4)
        self.assertEqual(group["three_high_on_initial"], 1)
        self.assertEqual(group["three_high_on_rewrite"], 1)

    @patch("compete.submit_note")
    @patch("compete.get_notes_written", return_value=[])
    @patch("compete.get_eligible_page")
    @patch("compete.assess")
    @patch("rsi_feedback.design")
    def test_single_writer_runs_the_frozen_design_and_tracks_reader_exposure(
        self, design, assess, feed, receipts, submit
    ):
        del receipts
        ids = ["10", "11", "12", "13", "14", "15"]
        for post in ids:
            self.db.execute("INSERT INTO work VALUES('test/writer',?,NULL)", (post,))
        self.db.execute(
            "INSERT INTO quality_assignments(generation,mode,post,arm) VALUES(?,'test','15','incumbent')",
            (self.trial.generation,),
        )
        self.write_events(
            [self.event(p, i, "NOT ENOUGH EVIDENCE") for p in ids for i in (1, 2)]
        )
        base = rsi.ResearchStrategy.decode(self.trial.serving_policy)
        candidate = replace(base, use_request_suggestions=True).encode()
        design.return_value = (
            candidate,
            "use_request_suggestions",
            "Use reader-supplied search leads",
        )
        path = self.root / "plan"
        info = retry_signals.freeze(self.db, "writer", self.log, path, 4, "test")
        self.assertEqual(info["eligible_by_signal"], {"twice_insufficient": 5})
        name = research_plan.register(self.db, "writer", path, self.log)
        cases = research_trait.pending(self.db, "writer", name)
        self.assertEqual(
            sorted([v[0] for v in cases.values()]),
            ["twice_insufficient_control"] * 2 + ["twice_insufficient_designed"] * 2,
        )
        self.assertNotIn("15", cases)
        posts = [
            PostWithContext(
                post=Post(
                    post_id=p,
                    author_id="a",
                    created_at=datetime.now(UTC),
                    text="Claim",
                    media=[],
                ),
                note_request_suggestions=[{"suggestion": "Check the record"}],
            )
            for p in cases
        ]
        feed.return_value = (posts, None)

        def evaluate(post, log, policy, **kwargs):
            pid = post.post.post_id
            self.assertEqual(
                rsi.ResearchStrategy.decode(policy).use_request_suggestions,
                cases[pid][0].endswith("_designed"),
            )
            return compete.Draft(
                "positive",
                ProposedMisleadingNote(
                    post_id=pid,
                    note_text="A record https://example.org",
                    misleading_tags=[],
                ),
                0.5,
                True,
            )

        assess.side_effect = evaluate
        submit.side_effect = lambda note, **kwargs: {
            "data": {"id": "100" + note.post_id}
        }
        args = Namespace(
            model="writer",
            public_corpus=False,
            publish_when_admitted=False,
            log=self.log,
            posts=12,
            workers=4,
            research_plans=[name],
        )
        compete.batch(self.db, args)
        compete.batch(self.db, args)
        self.assertEqual(submit.call_count, 4)
        self.assertTrue(all(call.kwargs["test_mode"] for call in submit.call_args_list))
        with self.db:
            self.db.execute("UPDATE submissions SET receipt_digest=draft_digest")
            self.db.executemany(
                "INSERT INTO official_quality VALUES('test',?,1,'high',0)",
                [(p,) for p in cases],
            )
        for group in research_trait.results(self.db, "writer", name)["arms"].values():
            self.assertEqual(group["attempted_with_reader_suggestions"], 2)
            self.assertEqual(group["three_high_with_reader_suggestions"], 2)
        self.assertEqual(
            quality.summary(self.db, self.trial.generation, "test")["incumbent"][
                "submitted"
            ],
            0,
        )
