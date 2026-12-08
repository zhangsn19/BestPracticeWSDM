import json
import time
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import compete
import public_replay_delivery as delivery
import replay_recheck
import rsi
import rsi_feedback
from data_models import Post, PostWithContext, ProposedMisleadingNote
from draft import Draft


class ReplayDeliveryTests(TestCase):
    def setUp(self):
        work = TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.db = rsi.connect(self.root / "writer.db")
        self.addCleanup(self.db.close)
        compete.initialize(self.db)
        self.model = "sample"
        self.pid = "12345"
        self.post = PostWithContext(
            post=Post(
                post_id=self.pid,
                author_id="10",
                text="A claim.",
                created_at=datetime.now(UTC),
                media=[],
            )
        )
        self.note = ProposedMisleadingNote(
            post_id=self.pid,
            note_text="The record dates the opening to 2019. https://example.com/record",
            misleading_tags=["missing_important_context"],
        )
        orig = self.note.model_copy(
            update={"note_text": "The source reports 2019. https://example.com/record"}
        )
        self.parent = {
            "original": orig.note_text,
            "digest": sha256(orig.note_text.encode()).hexdigest(),
            "context": self.post.model_dump(mode="json"),
        }
        trial = rsi.policy(self.db, self.model, mode="public")
        draft = Draft("nonpositive", orig, -1)
        rsi_feedback.remember_examples(
            self.db, "public", self.post, trial, (draft, None, "incumbent", draft)
        )
        self.db.execute(
            "INSERT INTO work(mode,post,retry_at) VALUES(?,?,NULL)",
            ("public/" + self.model, self.pid),
        )
        self.db.commit()

    def test_duplicate_conflict_and_deadline_leave_only_one_ready_note(self):
        def queue(note):
            return delivery.enqueue(
                self.db, self.post, self.model, self.parent, "expand", note, 0.2
            )

        created = self.post.post.created_at
        self.post.post.created_at = datetime.fromtimestamp(
            time.time() - 8 * 3600 - 5, UTC
        )
        self.assertEqual(queue(self.note)["stage"], "expired")
        self.post.post.created_at = created
        first = queue(self.note)
        self.assertTrue(first["same_text"])
        self.assertEqual(first["stage"], "ready")
        self.assertEqual(queue(self.note), first)
        other = self.note.model_copy(
            update={"note_text": self.note.note_text + " other"}
        )
        self.assertFalse(queue(other)["same_text"])
        self.assertEqual(
            self.db.execute("select count(*) from submissions").fetchone()[0], 1
        )

    def test_mismatched_plan_and_incomplete_trace_cannot_deliver(self):
        plan = self.root / "plan"
        plan.write_text(json.dumps({"rows": [self.parent], "model": self.model}))
        positive = {
            "outcome": "positive",
            "score": 0.3,
            "draft_text": self.note.note_text,
            "misleading_tags": ["missing_important_context"],
        }
        events = [
            {
                "event": "fresh_revision_start",
                "model": self.model,
                "plan_digest": sha256(plan.read_bytes()).hexdigest(),
            },
            {
                "event": "fresh_revision_pair",
                "post_id": self.pid,
                "original_digest": self.parent["digest"],
                "arms": {"expand": positive},
            },
            {"event": "fresh_revision_result", "model": self.model},
        ]
        path = self.root / "trace"

        def write(events):
            path.write_text("".join(json.dumps(e) + "\n" for e in events))

        write(events)
        self.assertEqual(
            delivery.candidate(plan, path, self.pid, "expand")[2], self.note
        )
        write(events[:-1])
        with self.assertRaises(ValueError):
            delivery.candidate(plan, path, self.pid, "expand")
        events[0]["plan_digest"] = "other"
        write(events)
        with self.assertRaises(ValueError):
            delivery.candidate(plan, path, self.pid, "expand")

    def test_maturity_uses_exact_text_note_and_publication_period(self):
        now = int(time.time())
        nid = str((now * 1000 - 1288834974657) << 22)
        self.db.execute(
            "INSERT INTO submissions(mode,post,stage,note_id,arm,draft_digest) VALUES('public',?,'confirmed',?,'fresh_source_revision/expand','ours')",
            (self.pid, nid),
        )
        for age, digest, grade in ((72, "ours", "CRH"), (168, "other", "CRH")):
            self.db.execute(
                "INSERT INTO public_rating_receipts VALUES(?,?,?,?,?,?)",
                (nid, self.pid, digest, age, grade, (age + 1) * 3600),
            )

        def group(hours):
            r = replay_recheck.delivered_replay_ratings(
                self.db, now + 3600, now + 900000, now + hours * 3600
            )
            return r["by_publication_period"]["before_scoring"]

        self.assertEqual(group(71)["72h"], {"pending": 1})
        self.assertEqual(group(72)["72h"], {"window_open": 1})
        self.assertEqual(group(181)["72h"], {"CRH": 1})
        self.assertEqual(group(181)["168h"], {"missing": 1})
