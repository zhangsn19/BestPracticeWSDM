import hashlib
import sqlite3
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import compete
import public_revision_trial as trial
import rsi
from data_models import Post, PostWithContext, ProposedMisleadingNote


class PublicRevisionTrialTests(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.dbpath = self.root / "writer.sqlite"
        self.db = rsi.connect(self.dbpath)
        self.addCleanup(self.db.close)
        compete.initialize(self.db)
        self.now = compete.START - 3600
        self.model, self.trait = "model", "preserved_scope"
        self.args = SimpleNamespace(model=self.model, log=self.root / "events.jsonl")
        trial.activate(self.db, self.model, self.trait, self.now)

    def original(self, pid, seen_delta=1):
        text = f"Earlier wording {pid} https://example.org/record"
        digest = hashlib.sha256(text.encode()).hexdigest()
        with self.db:
            self.db.execute(
                "INSERT INTO public_feed_impressions VALUES(?,?,?,1)",
                (pid, self.now + seen_delta, self.now - 30),
            )
            self.db.execute("INSERT INTO public_attempts VALUES(0,?,1)", (pid,))
            self.db.execute(
                "INSERT INTO work VALUES(?,?,NULL)", ("public/" + self.model, pid)
            )
            self.db.execute(
                """INSERT INTO learning_examples(model,mode,post,digest,generation,draft,positive,score)
                            VALUES(?,'public',?,?,2,?,0,-0.1)""",
                (self.model, pid, digest, text),
            )
        return PostWithContext(
            post=Post(
                post_id=pid,
                author_id="123",
                text="Example post.",
                created_at=datetime.fromtimestamp(self.now - 30, UTC),
                media=[],
            )
        )

    def test_selection_freezes_eligible_original_and_treatment_across_restart(self):
        for pid in ("1", "2", "3", "4", "5"):
            self.original(pid)
        self.db.execute("UPDATE learning_examples SET digest='bad' WHERE post='1'")
        self.db.execute(
            "INSERT INTO quality_assignments VALUES(2,'public','2','incumbent','skipped',?,1)",
            (self.now,),
        )
        self.db.execute(
            "INSERT INTO submissions(mode,post,stage) VALUES('public','3','sending')"
        )
        trial.enroll(self.db, self.model, self.trait, self.now + 2, {"4"})
        candidates = trial.pending(self.db, self.model, self.trait, self.now + 2)
        self.assertEqual(set(candidates), {"5"})
        self.assertIn("Earlier wording", candidates["5"][0])
        self.db.execute("DELETE FROM learning_examples")
        self.db.commit()
        with closing(sqlite3.connect(self.dbpath)) as other, other:
            trial.activate(other, self.model, self.trait, self.now + 3)
            self.assertEqual(
                trial.pending(other, self.model, self.trait, self.now + 4), candidates
            )
            self.assertFalse(
                compete.replay_recheck.pending_public_revisions(
                    other, self.model, {"5": "replay"}, self.now + 4
                )
            )
        self.assertFalse(
            trial.pending(self.db, self.model, self.trait, self.now + 8 * 3600)
        )

    @patch("compete.submit_note", return_value={"data": {"id": "765432"}})
    @patch("compete.assess")
    @patch("public_source_review.review_for_public_send", new=Mock(return_value="approved"))
    def test_prospective_and_backlog_outcomes_use_exact_text_and_equal_age(
        self, assess, submit
    ):
        ids = {}
        for i in range(100):
            pid = str(i)
            bit = (
                hashlib.sha256(f"{trial.PHASE}/{self.trait}/{pid}".encode()).digest()[0]
                < 128
            )
            ids.setdefault(bit, pid)
        self.assertEqual(len(ids), 2)
        current = [self.original(ids[False], -1), self.original(ids[True], 1)]
        now = self.now + 5
        trial.enroll(self.db, self.model, self.trait, now, {})
        with patch("compete.time.time", return_value=now):
            jobs = trial.pending(self.db, self.model, self.trait, now)
            self.assertEqual(len(jobs), 2)
            self.assertEqual(
                compete.run_public_revision(self.db, self.args, [], jobs, trial.PHASE),
                0,
            )
            assess.return_value = compete.Draft(
                "nonpositive", score=-0.03, generated=True
            )
            compete.run_public_revision(
                self.db, self.args, [current[0]], jobs, trial.PHASE
            )
            self.assertEqual(assess.call_args.kwargs["revision_hint"], "")
            note = ProposedMisleadingNote(
                post_id=ids[True],
                note_text="New wording https://example.org/record",
                misleading_tags=["factual_error"],
            )
            assess.return_value = compete.Draft("positive", note, 0.15, True)
            compete.run_public_revision(
                self.db,
                self.args,
                [current[1]],
                trial.pending(self.db, self.model, self.trait, now),
                trial.PHASE,
            )
            self.assertEqual(
                assess.call_args.kwargs["revision_hint"], compete.TRAITS[self.trait]
            )
            self.assertTrue(
                rsi.ResearchStrategy.decode(assess.call_args.args[2]).open_citations
            )
        self.assertEqual(submit.call_count, 1)
        self.assertFalse(trial.pending(self.db, self.model, self.trait, now + 1))
        digest = hashlib.sha256(note.note_text.encode()).hexdigest()
        for returned, age in ((digest, 60), ("wrong", 72 * 3600)):
            trial.observe_rating(self.db, ids[True], returned, age, "CRH")
        by_arm = {
            r["arm"]: r for r in trial.results(self.db, compete.START, compete.END, now)
        }
        self.assertEqual(
            by_arm["guided"]["exact_text_current_status"], {"unmatched_text": 1}
        )
        self.assertEqual(by_arm["guided"]["awaiting_72h"], 1)
        for hours, field in (
            (75, "observation_window_open"),
            (84, "missed_72h_window"),
        ):
            report = trial.results(
                self.db, compete.START, compete.END, now + hours * 3600
            )
            self.assertEqual(next(r for r in report if r["arm"] == "guided")[field], 1)
        self.assertEqual(by_arm["guided"]["cohort"], "fresh_arrivals")
        self.assertEqual(by_arm["standard"]["cohort"], "already_seen_at_activation")
        trial.observe_rating(self.db, ids[True], digest, 72 * 3600, "NMR")
        trial.observe_rating(self.db, ids[True], digest, 73 * 3600, "CRH")
        self.db.execute(
            "UPDATE submissions SET receipt_digest=draft_digest,rating='CRH'"
        )
        guided = next(
            r
            for r in trial.results(self.db, compete.START, compete.END, now + 73 * 3600)
            if r["arm"] == "guided"
        )
        self.assertEqual(guided["exact_status_at_72h"], {"NMR": 1})
        self.assertEqual(guided["exact_text_current_status"], {"CRH": 1})
