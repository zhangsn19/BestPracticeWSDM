import json
from argparse import Namespace
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import compete
import qualification_gate as gate
import rsi
from data_models import NoteResult, Post, PostWithContext, ProposedMisleadingNote
from quality import REQUIRED


class GateTests(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.log = self.root / "events.jsonl"
        self.db = rsi.connect(self.root / "test.db")
        self.addCleanup(self.db.close)
        compete.initialize(self.db)
        self.model = "fixture"
        self.args = Namespace(
            model=self.model,
            public_corpus=False,
            publish_when_admitted=False,
            posts=12,
            workers=1,
            log=self.log,
            test_qualify_score_band=True,
        )
        self.posts = []
        self.texts = {}

    def seed(self, post_id, score, model=None):
        model = model or self.model
        text = f"Record {post_id} gives the opening date as 2001. https://example.org/archive"
        digest = sha256(text.encode()).hexdigest()
        self.db.execute(
            "INSERT OR IGNORE INTO work VALUES(?,?,NULL)", ("test/" + model, post_id)
        )
        self.db.execute(
            """INSERT INTO learning_examples(model,mode,post,digest,draft,score,positive)
                           VALUES(?,'test',?,?,?,?,?)""",
            (model, post_id, digest, text, score, int(score > 0)),
        )
        self.texts[post_id] = text
        self.posts.append(
            PostWithContext(
                post=Post(
                    post_id=post_id,
                    author_id="1",
                    media=[],
                    text="The branch opened in 2002.",
                    created_at=datetime.now(UTC),
                )
            )
        )

    def official(self, post_id, note_id, buckets, *, exact=True):
        text = self.texts[post_id] if exact else "Different official text"
        return {
            "id": note_id,
            "info": {"post_id": post_id, "text": text},
            "test_result": {
                "evaluation_outcome": [
                    {"evaluator_type": evaluator, "evaluator_score_bucket": bucket}
                    for evaluator, bucket in buckets.items()
                ]
            },
        }

    @patch("compete.get_notes_written", return_value=[])
    @patch("compete.get_eligible_page")
    @patch(
        "compete.submit_note",
        side_effect=[{"data": {"id": "101"}}, {"data": {"id": "102"}}],
    )
    @patch("qualification_gate.evaluate", side_effect=[-0.12, 0.2])
    @patch(
        "qualification_gate.get_grok_search_json_response",
        return_value={"misleading_tags": ["factual_error"]},
    )
    @patch("qualification_gate._verify_note", return_value=True)
    def test_writer_waits_for_exact_grades_and_stops_on_first_non_high(
        self, verify, tags, score, send, feed, receipts
    ):
        for post_id, prior in (("11", -0.05), ("22", -0.12), ("33", -0.2)):
            self.seed(post_id, prior)
        self.seed("11", -0.1, "second-model")
        gate.freeze(self.db, self.model, [])
        gate.freeze(self.db, "second-model", [])
        feed.return_value = self.posts, None
        compete.batch(self.db, self.args)
        note = send.call_args.args[0]
        self.assertEqual(note.note_text, self.texts["11"])
        self.assertEqual(note.misleading_tags, ["factual_error"])
        self.assertEqual(send.call_args.kwargs, {"test_mode": True})
        self.assertTrue(verify.call_args.kwargs["open_citations"])
        self.assertEqual(gate.trial_state(self.db), "awaiting_exact_official_grade")
        all_high = dict.fromkeys(REQUIRED, "High")
        receipts.return_value = [self.official("11", "101", all_high, exact=False)]
        compete.batch(self.db, self.args)
        self.assertEqual(send.call_count, 1)
        receipts.return_value = [self.official("11", "101", {"ClaimOpinion": "High"})]
        compete.sync(self.db, self.log, "test")
        self.assertFalse(gate.step(self.db, "second-model", self.posts, self.log))
        receipts.return_value = [self.official("11", "101", all_high)]
        compete.sync(self.db, self.log, "test")
        compete.batch(self.db, self.args)
        self.assertEqual(send.call_args.args[0].note_text, self.texts["22"])
        receipts.return_value += [
            self.official("22", "102", {"ClaimOpinion": "Medium"})
        ]
        metrics = compete.sync(self.db, self.log, "test")["qualification_score_band"]
        self.assertEqual(metrics["state"], "stopped_on_non_three_high")
        self.assertEqual(
            metrics["by_rechecked_band"]["nonpositive"]["exact_three_high"][
                "successful"
            ],
            1,
        )
        self.assertEqual(
            metrics["by_rechecked_band"]["positive"]["official_buckets"],
            {"ClaimOpinion/medium": 1},
        )
        self.assertFalse(gate.step(self.db, self.model, self.posts, self.log))
        self.assertEqual(score.call_count, 2)
        self.assertEqual(len(gate.outcomes(self.db)), 2)
        attempts = [
            r
            for s in self.log.read_text().splitlines()
            if (r := json.loads(s))["event"] == "draft_attempt"
        ]
        self.assertEqual(
            [(r["prior_score"], r["score"]) for r in attempts],
            [(-0.05, -0.12), (-0.12, 0.2)],
        )

    @patch("compete.get_notes_written", return_value=[])
    @patch("compete.get_eligible_page")
    @patch("compete.submit_note", return_value={"data": {"id": "105"}})
    @patch("qualification_gate.evaluate", return_value=-0.1)
    @patch(
        "qualification_gate.get_grok_search_json_response",
        return_value={"misleading_tags": ["factual_error"]},
    )
    @patch("qualification_gate._verify_note", side_effect=[ConnectionError, True])
    def test_transient_case_does_not_defer_other_ready_drafts_on_page(
        self, verify, tags, score, send, feed, receipts
    ):
        for pid, score_value in (("11", 0), ("22", -0.1), ("33", -0.2)):
            self.seed(pid, score_value)
        gate.freeze(self.db, self.model, [])
        self.args.workers = 3
        feed.return_value = self.posts, None
        compete.batch(self.db, self.args)
        self.assertEqual(verify.call_count, 2)
        send.assert_called_once()
        self.assertEqual(send.call_args.args[0].post_id, "22")
        self.assertEqual(gate.trial_state(self.db), "awaiting_exact_official_grade")
        self.assertEqual(
            gate.results(self.db)["cases"],
            {"error": 1, "within_frozen_band": 1, "untried": 1},
        )

    @patch("qualification_gate.evaluate", return_value=-0.251)
    @patch("qualification_gate.get_grok_search_json_response")
    @patch("qualification_gate._verify_note")
    def test_evidence_tags_score_and_transient_failure(self, verify, tags, score):
        for i in range(5):
            self.seed(str(i), 0)
        gate.freeze(self.db, self.model, [])
        verify.side_effect = [False, True, True, True, True]
        tags.side_effect = [
            {"misleading_tags": []},
            {"wrong": 1},
            {"misleading_tags": ["factual_error"]},
            {"misleading_tags": ["factual_error"]},
        ]
        score.side_effect = [None, -0.251]
        expected = [
            "evidence_rejected",
            "unnecessary",
            "error",
            "error",
            "below_frozen_band",
        ]
        for post, outcome in zip(self.posts, expected, strict=True):
            self.assertFalse(gate.step(self.db, self.model, [post], self.log))
            row = self.db.execute(
                "SELECT outcome,draft,retry_at FROM qualification_gate_cases WHERE post=?",
                (post.post.post_id,),
            ).fetchone()
            self.assertEqual(row[0], outcome)
            self.assertEqual(row[1] is not None, outcome == "error")
            self.assertEqual(row[2] > 0, outcome == "error")
        self.assertEqual(score.call_count, 2)
        self.assertEqual(gate.outcomes(self.db), [])

    @patch("qualification_gate._verify_note", return_value=False)
    def test_exhausted_cohort_has_no_official_label(self, verify):
        self.seed("11", -0.2)
        gate.freeze(self.db, self.model, [])
        self.assertFalse(gate.step(self.db, self.model, self.posts, self.log))
        report = gate.results(self.db)
        self.assertEqual(report["state"], "frozen_cohort_exhausted")
        self.assertEqual(report["cases"], {"evidence_rejected": 1})
        self.assertEqual(
            report["by_rechecked_band"]["nonpositive"]["exact_three_high"]["resolved"],
            0,
        )

    def test_freeze_and_window_are_stable(self):
        for i, score in enumerate((-0.251, -0.25, 0, 0.1)):
            self.seed(str(i), score)
        gate.freeze(self.db, self.model, [])
        self.seed("late", -0.01)
        gate.freeze(self.db, self.model, [])
        self.assertEqual(
            {
                p
                for (p,) in self.db.execute("SELECT post FROM qualification_gate_cases")
            },
            {"1", "2"},
        )
        self.db.executemany(
            "INSERT INTO submissions(mode,post,stage) VALUES('test',?,'confirmed')",
            [(f"other{i}",) for i in range(50)],
        )
        self.assertEqual(gate.trial_state(self.db), "admission_window_full")
        self.assertIsNone(gate.select(self.db, self.model, self.posts))
        compete.save(self.db, "admitted", True)
        self.assertEqual(gate.trial_state(self.db), "public_feed_open")

    @patch("compete.get_notes_written", return_value=[])
    @patch("compete.get_eligible_page")
    @patch("compete.submit_note", return_value={"data": {"id": "105"}})
    @patch("qualification_gate.evaluate", return_value=-0.1)
    @patch(
        "qualification_gate.get_grok_search_json_response",
        return_value={"misleading_tags": ["factual_error"]},
    )
    @patch("qualification_gate._verify_note", return_value=True)
    @patch("compete.evaluate", return_value=-0.11)
    @patch("compete.research_post_and_write_note")
    def test_fresh_research_through_same_writer_and_exact_receipt(
        self, research, first_score, verify, tags, recheck, send, feed, receipts
    ):
        # Freeze the archived cohort first. Later recorded draft hashes have no recoverable text.
        gate.freeze(self.db, self.model, [])
        trial = rsi.policy(self.db, self.model)
        self.args.test_fresh_score_band = True
        for pid, best in (("11", -0.25), ("22", -0.5), ("33", -0.51), ("44", 0.01)):
            self.seed(pid, best)
            compete.record(
                self.log,
                event="draft_attempt",
                mode="test",
                post_id=pid,
                verified=True,
                draft_hash=sha256(self.texts[pid].encode()).hexdigest(),
                score=best,
            )
        gate.freeze_fresh(self.db, self.model, self.log)
        self.seed("later", -0.2)
        gate.freeze_fresh(self.db, self.model, self.log)
        self.assertEqual(
            self.db.execute(
                "SELECT count(*) FROM qualification_fresh_cases"
            ).fetchone()[0],
            2,
        )
        self.assertEqual(
            self.db.execute("SELECT policy FROM qualification_fresh_runs").fetchone()[
                0
            ],
            trial.serving_policy,
        )
        feed.return_value = self.posts[:2], None
        # Reusing the earlier wording must never create a second precheck or a candidate.
        new = "The original register lists the opening in 2001. https://example.org/register"

        def generate(post, **kwargs):
            text = new if post.post.post_id == "11" else self.texts["22"]
            note = ProposedMisleadingNote(
                post_id=post.post.post_id,
                note_text=text,
                misleading_tags=["factual_error"],
            )
            return NoteResult(note=note)

        research.side_effect = generate
        compete.batch(self.db, self.args)
        self.assertEqual(send.call_args.args[0].note_text, new)
        self.assertTrue(send.call_args.kwargs["test_mode"])
        self.assertEqual(research.call_count, 1)
        self.texts["11"] = new
        receipts.return_value = [
            self.official("11", "105", dict.fromkeys(REQUIRED, "High"))
        ]
        compete.batch(self.db, self.args)
        report = gate.results(self.db)
        followup = report["fresh_research"]
        self.assertEqual(followup["state"], "frozen_cohort_exhausted")
        self.assertEqual(
            followup["by_historical_band"]["near"]["official_three_high"]["successful"],
            1,
        )
        self.assertEqual(
            followup["by_historical_band"]["adjacent"]["outcomes"],
            {"PREVIOUSLY SCORED DRAFT": 1},
        )
        self.assertEqual(
            followup["receipts"]["nonpositive"]["exact_three_high"]["successful"], 1
        )
        self.assertEqual(
            report["archived_receipts"]["nonpositive"]["exact_three_high"]["submitted"],
            0,
        )
        self.assertEqual(first_score.call_count, 1)
        self.assertEqual(research.call_count, 2)
        self.assertEqual(send.call_count, 1)
        traces = [
            r
            for line in self.log.read_text().splitlines()
            if (r := json.loads(line)).get("stage") == "fresh_score_band"
        ]
        self.assertEqual(len(traces), 2)
        self.assertFalse(
            any("-0.25" in str(call.kwargs) for call in research.call_args_list)
        )

    @patch("compete.get_notes_written", return_value=[])
    @patch("compete.get_eligible_page")
    @patch("compete.process")
    @patch("qualification_gate.research_fresh")
    def test_mixed_page_allocates_only_remaining_slots_after_ordinary_jobs(
        self, research, process, feed, receipts
    ):
        self.args.test_fresh_score_band = True
        self.args.posts, self.args.workers = 2, 2
        for pid in ("1", "2", "3"):
            self.seed(pid, -0.1)
        self.db.execute("DELETE FROM work WHERE post='1'")
        feed.return_value = self.posts, None
        skipped = compete.Draft("NO NOTE NEEDED")
        process.return_value = (skipped, None, None, skipped)
        compete.batch(self.db, self.args)
        self.assertEqual(process.call_args.args[0].post.post_id, "1")
        self.assertEqual(
            [p.post.post_id for p in research.call_args.args[2]], ["2", "3"]
        )
        self.assertEqual(research.call_args.args[-1], 1)
        research.reset_mock()
        self.db.execute("DELETE FROM work WHERE post IN ('1','2')")
        compete.batch(self.db, self.args)
        research.assert_not_called()

    @patch("compete.get_notes_written", return_value=[])
    @patch("compete.get_public_page", return_value=([], None))
    @patch("qualification_gate.step")
    def test_public_batch_skips_gate(self, step, page, receipts):
        self.args.publish_when_admitted = True
        self.args.test_fresh_score_band = True
        with patch("qualification_gate.research_fresh") as research:
            compete.batch(self.db, self.args)
            research.assert_not_called()
        self.assertTrue(compete.setting(self.db, "admitted"))
        step.assert_not_called()

    @patch("compete.submit_note", side_effect=TimeoutError)
    @patch("qualification_gate.evaluate", return_value=0)
    @patch(
        "qualification_gate.get_grok_search_json_response",
        return_value={"misleading_tags": ["factual_error"]},
    )
    @patch("qualification_gate._verify_note", return_value=True)
    def test_ambiguous_write_and_global_cap_survive_restart(
        self, verify, tags, score, submit
    ):
        for i in range(4):
            self.seed(str(i), -0.1)
        gate.freeze(self.db, self.model, [])
        other = rsi.connect(self.root / "test.db")
        self.addCleanup(other.close)
        for i, post in enumerate(self.posts[:3]):
            self.assertTrue(gate.step(other, self.model, [post], self.log))
            self.assertFalse(gate.step(other, self.model, self.posts, self.log))
            compete.flush(other, self.log, "test")
            self.assertEqual(gate.trial_state(other), "awaiting_exact_official_grade")
            compete.flush(other, self.log, "test")
            self.assertEqual(submit.call_count, i + 1)
            receipt = self.official(
                post.post.post_id, str(100 + i), dict.fromkeys(REQUIRED, "High")
            )
            with patch("compete.get_notes_written", return_value=[receipt]):
                compete.sync(other, self.log, "test")
        self.assertEqual(gate.trial_state(self.db), "sample_cap_reached")
        self.assertFalse(gate.step(other, self.model, self.posts, self.log))
