import json
from argparse import Namespace
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from time import time
from unittest import TestCase
from unittest.mock import patch

import compete
import public_record_shadow as shadow
import rsi
from data_models import Post, PostWithContext


class PublicRecordShadowTest(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "competition.db"
        self.log = self.path.with_suffix(".jsonl")
        self.db = rsi.connect(self.path)
        self.addCleanup(self.db.close)
        compete.initialize(self.db)
        self.post = PostWithContext(
            post=Post(
                post_id="123",
                author_id="1",
                created_at=datetime.now(UTC),
                text="The library will close.",
                media=[],
            )
        )
        self.first = (
            "The calendar lists a Tuesday opening. https://x.com/city/status/44"
        )
        self.revision = self.first.replace("Tuesday", "Thursday")
        self.images = (
            ("Photo from the original post", "https://pbs.twimg.com/media/example.jpg"),
        )
        self.inputs = {"prompt": "Frozen verifier input", "images": self.images}

    def enroll(self, draft=None, *, score=None, inputs=None):
        shadow.enroll(
            self.path,
            "123",
            draft or self.first,
            "policy",
            "initial",
            "model",
            inputs or self.inputs,
            score is not None,
            score,
        )

    def row(self):
        return self.db.execute("SELECT * FROM public_record_shadow").fetchone()

    @patch("compete.evaluate", side_effect=[-0.1, 0.2])
    @patch("note_writer.write_note.get_grok_search_json_response")
    def test_real_initial_and_revision_freeze_exact_inputs_without_altering_public_decision(
        self, model, evaluate
    ):
        def response(text):
            return {
                "decision": "WRITE NOTE",
                "note_text": text,
                "misleading_tags": ["factual_error"],
            }

        model.side_effect = [
            response(self.first),
            {"supported": True},
            response(self.revision),
            {"supported": True},
        ]

        def assess(post, log, policy, **kw):
            return compete.assess(
                post,
                log,
                policy,
                record_shadow_db=self.path,
                image_inputs=self.images,
                **kw,
            )

        trial = rsi.Trial(3, "model", "look up city records", "", "quality")
        result = compete.assigned_process(
            self.post, self.log, trial, "public", "incumbent", None, assess_draft=assess
        )
        self.assertEqual(
            (result[2], result[3].note.note_text), ("incumbent_revision", self.revision)
        )
        rows = list(
            self.db.execute("SELECT * FROM public_record_shadow ORDER BY enrolled")
        )
        self.assertEqual(
            [(r["stage"], r["score"]) for r in rows],
            [("initial", -0.1), ("rewrite", 0.2)],
        )
        for row, text, call in zip(
            rows, (self.first, self.revision), model.call_args_list[1::2], strict=True
        ):
            stored, links, prompt, images = json.loads(row["inputs"])
            self.assertEqual((stored, prompt), (text, call.args[0]))
            self.assertEqual(links, ["https://x.com/city/status/44"])
            self.assertEqual(images, [list(x) for x in call.kwargs["images"]])
            self.assertEqual(row["eligible"], 1)
            self.assertEqual(row["policy"], trial.incumbent)
        self.assertEqual(evaluate.call_count, 2)

    @patch("public_record_shadow.claim_opinion_score", side_effect=[TimeoutError, 0.1])
    @patch("public_record_shadow.get_grok_search_json_response")
    @patch("note_writer.source_records.x_texts")
    def test_same_text_blind_repeat_and_records_resume_before_shadow_precheck(
        self, lookup, model, precheck
    ):
        self.enroll()
        self.enroll()
        lookup.return_value = {
            "44": {"text": "External identified statement", "author": "city"}
        }

        def judge(prompt, schema, *, images, model_override):
            self.assertEqual(images, [list(x) for x in self.images])
            self.assertEqual(model_override, "model")
            self.assertTrue(prompt.startswith(self.inputs["prompt"]))
            return {"supported": "External identified statement" in prompt}

        model.side_effect = judge
        shadow.run_one(self.path, self.log)
        self.assertEqual((self.row()["state"], self.row()["failures"]), ("pending", 1))
        with self.db:
            self.db.execute("UPDATE public_record_shadow SET retry_at=0")
        shadow.run_one(self.path, self.log)
        shadow.run_one(self.path, self.log)
        self.assertEqual(model.call_count, 2)
        lookup.assert_called_once()
        self.assertEqual(precheck.call_count, 2)
        precheck.assert_called_with("123", self.first)
        summary = shadow.summary(self.db, time())
        self.assertEqual(summary["input_states"], {"done": 1})
        self.assertEqual(
            summary["paired_with_positive_x_precheck"],
            {"original_0/repeat_0/records_1": 1},
        )
        self.assertEqual(summary["exact_submissions"], 0)
        self.assertEqual(
            self.db.execute("SELECT count(*) FROM submissions").fetchone()[0], 0
        )

    @patch("public_record_shadow.get_grok_search_json_response")
    @patch("note_writer.source_records.x_texts", return_value={})
    def test_coverage_distinguishes_self_citation_and_missing_external_post(
        self, lookup, model
    ):
        self.enroll(self.first.replace("/44", "/123"))
        self.enroll()
        shadow.run_one(self.path, self.log)
        model.assert_not_called()
        lookup.assert_called_once()
        summary = shadow.summary(self.db, time())
        self.assertEqual(summary["distinct_drafts"], 2)
        self.assertEqual(summary["drafts_citing_external_x"], 1)
        self.assertEqual(
            summary["input_states"], {"no_external_x": 1, "unavailable": 1}
        )
        self.assertEqual(summary["paired_verdicts"], {})

    @patch("compete.submit_note")
    @patch("public_record_shadow.claim_opinion_score", return_value=0.5)
    @patch("public_record_shadow.get_grok_search_json_response")
    @patch("note_writer.source_records.x_texts")
    @patch("note_writer.write_note.get_grok_search_json_response")
    @patch("compete.get_notes_written", return_value=[])
    @patch("compete.get_public_page")
    def test_public_batch_rechecks_rejected_draft_without_publishing(
        self, feed, receipts, writer, lookup, verifier, precheck, submit
    ):
        now = compete.START - 3600
        self.post.post.created_at = datetime.fromtimestamp(now - 60, UTC)
        feed.return_value = [self.post], None
        writer.side_effect = [
            {
                "decision": "WRITE NOTE",
                "note_text": self.first,
                "misleading_tags": ["factual_error"],
            },
            {"supported": False},
        ]
        lookup.return_value = {"44": {"text": "The city calendar."}}
        verifier.side_effect = lambda prompt, *a, **kw: {
            "supported": "The city calendar." in prompt
        }
        compete.save(self.db, "admitted", True)
        compete.save(self.db, "public_scan_size", 4)
        with (
            ThreadPoolExecutor(max_workers=1) as pool,
            patch("compete.time.time", return_value=now),
        ):
            args = Namespace(
                db=self.path,
                log=self.log,
                model="fixture",
                posts=4,
                workers=2,
                public_corpus=False,
                publish_when_admitted=True,
                public_record_shadow=True,
                record_shadow_pool=pool,
                record_shadow_job=None,
            )
            trial = rsi.Trial(1, "fixture", "", "alt", "quality")
            with patch("compete.rsi.policy", return_value=trial):
                compete.batch(self.db, args)
            args.record_shadow_job.result(timeout=5)
        self.assertEqual(self.row()["state"], "done")
        self.assertEqual(self.row()["records_ok"], 1)
        self.assertEqual(self.row()["repeat_ok"], 0)
        self.assertEqual(self.row()["score"], 0.5)
        self.assertEqual(
            self.db.execute("SELECT outcome FROM quality_assignments").fetchone()[0],
            "skipped",
        )
        self.assertEqual(
            self.db.execute("SELECT count(*) FROM submissions").fetchone()[0], 0
        )
        submit.assert_not_called()

    def test_exact_receipt_for_revision_and_first_age_matched_status(self):
        self.enroll()
        self.enroll(self.revision, score=0.3)
        row = self.db.execute(
            "SELECT digest FROM public_record_shadow WHERE score>0"
        ).fetchone()
        digest = row[0]
        created = time() - 72 * 3600
        note_id = str(int(created * 1000 - 1288834974657) << 22)
        with self.db:
            self.db.execute(
                """INSERT INTO submissions(mode,post,stage,note_id,at,rating,draft_digest,receipt_digest)
                               VALUES('public','123','confirmed',?,?,'NMR',?,'different')""",
                (note_id, created, digest),
            )
        self.assertEqual(shadow.summary(self.db, time())["exact_submissions"], 0)
        note = {
            "id": note_id,
            "info": {"post_id": "123", "text": self.revision},
            "status": "NMR",
        }
        with patch("compete.get_notes_written", return_value=[note]):
            compete.sync(self.db, self.log, "public")
            note["status"] = "CRH"
            compete.sync(self.db, self.log, "public")
        summary = shadow.summary(self.db, time())
        self.assertEqual(
            (
                summary["exact_submissions"],
                summary["eligible_drafts_without_exact_receipt"],
            ),
            (1, 1),
        )
        self.assertEqual(summary["current_status"], {"CRH": 1})
        self.assertEqual(summary["ratings_at_72h"], {"NMR": 1})
        self.assertEqual(
            self.db.execute(
                "SELECT count(*) FROM public_record_shadow WHERE rated_note IS NULL"
            ).fetchone()[0],
            1,
        )
