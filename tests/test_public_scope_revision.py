import json
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import compete
import public_scope_revision as scope
import rsi
from data_models import MisleadingTag, Post, PostWithContext

X = "https://x.com/source/status/9988"
WEB = "https://publisher.example/report"
PROSE = "The letter was forged. In a statement the coach denied leaving."
SHORT = "In a statement the coach denied leaving."
PARENT = f"{PROSE} {X} {WEB}"
REVISED = f"{SHORT} {X} {WEB}"
PID = "1011"
MODEL = "test"


class ScopeTests(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.db = rsi.connect(self.root / "test.db")
        self.addCleanup(self.db.close)
        compete.initialize(self.db)
        self.now = compete.START - 40000
        self.args = SimpleNamespace(
            model=MODEL,
            log=self.root / "events",
            public_scope_publisher=["publisher.example"],
        )
        self.post = PostWithContext(
            post=Post(
                post_id=PID,
                author_id="someone",
                text="Coach announced he is leaving",
                media=[],
                created_at=datetime.fromtimestamp(self.now - 120, UTC),
            )
        )
        compete.capture_public_head(self.db, [self.post], self.now)
        self.db.execute(
            "INSERT INTO experiments VALUES(1,?,NULL,'','','quality','public')",
            (MODEL,),
        )
        self.db.execute("INSERT INTO work VALUES(?,?,NULL)", ("public/" + MODEL, PID))
        self.db.execute("INSERT INTO public_attempts VALUES(0,?,1)", (PID,))
        self.db.execute(
            "INSERT INTO quality_assignments(generation,mode,post,arm,outcome) VALUES(1,'public',?,'incumbent','skipped')",
            (PID,),
        )
        self.db.execute(
            "INSERT INTO public_evidence_retry(post,generation,initial,arm,enrolled,outcome) VALUES(?,1,'NOT ENOUGH EVIDENCE','image_plan',?,'NO CHECKED CITATION')",
            (PID, self.now),
        )
        self.db.execute(
            """INSERT INTO public_record_shadow(id,post,digest,policy,stage,model,enrolled,eligible,original,score,state,inputs)
            VALUES('v',?,?,'','public_evidence_retry_v1/image_plan',?,?,1,1,2,'done',?)""",
            (
                PID,
                sha256(PARENT.encode()).hexdigest(),
                MODEL,
                self.now,
                json.dumps([PARENT, [X, WEB], "old prompt", []]),
            ),
        )
        self.db.commit()

    def test_complete_deletion_keeps_suffix_and_every_url(self):
        self.assertEqual(scope.split_draft(PARENT), (PROSE, [X, WEB]))
        self.assertEqual(scope.shortened(PROSE, SHORT, [X, WEB]), REVISED)
        for retained in (
            "",
            PROSE,
            "the coach denied leaving.",
            SHORT.replace("denied", "confirmed"),
        ):
            self.assertIsNone(scope.shortened(PROSE, retained, [X, WEB]))
        self.assertIsNone(scope.split_draft(f"{PROSE} {WEB} more prose {X}"))

    def test_missing_source_or_wrong_x_author_blocks_review(self):
        with (
            patch.object(scope, "official_x_records", return_value=[]),
            patch.object(
                scope, "publisher_text", return_value=("available", ["Claims"])
            ),
        ):
            self.assertIsNone(
                scope.direct_sources(PID, [X, WEB], PROSE, {"publisher.example"})
            )
        with (
            patch.object(
                scope,
                "official_x_records",
                return_value=[{"url": X, "author": "different"}],
            ),
            patch.object(scope, "media_lookup") as lookup,
        ):
            self.assertIsNone(
                scope.direct_sources(PID, [X, WEB], PROSE, {"publisher.example"})
            )
            lookup.assert_not_called()

    def test_rejected_correction_cannot_be_evaluated(self):
        check = Mock()
        with (
            patch.object(
                scope, "direct_sources", return_value=([{"url": X}, {"url": WEB}], ())
            ),
            patch.object(scope, "propose", return_value=REVISED),
            patch.object(scope, "verify", return_value=([], "unsupported")),
        ):
            draft = scope.assess(
                self.post, PARENT, {"publisher.example"}, MODEL, self.args.log, check
            )
        self.assertEqual(draft.outcome, "DRAFT FAILED EVIDENCE CHECK")
        check.assert_not_called()

    def test_fresh_score_queues_only_revised_text_and_keeps_parent_outcome(self):
        with (
            patch("compete.time.time", return_value=self.now),
            patch.object(
                scope, "direct_sources", return_value=([{"url": X}, {"url": WEB}], ())
            ),
            patch.object(scope, "propose", return_value=REVISED),
            patch.object(
                scope,
                "verify",
                return_value=([MisleadingTag.disputed_claim_as_fact], "supported"),
            ),
            patch.object(compete, "evaluate", return_value=0.25) as score,
            patch.object(compete, "flush") as flush,
        ):
            self.assertEqual(compete.run_scope_revision(self.db, self.args, []), 0)
            self.assertEqual(
                compete.run_scope_revision(self.db, self.args, [self.post]), 1
            )
            self.assertEqual(
                compete.run_scope_revision(self.db, self.args, [self.post]), 0
            )
        self.assertEqual(score.call_args.args[1].note_text, REVISED)
        flush.assert_called_once()
        stage, body, digest = self.db.execute(
            "SELECT stage,body,draft_digest FROM submissions"
        ).fetchone()
        self.assertEqual(
            (stage, json.loads(body)["note_text"], digest),
            ("ready", REVISED, sha256(REVISED.encode()).hexdigest()),
        )
        self.assertEqual(
            self.db.execute("SELECT outcome FROM public_evidence_retry").fetchone()[0],
            "NO CHECKED CITATION",
        )
        self.assertEqual(
            self.db.execute("SELECT outcome FROM quality_assignments").fetchone()[0],
            "skipped",
        )
        self.assertEqual(scope.results(self.db)["outcomes"], {"positive": 1})
        self.db.execute(
            "UPDATE submissions SET stage='confirmed',note_id='42' WHERE post=?", (PID,)
        )
        for nid, text_hash, hours in (
            ("43", digest, 73),
            ("42", "wrong", 73),
            ("42", digest, 71),
        ):
            scope.observe_rating(self.db, PID, nid, text_hash, hours * 3600, "CRH")
        self.assertEqual(scope.results(self.db)["exact_text_72h"], {})
        scope.observe_rating(self.db, PID, "42", digest, 73 * 3600, "NMR")
        scope.observe_rating(self.db, PID, "42", digest, 74 * 3600, "CRH")
        self.assertEqual(scope.results(self.db)["exact_text_72h"], {"NMR": 1})

    def test_zero_score_logged_and_ambiguous_parents_skipped(self):
        with (
            patch("compete.time.time", return_value=self.now),
            patch.object(scope, "direct_sources", return_value=([], ())),
            patch.object(scope, "propose", return_value=REVISED),
            patch.object(
                scope,
                "verify",
                return_value=([MisleadingTag.disputed_claim_as_fact], "supported"),
            ),
            patch.object(compete, "evaluate", return_value=0),
            patch.object(compete, "flush") as flush,
        ):
            self.assertEqual(
                compete.run_scope_revision(self.db, self.args, [self.post]), 1
            )
        flush.assert_not_called()
        self.assertEqual(scope.results(self.db)["outcomes"], {"nonpositive": 1})
        self.db.execute(
            "DELETE FROM work WHERE mode=?", ("public/test/" + scope.PHASE,)
        )
        self.db.execute(
            """INSERT INTO public_record_shadow SELECT 'alt',post,'different',policy,stage,model,enrolled,eligible,original,score,state,inputs,records,requested,returned,repeat_ok,records_ok,failures,retry_at,rated_note,rating_72h,pdf_count FROM public_record_shadow WHERE id='v'"""
        )
        self.assertFalse(scope.cases(self.db, MODEL, self.now))
