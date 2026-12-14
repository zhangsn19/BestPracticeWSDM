import sqlite3
import time
from datetime import UTC, datetime
from hashlib import sha256
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import compete
import public_quota as quota
from data_models import Post, PostWithContext, ProposedMisleadingNote
from draft import Draft


class CitationRepairTests(TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.db.row_factory = sqlite3.Row
        self.addCleanup(self.db.close)
        compete.initialize(self.db)
        self.now = time.time()
        self.post = PostWithContext(post=Post(
            post_id="123", text="claim", author_id="a", media=[],
            created_at=datetime.fromtimestamp(self.now - 300, UTC)))
        self.parent = ProposedMisleadingNote(post_id="123", note_text="Old https://example.org",
                                             misleading_tags=["factual_error"])
        self.new = self.parent.model_copy(update={"note_text": "New https://example.org/new"})
        digest = sha256(self.parent.note_text.encode()).hexdigest()
        self.db.execute("""INSERT INTO submissions(mode,post,arm,stage,created,at,draft_digest,withheld_digest,withheld_reason)
                           VALUES('public','123',?,'rejected',?,?,?,?,'excerpt_mismatch')""",
                        (quota.ARM, self.now - 300, self.now, digest, digest))
        self.study = self.enterContext(patch.object(quota, "study", return_value=(Draft("positive", self.new), "review")))
        self.refresh = self.enterContext(patch.object(quota, "refresh", return_value=1))
        self.enterContext(patch.object(quota, "record"))
        self.enterContext(patch.object(compete, "record"))
        self.enterContext(patch.object(compete, "END", self.now + 1000))
        self.send = self.enterContext(patch.object(compete, "submit_note"))

    def repair(self, parent=None):
        quota.repair_withheld(self.db, SimpleNamespace(log="unused"), self.post, parent or self.parent,
                              "base", Mock(), compete.flush, self.now + 1000, "test")

    def test_second_withhold_is_terminal(self):
        def withhold(note, hosts, audit):
            audit["reason"] = "source_or_location_mismatch"
            return "withhold"

        with patch.object(compete.public_source_review, "review_for_public_send", side_effect=withhold) as review:
            self.repair()
            self.repair(self.new)
        self.assertIn("exact wording", self.study.call_args.args[2])
        self.study.assert_called_once()
        review.assert_called_once()
        self.assertEqual(review.call_args.args[0], self.new)
        self.send.assert_not_called()
        self.assertEqual(self.db.execute("SELECT withheld_reason FROM submissions").fetchone()[0],
                         "source_or_location_mismatch")

    def test_no_quota_or_prior_send(self):
        self.refresh.return_value = 0
        self.repair()
        self.refresh.return_value = 1
        self.db.execute("UPDATE submissions SET send_attempted=1")
        self.repair()
        self.study.assert_not_called()

    def test_same_text_cannot_return_to_queue(self):
        self.study.return_value = Draft("positive", self.parent), "review"
        self.repair()
        self.assertEqual(self.db.execute("SELECT stage FROM submissions").fetchone()[0], "rejected")
        self.send.assert_not_called()

    def test_only_approved_rewrite_reaches_submit(self):
        self.send.return_value = {"data": {"id": "456"}}
        self.db.execute("""INSERT INTO public_quota_candidates(post,level,score,outcome)
                           VALUES('123',3,-0.3,'nonpositive')""")
        self.study.return_value = Draft("positive", self.new, 0.4), "direct_records"
        compete.save(self.db, "quota_driven_public", True)
        with patch.object(compete.public_source_review, "review_for_public_send", return_value="approved"):
            self.repair()
            self.repair()
        self.send.assert_called_once_with(self.new, test_mode=False)
        self.assertEqual(self.db.execute("SELECT stage FROM submissions").fetchone()[0], "confirmed")
        self.assertEqual(tuple(self.db.execute("SELECT score,outcome,verified FROM public_quota_candidates").fetchone()),
                         (0.4, "positive", "direct_records"))

    def test_incomplete_evidence_requires_a_new_verified_correction(self):
        self.db.execute("UPDATE submissions SET withheld_reason='incomplete_claim_evidence'")
        self.study.return_value = Draft("unverified"), None
        self.repair()
        self.repair()
        self.study.assert_called_once()
        self.assertIn("central correction", self.study.call_args.args[2])
        self.send.assert_not_called()
