import sqlite3
from hashlib import sha256
from unittest import TestCase
from unittest.mock import patch

import receipt_audit as audit


class ReceiptAuditTests(TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        self.db.execute("CREATE TABLE submissions(note_id TEXT,post TEXT,draft_digest TEXT,"
                        "mode TEXT,stage TEXT,send_attempted INTEGER)")
        text = "Correction. https://example.org/"
        self.receipt = dict(id="42", info=dict(post_id="7", text=text, trustworthy_sources=True,
                                                misleading_tags=["factual_error"]))
        self.db.execute("INSERT INTO submissions VALUES('42','7',?,'public','confirmed',1)",
                        (sha256(text.encode()).hexdigest(),))
        self.key = self.enterContext(patch.object(audit, "model_api_key", return_value="mock"))
        self.enterContext(patch.object(audit, "check_xurl_ready", return_value=None))
        self.fetch = self.enterContext(patch.object(audit, "get_notes_written", return_value=[self.receipt]))
        self.review = self.enterContext(patch.object(audit.public_source_review, "review_for_public_send",
                                                     return_value="approved"))
        self.log = self.enterContext(patch.object(audit, "record"))

    def test_confirmation_then_sync_is_idempotent_and_rechecks_changed_text(self):
        result = audit.run(self.db, "unused", note_id=42)
        self.fetch.assert_called_once_with(test_mode=False)
        self.assertTrue(result[0]["draft_matches"])
        self.assertEqual(audit.run(self.db, "unused", notes=[self.receipt]), result)
        self.review.assert_called_once()
        self.receipt["info"]["text"] = "A changed receipt."
        self.review.return_value = "withhold"
        changed = audit.run(self.db, "unused", notes=[self.receipt])[0]
        self.assertFalse(changed["draft_matches"])
        self.assertEqual(changed["verdict"], "withhold")
        self.assertEqual(self.review.call_args.args[0].note_text, "A changed receipt.")
        self.assertEqual(self.db.execute("SELECT count(*) FROM receipt_audits").fetchone()[0], 2)
        self.assertEqual(self.db.execute("SELECT stage FROM submissions").fetchone()[0], "confirmed")
        self.assertTrue(self.db.in_transaction)

    def test_retry_when_receipt_missing_or_review_fails(self):
        self.assertEqual(audit.run(self.db, "unused", notes=[])[0]["reason"], "receipt_pending")
        self.review.side_effect = [TimeoutError("private"), "approved"]
        self.assertEqual(audit.run(self.db, "unused")[0]["reason"], "TimeoutError")
        self.assertNotIn("private", str(self.log.call_args))
        self.assertEqual(audit.run(self.db, "unused")[0]["verdict"], "approved")
        self.assertEqual(self.db.execute("SELECT count(*) FROM receipt_audits").fetchone()[0], 1)

    def test_ignore_other_writers_and_unconfirmed_sends(self):
        for mode, stage, attempted in [("test", "confirmed", 1), ("public", "sending", 1),
                                       ("public", "confirmed", 0)]:
            self.db.execute("UPDATE submissions SET mode=?,stage=?,send_attempted=?", (mode, stage, attempted))
            self.assertEqual(audit.run(self.db, "unused"), [])
        self.fetch.assert_not_called()
        self.review.assert_not_called()

    def test_no_credentials_no_network(self):
        self.key.return_value = None
        audit.run(self.db, "unused")
        audit.run(self.db, "unused", notes=[self.receipt])
        self.fetch.assert_not_called()
        self.review.assert_not_called()

    def test_mismatch_or_fetch_failure_never_triggers_review(self):
        self.receipt["info"]["post_id"] = "other"
        self.assertEqual(audit.run(self.db, "unused")[0]["reason"], "receipt_post_mismatch")
        self.fetch.side_effect = TimeoutError()
        self.assertEqual(audit.run(self.db, "unused"), [])
        self.review.assert_not_called()
