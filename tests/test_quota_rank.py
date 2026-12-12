import sqlite3
import time
from datetime import UTC, datetime
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import compete
import public_quota as quota
import quota_rank
import post_cohorts
import rising_posts
from draft import Draft
from data_models import Post, PostWithContext, ProposedMisleadingNote


class RankingTests(TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        compete.initialize(self.db)
        compete.save(self.db, "public_max_post_age_hours", 24)
        self.now = time.time()
        self.posts = [PostWithContext(post=Post(post_id=str(i), author_id="a", media=[], text=text,
                      created_at=datetime.fromtimestamp(self.now - 60000, UTC))) for i, text in
                      enumerate(["The city recorded 512 incidents yesterday.", "The city recorded incidents yesterday."])]
        self.enterContext(patch.object(quota_rank, "record"))
        self.enterContext(patch.object(quota, "record"))

    def test_crh_changes_order_and_skips_get_second_look(self):
        pace = {str(i): rising_posts.Pace("unknown", 0, 0) for i in range(2)}
        visible = {p.post.post_id: p for p in self.posts}
        ratings = {pid: dict(evidence=1, issue=1, clarity=1) for pid in visible}
        with patch.object(quota_rank, "probe", return_value=ratings) as probe:
            result = quota_rank.shortlist(self.db, visible, {}, pace, self.now, 86400, None, None)
            self.assertEqual(result, self.posts[::-1])
            quota_rank.shortlist(self.db, visible, {}, pace, self.now+60, 86400, None, None)
            probe.assert_called_once()
        self.assertAlmostEqual(quota_rank.history("", post_cohorts.monthly_fit())[2], .5)

    def test_one_slot_two_studies_only_best_sent(self):
        args = SimpleNamespace(public_research_on_quota=True, workers=1, model="test", log="unused")
        def study(p, *args):
            note = ProposedMisleadingNote(post_id=p.post.post_id, note_text="Test https://example.org",
                                          misleading_tags=["factual_error"])
            return Draft("positive", note, score=float(p.post.post_id)+1), "review"
        def send(db, log, mode, selected_post):
            db.execute("INSERT INTO submissions(mode,post,stage,send_attempted) VALUES(?,?,'sending',1)",
                       (mode, selected_post))
        with patch.object(quota, "refresh", return_value=1), patch.object(quota.rsi, "latest_trial",
                return_value=SimpleNamespace(serving_policy="", generation=1)), patch.object(
                quota, "candidates", return_value=self.posts), patch.object(quota, "study", side_effect=study) as studies:
            flush = Mock(side_effect=send)
            rising_posts.observe(self.db, self.posts, self.now)
            quota.step(self.db, args, self.posts, Mock(), Mock(), flush, self.now+100, 1)
            self.assertEqual(studies.call_count, 2)
            flush.assert_called_once_with(self.db, "unused", "public", selected_post="1")

    def test_failed_batch_isolates_unavailable_attachment(self):
        error = RuntimeError("Model API returned HTTP 400")
        with patch.object(quota_rank, "probe", side_effect=[error, error, {"1": {"issue": 1}}]):
            self.assertEqual(quota_rank.probe_batch(self.posts, "test", None), {"1": {"issue": 1}})
