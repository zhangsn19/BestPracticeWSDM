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
        self.run_studies("sending", 1, 1)

    def test_stop_on_uncertain_send_even_if_more_slots(self):
        self.run_studies("sending", 2, 1)

    def test_continue_only_after_receipt(self):
        self.run_studies("confirmed", 2, 2)

    def run_studies(self, stage, slots, expected):
        args = SimpleNamespace(public_research_on_quota=True, workers=slots, quota_batch_slots=slots,
                               model="test", log="unused")
        def study(p, *args):
            note = ProposedMisleadingNote(post_id=p.post.post_id, note_text="Test https://example.org",
                                          misleading_tags=["factual_error"])
            return Draft("positive", note, score=float(p.post.post_id)+1), "review"
        def send(db, log, mode, selected_post):
            db.execute("INSERT INTO submissions(mode,post,stage,send_attempted) VALUES(?,?,?,1)",
                       (mode, selected_post, stage))
        with patch.object(quota, "refresh", return_value=slots), patch.object(quota.rsi, "latest_trial",
                return_value=SimpleNamespace(serving_policy="", generation=1)), patch.object(
                quota, "candidates", return_value=self.posts), patch.object(quota, "study", side_effect=study) as studies:
            flush = Mock(side_effect=send)
            rising_posts.observe(self.db, self.posts, self.now)
            quota.step(self.db, args, self.posts, Mock(), Mock(), flush, self.now+100, slots)
            self.assertEqual(studies.call_count, 2)
            self.assertEqual([c.kwargs["selected_post"] for c in flush.call_args_list], ["1", "0"][:expected])

    def test_failed_batch_isolates_unavailable_attachment(self):
        error = RuntimeError("Model API returned HTTP 400")
        with patch.object(quota_rank, "probe", side_effect=[error, error, {"1": {"issue": 1}}]):
            self.assertEqual(quota_rank.probe_batch(self.posts, "test", None), {"1": {"issue": 1}})

    def test_no_direct_evidence_is_excluded_even_on_cache_hit(self):
        visible = {p.post.post_id: p for p in self.posts}
        pace = {pid: rising_posts.Pace("unknown", 0, 0) for pid in visible}
        ratings = {pid: dict(evidence=int(pid), issue=1, clarity=1) for pid in visible}
        with patch.object(quota_rank, "probe", return_value=ratings) as probe:
            for t in (self.now, self.now + 60):
                result = quota_rank.shortlist(self.db, visible, {}, pace, t, 86400, None, None)
                self.assertEqual(result, self.posts[1:])
            probe.assert_called_once()

    def test_revisit_needs_fresh_direct_record_and_never_retries_abstention(self):
        visible = {p.post.post_id: p for p in self.posts}
        pace = {pid: rising_posts.Pace("unknown", 0, 0) for pid in visible}
        rows = {"0": (2, "nonpositive", self.now-600, 1), "1": (3, "NO NOTE NEEDED", self.now-600, 1)}
        rating = dict(evidence=2, issue=2, clarity=2, difference="Different date", record_url="https://example.org/doc")
        direct = quota_rank.probe_signals(rating)
        self.assertTrue(direct["direct"])
        self.assertFalse(quota_rank.probe_signals(dict(rating, record_url=""))["direct"])
        with patch.object(quota_rank, "probe", return_value={"0": direct}) as probe:
            self.assertEqual(quota_rank.shortlist(self.db, visible, rows, pace, self.now, 86400, None, None), self.posts[:1])
            self.assertEqual(probe.call_args.args[0], self.posts[:1])
            rows["0"] = (2, "nonpositive", self.now+1, 2)
            self.assertFalse(quota_rank.shortlist(self.db, visible, rows, pace, self.now+301, 86400, None, None))

    def test_one_research_revision_never_bypasses_verification(self):
        policy = quota.rsi.ResearchStrategy("base", separate_research=True).encode()
        note = ProposedMisleadingNote(post_id="0", note_text="Test https://example.org", misleading_tags=["factual_error"])
        assess = Mock(side_effect=[Draft("DRAFT FAILED EVIDENCE CHECK"), Draft("positive", note, 1)])
        with patch.object(quota, "verify_positive", return_value=None) as verify:
            draft, route = quota._study_claimed(self.posts[0], None, policy, assess, (), None)
            self.assertIsNone(route)
            self.assertEqual(draft.outcome, "unverified")
            self.assertEqual(assess.call_count, 2)
            verify.assert_called_once()
        assess = Mock(return_value=Draft("NO NOTE NEEDED"))
        quota._study_claimed(self.posts[0], None, policy, assess, (), None)
        assess.assert_called_once()

    def test_narrow_revision_may_find_a_better_primary_record(self):
        policy = quota.rsi.ResearchStrategy("base", separate_research=True).encode()
        note = ProposedMisleadingNote(post_id="0", note_text="Test https://example.org", misleading_tags=["factual_error"])
        assess = Mock(side_effect=[Draft("nonpositive", note, -1), Draft("NOT ENOUGH EVIDENCE")])
        draft, route = quota._study_claimed(self.posts[0], None, policy, assess, (), None)
        self.assertIsNone(route)
        self.assertEqual(draft.outcome, "NOT ENOUGH EVIDENCE")
        self.assertIs(assess.call_args.kwargs["rejected"], note)
        self.assertEqual(assess.call_args.kwargs["revision_source_scope"], "expand")
        self.assertTrue(assess.call_args.kwargs["require_changed_text"])

    def test_optional_older_pool_requires_measured_growth(self):
        compete.save(self.db, "public_max_post_age_hours", 36)
        self.assertEqual(quota.post_age_limit(self.db, 8*3600), 8*3600)
        for p in self.posts:
            p.post.created_at = datetime.fromtimestamp(self.now - 27*3600, UTC)
            p.post.impression_count = 100000
        pace = {"0": rising_posts.Pace("unknown", 20000, 1), "1": rising_posts.Pace("rising", 1300, 1)}
        args = SimpleNamespace(public_research_on_quota=True, workers=1, model="test", log="unused")
        with patch.object(quota, "refresh", return_value=1), patch.object(quota.rsi, "latest_trial",
                return_value=SimpleNamespace(serving_policy="", generation=1)), patch.object(
                quota, "candidates", return_value=[]) as candidates, patch.object(rising_posts, "measure", return_value=pace):
            quota.step(self.db, args, self.posts, Mock(), Mock(), Mock(), self.now+100, 1)
            self.assertEqual(candidates.call_args.args[1], self.posts[1:])

    def test_source_scope_backfill_excludes_published_and_only_loads_once(self):
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as root:
            log = Path(root) / "run.jsonl"
            log.write_text("\n".join(json.dumps(dict(event="draft_attempt", post_id=pid, mode="public",
                                  stage="public_quota_research_narrow")) for pid in ("0", "1")))
            self.db.executemany("INSERT INTO public_quota_candidates(post,level,attempts,outcome) VALUES(?,2,1,'nonpositive')",
                                [("0",), ("1",)])
            self.db.execute("INSERT INTO submissions(mode,post,stage) VALUES('public','1','confirmed')")
            self.assertEqual(quota_rank.previous_scope(self.db, log), {"0": 1})
            self.db.execute("UPDATE public_quota_candidates SET attempts=2")
            self.assertEqual(quota_rank.previous_scope(self.db, log), {"0": 1})

    def test_individual_search_only_recovers_a_direct_record_once(self):
        visible = {p.post.post_id: p for p in self.posts}
        pace = {pid: rising_posts.Pace("unknown", 0, 0) for pid in visible}
        def check():
            return quota_rank.shortlist(self.db, visible, {}, pace, self.now, 86400, None, None)
        def probe(batch, model):
            return {p.post.post_id: dict(issue=1, evidence=int(len(batch)==1), clarity=1, direct=p.post.post_id=="1")
                    for p in batch}
        with patch.object(quota_rank, "probe", side_effect=probe) as search:
            self.assertFalse(check())
            self.assertEqual(check(), self.posts[1:])
            self.assertEqual(check(), self.posts[1:])
            self.assertEqual(search.call_count, 3)
