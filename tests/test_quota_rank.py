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
from draft import Draft, QuotaReview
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

    def test_acceptance_counts_only_real_confirmations_and_explicit_full_posts(self):
        self.assertEqual(quota_rank.acceptance_by_age(self.db, self.now), [.5]*4)
        for index, (hours, stage, reason, sent) in enumerate([
                (1, "confirmed", None, 1), (40, "rejected", "post_full", 1),
                (3, "sending", None, 1), (2, "rejected", "panel_critic", 0),
                (40, "confirmed", None, 0)]):
            self.db.execute("""INSERT INTO submissions(mode,post,created,at,stage,withheld_reason,send_attempted)
                             VALUES('public',?,?,?,?,?,?)""",
                            (str(index), self.now-hours*3600, self.now, stage, reason, sent))
        self.assertEqual(quota_rank.acceptance_by_age(self.db, self.now), [6/11, .5, .5, 5/11])

    def test_acceleration_wins_equal_evidence_and_only_unseen_posts_get_fast_probe(self):
        for p in self.posts:
            p.post.created_at = datetime.fromtimestamp(self.now-3600, UTC)
            p.post.text = "A checkable claim."
        pace = {"0": rising_posts.Pace("unknown", 500, 0, 100, 0),
                "1": rising_posts.Pace("unknown", 500, 0, 5000, .8)}
        self.assertEqual(quota.early_arrivals(self.db, self.posts, pace, self.now, 172800), self.posts[::-1])
        visible = {p.post.post_id: p for p in self.posts}
        ratings = {pid: {"issue": 1, "evidence": 1, "clarity": 1, "direct": True} for pid in pace}
        with patch.object(quota_rank, "probe", return_value=ratings):
            result = quota_rank.shortlist(self.db, visible, {}, pace, self.now, 172800, None, None, early=True)
        self.assertEqual(result, self.posts[::-1])
        self.assertFalse(quota.early_arrivals(self.db, self.posts, pace, self.now, 172800))

    def test_accelerating_cached_skip_gets_one_new_probe_and_never_reopens_abstention(self):
        for p in self.posts:
            p.post.created_at = datetime.fromtimestamp(self.now-3600, UTC)
        visible = {p.post.post_id: p for p in self.posts}
        pace = {pid: rising_posts.Pace("unknown", 0, 0, 4000, .7) for pid in visible}
        ratings = {pid: {"issue": 0, "evidence": 0, "clarity": 0} for pid in visible}
        with patch.object(quota_rank, "probe", return_value=ratings) as probe:
            quota_rank.shortlist(self.db, visible, {}, pace, self.now, 172800, None, None, early=True)
            rows = {"1": (2, "NO NOTE NEEDED", self.now, 1)}
            for delay in (599, 601, 1250):
                quota_rank.shortlist(self.db, visible, rows, pace, self.now+delay, 172800, None, None, early=True)
        self.assertEqual(probe.call_count, 2)
        self.assertEqual(probe.call_args.args[0], self.posts[:1])

    def test_expanded_last_slot_sends_before_slow_worker_completes(self):
        from threading import Event
        first_ready = Event()
        args = SimpleNamespace(public_research_on_quota=True, workers=2, quota_batch_slots=1,
                               public_multi_agent=True, public_expand_review=True, model="test", log=None)

        def study(item, *args, **kwargs):
            self.assertTrue(kwargs["rank_pairs"])
            pid = item.post.post_id
            if pid == "1" and not first_ready.wait(timeout=2):
                raise TimeoutError("publication waited for slow worker")
            note = ProposedMisleadingNote(post_id=pid, note_text="Test https://example.org",
                                          misleading_tags=["factual_error"])
            draft = Draft("positive", note, score=3 if pid == "0" else .05)
            draft.quota_review = QuotaReview(quota.quota_selection.digest(draft), draft.score,
                                             "review", "direct_evidence", "positive", "",
                                             76 if pid == "0" else 95)
            return draft, "review"

        def send(db, log, mode, selected_post):
            self.assertFalse(first_ready.is_set())
            first_ready.set()
            db.execute("INSERT INTO submissions(mode,post,stage,send_attempted) VALUES(?,?,'confirmed',1)",
                       (mode, selected_post))

        flush = Mock(side_effect=send)
        with patch.object(quota, "refresh", return_value=1), patch.object(
                quota.rsi, "latest_trial", return_value=SimpleNamespace(serving_policy="", generation=1)), \
                patch.object(quota, "candidates", return_value=self.posts), patch.object(
                    quota, "study", side_effect=study) as studies:
            rising_posts.observe(self.db, self.posts, self.now)
            quota.step(self.db, args, self.posts, Mock(), Mock(), flush, self.now+100, 1)
        self.assertEqual(studies.call_count, 2)
        flush.assert_called_once_with(self.db, None, "public", selected_post="0")

    def test_full_post_keeps_other_worker_result_but_ambiguous_write_stops(self):
        for stage, count in (("rejected", 2), ("sending", 1)):
            self.db.execute("DELETE FROM submissions")
            args = SimpleNamespace(public_research_on_quota=True, workers=2, quota_batch_slots=1,
                                   public_multi_agent=True, public_expand_review=True, model="test", log=None)

            def study(p, *args, **kwargs):
                note = ProposedMisleadingNote(post_id=p.post.post_id, note_text="Test https://example.org",
                                              misleading_tags=["factual_error"])
                draft = Draft("positive", note, score=1)
                draft.quota_review = QuotaReview(quota.quota_selection.digest(draft), 1, "review",
                                                 "direct_evidence", "positive", "", 90)
                return draft, "review"

            def send(db, log, mode, selected_post, stage=stage):
                db.execute("""INSERT INTO submissions(mode,post,stage,send_attempted,withheld_reason)
                           VALUES(?,?,?,1,?)""", (mode, selected_post, stage, "post_full" if stage == "rejected" else None))

            with patch.object(quota, "refresh", return_value=1), patch.object(quota.rsi, "latest_trial",
                    return_value=SimpleNamespace(serving_policy="", generation=1)), patch.object(
                    quota, "candidates", return_value=self.posts), patch.object(quota, "study", side_effect=study):
                flush = Mock(side_effect=send)
                rising_posts.observe(self.db, self.posts, self.now)
                quota.step(self.db, args, self.posts, Mock(), Mock(), flush, self.now+100, 1)
                self.assertEqual(flush.call_count, count)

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
            result = quota_rank.shortlist(self.db, visible, rows, pace, self.now, 86400, None, None)
            self.assertEqual([p.model_dump() for p in result], [self.posts[0].model_dump()])
            self.assertEqual(result[0].probe_record_url, rating["record_url"])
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

    def test_extended_window_bonuses_keep_topic_prior_and_legacy_scores(self):
        now = int(self.now)
        post = self.posts[0]
        fit = post_cohorts.monthly_fit()
        for hours, state, extra in ((11, "unknown", 4), (12, "rising", 0), (23, "rising", 0),
                                    (24, "rising", 4), (30, "unknown", 0), (35, "rising", 4), (36, "rising", 0)):
            with self.subTest(hours=hours, state=state):
                post.post.created_at = datetime.fromtimestamp(now-hours*3600, UTC)
                pace = rising_posts.Pace(state, 2000, 1)
                scores = [quota_rank.score(post, pace, now, h*3600, fit, 1, 1, 1) for h in (24, 36, 48)]
                self.assertEqual(scores[0], scores[1])
                self.assertEqual(scores[1]["cluster"], scores[2]["cluster"])
                self.assertEqual(scores[1]["crh"], scores[2]["crh"])
                self.assertAlmostEqual(scores[2]["score"]-scores[1]["score"], extra)

    def test_extended_probe_budget_cannot_be_exhausted_by_young_posts(self):
        visible, pace, rows = {}, {}, {}
        for i, hours in enumerate([2]*25 + [30]*5 + [40]*4):
            pid = str(i)
            item = self.posts[0].model_copy(deep=True)
            item.post.post_id = pid
            item.post.created_at = datetime.fromtimestamp(self.now-hours*3600, UTC)
            visible[pid] = item
            rows[pid] = (3 if hours == 2 else 0, None, None, 0)
            pace[pid] = rising_posts.Pace("unknown" if i in (25, 26) else "rising", 1000, 1)
        def probe(batch, model):
            return {p.post.post_id: dict(issue=1, evidence=1, clarity=1, direct=True) for p in batch}
        with patch.object(quota_rank, "probe", side_effect=probe) as search:
            result = quota_rank.shortlist(self.db, visible, rows, pace, self.now, 48*3600, None, None)
        ids = {int(p.post.post_id) for p in result}
        self.assertEqual(search.call_count, 5)
        self.assertEqual(len(ids), 20)
        self.assertEqual(ids.intersection(range(25, 30)), {27, 28, 29})
        self.assertEqual(len(ids.intersection(range(30, 34))), 2)

    def test_after_36h_direct_lead_required_on_first_probe_cache_and_model_failure(self):
        visible = {p.post.post_id: p for p in self.posts}
        pace = {pid: rising_posts.Pace("rising", 1500, 1) for pid in visible}
        rows = {pid: (3, None, None, 0) for pid in visible}
        for item in self.posts:
            item.post.created_at = datetime.fromtimestamp(self.now-37*3600, UTC)
        def check():
            return quota_rank.shortlist(self.db, visible, rows, pace, self.now, 48*3600, None, None)
        with patch.object(quota_rank, "probe", side_effect=TimeoutError()):
            self.assertFalse(check())
        ratings = {pid: dict(issue=1, evidence=1, clarity=1, direct=pid=="1") for pid in visible}
        with patch.object(quota_rank, "probe", return_value=ratings) as search:
            self.assertEqual(check(), self.posts[1:])
            self.assertEqual(check(), self.posts[1:])
            search.assert_called_once()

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
