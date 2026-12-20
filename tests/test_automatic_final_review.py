"""Exercise the real public queue and final review with all external calls stubbed."""

from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import compete
import public_quota
import public_source_review as review
import rsi
from data_models import Post, PostWithContext, ProposedMisleadingNote


class AutomaticFinalReviewTests(TestCase):
    def setUp(self):
        self.db = rsi.connect(":memory:")
        self.addCleanup(self.db.close)
        compete.initialize(self.db)
        self.log = Path(self.enterContext(TemporaryDirectory())) / "trace.jsonl"
        self.now = compete.START + 2 * 86400
        for key in ("public_multi_agent", "quota_driven_public", "public_research_on_quota"):
            compete.save(self.db, key, True)
        compete.save(self.db, "public_session_limit", 2)
        self.enterContext(patch("compete.time.time", return_value=self.now))
        self.quota = self.enterContext(patch.object(
            public_quota, "quota", return_value={"can_write_notes": True, "remaining_quota": 2}
        ))
        self.history = self.enterContext(patch("compete.get_notes_written", return_value=[]))
        self.submit = self.enterContext(patch("compete.submit_note", return_value={"data": {"id": "900"}}))
        self.receipt = self.enterContext(patch("compete.receipt_audit.run", return_value=[]))
        self.original = self.enterContext(patch.object(review, "get_original_for_review", side_effect=self.post))
        self.verify = self.enterContext(patch.object(review, "verify_positive", return_value="direct_records"))
        self.run_panel = review.agent_panel.review
        self.panel = self.enterContext(patch.object(review.agent_panel, "review", side_effect=self.approve))
        self.note = self.enqueue("10")

    def post(self, pid):
        return PostWithContext(post=Post(
            post_id=pid, text="The museum is closed on Sundays.", author_id="7", media=[],
            created_at=datetime.fromtimestamp(self.now - 600, UTC),
        ))

    def enqueue(self, pid):
        note = ProposedMisleadingNote(
            post_id=pid, misleading_tags=["factual_error"],
            note_text="The museum opens at noon on Sundays. https://example.org/hours",
        )
        digest = sha256(note.note_text.encode()).hexdigest()
        with self.db:
            self.db.execute(
                """INSERT INTO submissions(mode,post,arm,body,stage,at,created,draft_digest)
                   VALUES('public',?,?,?,'ready',?,?,?)""",
                (pid, public_quota.ARM, note.model_dump_json(), self.now, self.now - 600, digest),
            )
            self.db.execute(
                "INSERT INTO public_quota_candidates(post,level,score,scored_digest) VALUES(?,1,0.4,?)",
                (pid, digest),
            )
        return note

    @staticmethod
    def approve(post, note, audit, *, model=None, parallel=False):
        audit["agent_panel"] = {
            "decision": "approved", "draft_hash": sha256(note.note_text.encode()).hexdigest(),
            "judge": {"source_kind": "attributed_report"},
        }
        return "approved"

    def send(self, pid="10"):
        compete.send_next_ready(self.db, self.log, "public", selected_post=pid)

    def test_ranked_stream_flushes_before_slow_research_and_scores_abstentions(self):
        from threading import Event
        from types import SimpleNamespace
        from draft import Draft
        import ranked_once
        import json

        sent = Event()
        observed = []
        def assess(item, *args, **kwargs):
            if item.post.post_id == "11":
                return Draft("nonpositive", self.note.model_copy(update={"post_id": "11"}), -.3, True)
            if item.post.post_id == "12":
                observed.append(sent.wait(3))
                return Draft("NOT ENOUGH EVIDENCE", evidence={"strength": 0.})
            return Draft("NOT ENOUGH EVIDENCE", evidence={"strength": .6})

        def check(post, note, hosts, *, model, audit, final, require_primary=False):
            audit.update(supported=True, all_citations_checked=True, relation="direct_evidence", claim_verdict="supported")
            return "gateway_pages"

        args = SimpleNamespace(log=self.log, model="fixture", public_quota_model=None,
                               workers=3, public_scope_publisher=[])
        with patch.object(public_quota, "verify_positive", check), patch("ranked_once.COMPARISON_SECONDS", .05, create=True):
            ranked_once.run(self.db, args, [self.post(i) for i in ("11", "12", "13")],
                            assess, lambda *a: None, lambda *a, **kw: sent.set(),
                            self.now+100, SimpleNamespace(serving_policy="", generation=1), 2, 96*3600)
        self.assertEqual(observed, [True])
        rows = [json.loads(line) for line in self.log.read_text().splitlines()]
        scores = {r["post_id"]:r for r in rows if r["event"] == "ranked_candidate_score"}
        self.assertEqual(len(scores), 3)
        self.assertIsNone(scores["12"]["x_score"])
        self.assertGreater(scores["12"]["priority"], 0)
        weights = ranked_once.retry_weights(self.log)
        self.assertEqual(weights["12"], scores["12"]["priority"])
        self.assertGreater(weights["13"], weights["12"])

    def test_deadline_leaves_unstarted_research_eligible_and_no_late_publish(self):
        import ranked_once
        from draft import Draft
        from threading import Event
        from types import SimpleNamespace
        release, finished = Event(), Event()
        args = SimpleNamespace(log=self.log, model="fixture", public_quota_model=None, workers=1,
                               public_scope_publisher=[])
        def assess(*args, **kwargs):
            release.wait(3)
            finished.set()
            return Draft("NO NOTE NEEDED")
        try:
            with patch.object(ranked_once, "ROUND_SECONDS", .1):
                ranked_once.run(self.db, args, [self.post("11"), self.post("12")],
                                assess, compete.remember, compete.flush, self.now + 100,
                                SimpleNamespace(serving_policy="", generation=1), 1, 96*3600)
            self.assertFalse(finished.is_set())
            self.assertEqual([r[0] for r in self.db.execute("SELECT post FROM ranked_once_attempt")], ["11"])
            self.assertEqual(ranked_once.retryable(self.log), {"11"})
        finally:
            release.set()
        self.assertTrue(finished.wait(1))
        self.submit.assert_not_called()

    def test_verified_original_and_exact_text_reach_panel_then_submit_and_audit(self):
        def verified(post, note, hosts, *, audit, final):
            audit.update(claim_verdict="supported", claim_review={
                "verdict": "supported", "subject_match": "established",
                "claims": [{"wording": "opens at noon on Sundays", "evidence": [{
                    "source": "https://example.org/hours", "location": "Hours", "excerpt": "Sunday 12–5",
                }]}],
            })
            return "direct_records"

        self.verify.side_effect = verified
        self.panel.side_effect = self.run_panel
        replies = [
            {"verdict": "potentially_misleading", "author_meaning": "Closed all Sunday",
             "author_spans": ["The museum is closed on Sundays."], "target_kind": "standing_rule", "reason": "Wrong hours"},
            {"C1": {"finding": "supported", "reference": "C1.E1", "reason": "Same museum",
                    "event_link": "same_context",
                    "alignment": "matched", "date_basis": "none", "figures": "none", "source_span": "Sunday 12–5",
                    "relation": "direct", "record_kind": "standing_rule", "timing": "established", "note_span": "opens at noon on Sundays"}},
            {"verdict": "approve", "central_claim": "C1", "reader_change": "Sunday access is possible.",
             "author_span": "The museum is closed on Sundays.",
             "source_kind": "firsthand",
             "effect": "refutes", "surviving_scenario": "none", "note_span": "opens at noon on Sundays",
             "reason": "Corrects the published hours"},
        ]
        with patch.object(review.agent_panel, "get_grok_search_json_response", side_effect=replies) as ask:
            self.send()
        self.assertEqual(ask.call_count, 3)
        self.original.assert_called_once_with("10")
        self.verify.assert_called_once()
        self.assertTrue(self.verify.call_args.kwargs["final"])
        self.panel.assert_called_once()
        self.assertEqual(self.panel.call_args.args[:2], (self.post("10"), self.note))
        self.history.assert_called_with(test_mode=False)
        self.submit.assert_called_once_with(self.note, test_mode=False)
        self.receipt.assert_called_once()
        self.assertEqual(self.receipt.call_args.kwargs["note_id"], "900")
        row = self.db.execute(
            "SELECT stage,note_id,send_attempted,draft_digest FROM submissions WHERE post='10'"
        ).fetchone()
        self.assertEqual(tuple(row), ("confirmed", "900", 1, sha256(self.note.note_text.encode()).hexdigest()))

    def handoff(self):
        import time
        from draft import Draft, QuotaReview
        compete.save(self.db, "public_expand_review", True)
        digest = sha256(self.note.note_text.encode()).hexdigest()
        review = QuotaReview(digest, .4, "gateway_pages", "direct_evidence", "positive", "", 95)
        draft = Draft("positive", self.note, score=.4, quota_review=review)
        token = public_quota.current_review.set((self.post("10"), draft, review.route, time.monotonic()))
        self.addCleanup(public_quota.current_review.reset, token)

    def test_ranked_once_negative_scores_and_duplicate_posts(self):
        import ranked_once
        from draft import Draft
        from types import SimpleNamespace
        compete.save(self.db, "public_expand_review", True)
        args = SimpleNamespace(log=self.log, model="fixture", public_quota_model="fixture",
                               workers=4, public_scope_publisher=[])
        def candidate(pid, score):
            return Draft("nonpositive", self.note.model_copy(update={"post_id":pid}), score, True)
        primary_checks = set()
        def check(post, note, hosts, *, model, audit, final, require_primary=False):
            if require_primary:
                primary_checks.add(note.post_id)
            audit.update(supported=True, all_citations_checked=note.post_id!="14",
                         relation="direct_evidence", claim_verdict="supported")
            return "gateway_pages"
        sample = [candidate("11",-2.5), candidate("12",-.3), candidate("12",-.7), candidate("14",-.1)]
        self.submit.side_effect = [{"data":{"id":"901"}},{"data":{"id":"902"}}]
        with patch.object(ranked_once,"previews",return_value=sample), patch.object(public_quota,"verify_positive",check):
            ranked_once.run(self.db,args,[self.post(i) for i in ("11","12","14")],None,compete.remember,
                            compete.flush,self.now+100,SimpleNamespace(serving_policy="",generation=1),2,96*3600)
        self.assertEqual([c.args[0].post_id for c in self.submit.call_args_list],["12","11"])
        self.assertEqual(primary_checks, set())
        self.assertEqual({c.args[1].post_id for c in self.panel.call_args_list}, {"11", "12"})
        self.assertTrue(all(c.kwargs.get("parallel") for c in self.panel.call_args_list))

    def test_single_pass_cannot_bypass_independent_review_or_reuse_wrong_hash(self):
        import ranked_once
        from draft import Draft
        item = self.post("11")
        note = self.note.model_copy(update={"post_id": "11"})
        def verified(*args, audit, **kw):
            audit.update(supported=True, all_citations_checked=True, relation="direct_evidence", claim_verdict="supported")
            return "gateway_pages"
        def mismatch(post, note, audit, **kw):
            audit["agent_panel"] = {"decision": "approved", "draft_hash": "other"}
            return "approved"
        with patch.object(public_quota, "verify_positive", verified):
            def ungrounded(post, note, audit, **kw):
                audit["agent_panel"] = {"decision": "approved", "draft_hash": sha256(note.note_text.encode()).hexdigest(),
                                        "judge": {"source_kind": "unresolved"}}
                return "approved"
            for decision in (mismatch, ungrounded, lambda *args, **kw: "withhold", lambda *args, **kw: "retry"):
                self.panel.side_effect = decision
                result = ranked_once.check(item, Draft("positive", note, .8, True), (), "fixture", "", self.log)
                self.assertIsNone(result[0])

    def test_across_batches_compare_slow_better_draft_before_spending_last_slot(self):
        import ranked_once
        import time
        from draft import Draft
        from types import SimpleNamespace
        compete.save(self.db, "public_expand_review", True)
        args = SimpleNamespace(log=self.log, model="fixture", public_quota_model=None, workers=2,
                               public_scope_publisher=[])
        def assess(post, *args, **kwargs):
            pid = post.post.post_id
            if pid == "13":
                time.sleep(.06)
            if pid == "12":
                return Draft("NO NOTE NEEDED")
            return Draft("positive", self.note.model_copy(update={"post_id":pid}), 2.0 if pid=="13" else .01, True)
        def verified(*args, audit, **kw):
            audit.update(supported=True, all_citations_checked=True, relation="direct_evidence", claim_verdict="supported")
            return "gateway_pages"
        with patch.object(public_quota, "verify_positive", verified):
            ranked_once.run(self.db,args,[self.post(i) for i in ("11","12","13")],assess,compete.remember,
                            compete.flush,self.now+100,SimpleNamespace(serving_policy="",generation=1),1,96*3600)
        self.assertEqual([c.args[0].post_id for c in self.submit.call_args_list],["13"])
        self.assertEqual(self.panel.call_count,2)
        self.assertIn("11", ranked_once.unspent(self.log))
        self.assertNotIn("13", ranked_once.unspent(self.log))

    def test_recovered_preview_keeps_evidence_and_prior_material_veto_binds_exact_text(self):
        import ranked_once
        from iterate import record
        from quota_selection import digest
        from draft import Draft
        preview = self.log.with_name("draft-previews.jsonl")
        for text in ("A", "B"):
            note = self.note.model_copy(update={"note_text": text + " https://example.org"})
            key = digest(Draft("positive", note, .5))
            record(self.log, event="draft_attempt", mode="public", post_id="10", draft_hash=key,
                   verified=True, score=.5, evidence={"strength":.72})
            record(preview, event="draft_preview", note_text=note.note_text, post_id="10", draft_hash=key, score=.5)
            if text == "A":
                record(self.log,event="ranked_evidence_review",post_id="10",draft_hash=key,
                       scope_failure="claim_mismatch",supported=False)
            else:
                record(self.log,event="ranked_check_error",post_id="10",draft_hash=key,error="ReadTimeout")
        drafts = ranked_once.previews(self.log, {"10"})
        self.assertEqual([d.note.note_text for d in drafts], ["B https://example.org"])
        self.assertEqual(drafts[0].evidence, {"strength":.72})

    def test_explicit_material_qualification_uses_both_reviews_and_the_exact_draft(self):
        from dataclasses import replace
        import ranked_once
        from draft import Draft
        from quota_selection import eligible

        item = self.post("11")
        note = self.note.model_copy(update={"post_id": "11"})
        base = dict(
            relation="documented_limitation", impact="qualification", explicit_spans=True,
            supported=True, all_citations_checked=True, claim_verdict="supported",
            claim_review=dict(verdict="supported", subject_match="established",
                              material_correction="The museum opens at noon, on Sundays only."),
        )
        def run(**updates):
            def verify(*args, audit, **kwargs):
                audit.update(dict(base, **updates))
                return "gateway_pages"
            draft = Draft("nonpositive", note, -.4, True)
            with patch.object(public_quota, "verify_positive", verify):
                return ranked_once.check(item, draft, (), "fixture", "policy")

        approved, route, checked, rank = run()
        self.assertTrue(eligible(approved, route, wide=True))
        self.assertFalse(eligible(approved, route, wide=False))
        self.assertLess(rank, run(relation="direct_evidence")[3])
        self.assertFalse(eligible(replace(approved, note=note.model_copy(update={"note_text": "Other"})),
                                  route, wide=True))
        token = public_quota.current_review.set((item, approved, route, checked))
        self.addCleanup(public_quota.current_review.reset, token)
        self.assertTrue(public_quota.fresh_approval(note, item))
        for changes in (dict(explicit_spans=False), dict(claim_verdict="insufficient"),
                        dict(impact="background"), dict(relation="silence_only"), dict(claim_review={}),
                        dict(citation_mismatch="excerpt_mismatch"), dict(all_citations_checked=False),
                        dict(claim_review=dict(base["claim_review"], subject_match="different"))):
            with self.subTest(changes=changes):
                self.assertIsNone(run(**changes)[0])

    def test_recoverable_rejections_remain_rankable_after_first_pass(self):
        import ranked_once
        from unittest.mock import patch
        rows = [
            {"event": "draft_attempt", "mode": "public", "post_id": "a", "outcome": "NO NOTE NEEDED"},
            {"event": "draft_attempt", "mode": "public", "post_id": "b", "outcome": "NOT ENOUGH EVIDENCE"},
            {"event": "draft_attempt", "mode": "public", "post_id": "c", "outcome": "DRAFT FAILED EVIDENCE CHECK"},
            {"event": "draft_attempt", "mode": "public", "post_id": "d", "outcome": "positive"},
            {"event": "submitted", "post_id": "b"},
        ]
        with patch.object(ranked_once.q, "read_events", return_value=rows):
            self.assertEqual(ranked_once.recoverable_candidates(self.log), {"a", "c"})

    def test_live_pair_sends_once_without_duplicate_review(self):
        self.handoff()
        self.send()
        self.send()
        self.verify.assert_not_called()
        self.panel.assert_not_called()
        self.history.assert_called_once_with(test_mode=False)
        self.submit.assert_called_once_with(self.note, test_mode=False)
        self.receipt.assert_called_once()

    def test_changed_context_rechecks_instead_of_reusing(self):
        self.handoff()
        changed = self.post("10")
        changed.post.text = "Edited"
        self.original.side_effect = lambda pid: changed
        self.verify.return_value = None
        self.send()
        self.verify.assert_called_once()
        self.submit.assert_not_called()

    def test_live_pair_respects_account_history(self):
        self.handoff()
        self.history.return_value = [{"post_id": "10"}]
        self.send()
        self.submit.assert_not_called()

    def test_repeated_unreadable_source_retires_unsent_draft_for_one_rewrite(self):
        compete.save(self.db, "public_expand_review", True)

        def unreadable(post, note, hosts, *, audit, final):
            audit.update(claim_verdict="insufficient", citation_capture={"https://example.org/hours": "unreadable"})

        self.verify.side_effect = unreadable
        self.send()
        self.assertEqual(self.db.execute("SELECT review_retry_count FROM submissions").fetchone()[0], 1)
        self.db.execute("UPDATE submissions SET retry_at=0")
        self.send()
        self.assertEqual(tuple(self.db.execute(
            "SELECT stage,withheld_reason,send_attempted FROM submissions").fetchone()),
            ("rejected", "unreadable_sources", 0))
        self.submit.assert_not_called()
        self.panel.assert_not_called()

    def test_failed_evidence_check_cannot_be_overridden_by_panel(self):
        self.verify.return_value = None
        self.send()
        self.verify.assert_called_once()
        self.panel.assert_not_called()
        self.submit.assert_not_called()

    def old_post(self, hours, impressions=10000):
        compete.save(self.db, "public_max_post_age_hours", 48)
        created = self.now - hours*3600
        self.db.execute("UPDATE submissions SET created=? WHERE post='10'", (created,))
        item = self.post("10")
        item.post.created_at = datetime.fromtimestamp(created, UTC)
        item.post.impression_count = impressions
        return item

    def test_oldest_band_needs_measured_growth_and_primary_source_even_with_positive_score(self):
        item = self.old_post(36)
        public_quota.rising_posts.observe(self.db, [item], self.now - 360)
        item.post.impression_count += 100
        with patch.object(public_quota, "get_public_page", return_value=([item], None)):
            self.send()
        self.assertTrue(self.verify.call_args.kwargs["require_primary"])
        self.submit.assert_called_once()

    def test_oldest_band_cannot_send_on_unknown_or_low_growth(self):
        item = self.old_post(42, 5000000)
        with patch.object(public_quota, "get_public_page", return_value=([item], None)):
            self.send()
            self.submit.assert_not_called()
            self.db.execute("UPDATE submissions SET retry_at=0")
            item.post.impression_count -= 99
            public_quota.rising_posts.observe(self.db, [item], self.now - 360)
            item.post.impression_count += 99
            self.send()
        self.assertEqual(self.db.execute("SELECT stage FROM submissions").fetchone()[0], "ready")
        self.submit.assert_not_called()

    def test_review_crossing_36_hours_requires_a_fresh_late_review(self):
        self.old_post(36-1/3600)
        with patch("compete.time.time", return_value=self.now) as clock:
            def approve(*args):
                clock.return_value = self.now + 2
                return self.approve(*args)
            self.panel.side_effect = approve
            self.send()
        self.submit.assert_not_called()
        self.assertEqual(self.db.execute("SELECT stage FROM submissions").fetchone()[0], "ready")

    def test_48_hours_is_exclusive(self):
        self.old_post(48)
        self.send()
        self.assertEqual(self.db.execute("SELECT stage FROM submissions").fetchone()[0], "expired")
        self.verify.assert_not_called()
        self.submit.assert_not_called()

    def test_panel_veto_blocks_verified_draft(self):
        def veto(post, note, audit):
            self.approve(post, note, audit)
            audit["agent_panel"]["decision"] = "withhold"
            return "withhold"

        self.panel.side_effect = veto
        self.send()
        self.panel.assert_called_once()
        self.submit.assert_not_called()

    def test_approved_return_without_matching_panel_record_cannot_authorize_send(self):
        for pid, decision, digest in (
            ("10", "approved", "0" * 64),
            ("11", "withhold", sha256(self.note.note_text.encode()).hexdigest()),
        ):
            with self.subTest(post=pid):
                if pid != "10":
                    self.enqueue(pid)

                def contradictory(post, note, audit):
                    audit["agent_panel"] = {"decision": decision, "draft_hash": digest}
                    return "approved"

                self.panel.side_effect = contradictory
                self.send(pid)
                self.submit.assert_not_called()
        self.assertEqual(self.panel.call_count, 2)

    def test_quota_is_refreshed_even_if_review_finishes_inside_cache_window(self):
        self.quota.side_effect = [
            {"can_write_notes": True, "remaining_quota": 1},
            {"can_write_notes": False, "remaining_quota": 0},
        ]
        self.send()
        self.panel.assert_called_once()
        self.assertEqual(self.quota.call_count, 2)
        self.submit.assert_not_called()

    def test_teammate_wrote_on_same_post_during_review(self):
        def teammate(post, note, audit):
            self.history.return_value = [{"id": "901", "info": {"post_id": "10", "text": "Another note"}}]
            return self.approve(post, note, audit)

        self.panel.side_effect = teammate
        self.send()
        self.panel.assert_called_once()
        self.history.assert_called_with(test_mode=False)
        self.submit.assert_not_called()

    def test_history_outage_preserves_draft_and_defers_submission(self):
        self.history.side_effect = TimeoutError
        self.send()
        self.history.assert_called_with(test_mode=False)
        self.submit.assert_not_called()
        row = self.db.execute(
            "SELECT stage,body,retry_at,send_attempted FROM submissions WHERE post='10'"
        ).fetchone()
        self.assertEqual((row["stage"], row["body"], row["send_attempted"]), ("ready", self.note.model_dump_json(), 0))
        self.assertGreater(row["retry_at"], self.now)

    def test_unresolved_submission_stops_other_posts_even_with_free_slots(self):
        self.db.execute(
            """INSERT INTO submissions(mode,post,stage,send_attempted,at)
               VALUES('public','12','sending',1,?)""", (self.now - 30,)
        )
        self.send()
        self.submit.assert_not_called()

    def test_session_cap_includes_old_confirmations_even_if_quota_reopens(self):
        self.db.execute(
            """INSERT INTO submissions(mode,post,stage,note_id,at)
               VALUES('public','12','confirmed','899',?)""", (self.now - 90000,)
        )
        self.enqueue("11")
        self.send()
        self.send("11")
        self.submit.assert_called_once_with(self.note, test_mode=False)
