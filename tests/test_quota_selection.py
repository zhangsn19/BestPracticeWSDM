"""Exercise the public writer with synthetic text, offline evidence and no X requests."""

import json
import sqlite3
import time
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import compete
import public_quota as quota
import quota_selection as selection
from data_models import Post, PostWithContext, ProposedMisleadingNote
from draft import Draft
from note_writer import citation_support as support
from note_writer.write_note import NO_NOTE_NEEDED


class SoftRankTests(TestCase):
    def test_rules_alone_cannot_resolve_population_claim(self):
        from note_writer import write_note
        review = dict(impact="qualification", claim_type="population_or_effect",
                      finding_type="rule_only", relation="direct_evidence",
                      target_claim="Most households will pay more", cited_finding="Tax brackets changed",
                      supported=True)
        audit = {}
        with patch.object(write_note, "get_grok_search_json_response", return_value=review):
            self.assertFalse(write_note._verify_note(review["target_claim"], review["cited_finding"],
                                                     material_review=audit))
        self.assertEqual(audit["impact"], "background")
        self.assertEqual(audit["scope_failure"], "claim_mismatch")

    def test_evidence_rewards_distinct_opened_sources_only(self):
        import public_rank
        a, b = "https://a.example/report", "https://b.example/statement"
        record = dict(sources=[dict(url=a, support="first"), dict(url=b, support="first")],
                      relevance=95, reliability=90, coverage=80)
        self.assertEqual(public_rank.evidence_scores(record, [])["strength"], 0)
        one = public_rank.evidence_scores(record, [a])
        self.assertEqual(public_rank.evidence_scores(record, [a, b]), one)
        record["sources"][1]["support"] = "second"
        two = public_rank.evidence_scores(record, [a, b])
        self.assertGreater(two["strength"], one["strength"])
        self.assertLess(public_rank.combined_priority(.9, two, .2),
                        public_rank.combined_priority(.7, one))
        self.assertLess(public_rank.combined_priority(.9, two, claim_verdict="unsupported"),
                        public_rank.combined_priority(.7, one, claim_verdict="supported"))

    def test_retry_weight_tracks_eligibility_separately_from_evidence(self):
        from ranked_once import retry_weights

        with TemporaryDirectory() as tmp:
            log = Path(tmp) / "run.jsonl"
            def emit(event, pid, **fields):
                with log.open("a") as f:
                    print(json.dumps(dict(event=event, post_id=pid, **fields)), file=f)

            for pid, reason in (("sports", "IneligibleEvaluationError"),
                                ("weather", "ReadTimeout"), ("film", "SchemaMismatch")):
                emit("evaluation_error", pid, reason=reason)
                emit("draft_attempt", pid, mode="public", outcome="error")
                emit("ranked_candidate_score", pid, priority=.8)
            emit("evaluation_error", "museum", reason="IneligibleEvaluationError")
            emit("draft_attempt", "museum", mode="test", outcome="error")
            emit("ranked_candidate_score", "museum", priority=.8)
            emit("submission_error", "closed", reason="post_full")
            weights = retry_weights(log)
            self.assertGreater(weights["sports"], 0)
            self.assertLess(weights["sports"], weights["weather"])
            self.assertEqual([weights[k] for k in ("weather", "film", "museum", "closed")],
                             [.8, .8, .8, 0.])
            emit("evaluation", "sports", claim_opinion_score=-1)
            emit("draft_attempt", "sports", mode="public", outcome="nonpositive")
            emit("ranked_candidate_score", "sports", priority=.8)
            self.assertEqual(retry_weights(log)["sports"], .8)

    def test_partial_evidence_improves_retry_rank_without_dropping_zero(self):
        import ranked_once
        with TemporaryDirectory() as tmp:
            log = Path(tmp) / "run.jsonl"
            log.write_text("".join(json.dumps(dict(event="draft_attempt", mode="public",
                post_id=str(i), outcome="NOT ENOUGH EVIDENCE", evidence={"strength": value}))
                + "\n" for i, value in enumerate((0., .35, .8))))
            weights = ranked_once.retry_weights(log)
            self.assertGreater(weights["0"], 0)
            self.assertLess(weights["0"], weights["1"])
            self.assertLess(weights["1"], weights["2"])

    def test_priority_is_continuous_and_older_posts_remain_rankable(self):
        import public_rank
        fresh = public_rank.priority(age_hours=1, has_source_lead=True, has_reader_hint=True,
                                     context_complete=True)
        old = public_rank.priority(age_hours=96, has_source_lead=False, has_reader_hint=False,
                                   context_complete=False)
        self.assertGreater(fresh, old)
        self.assertGreaterEqual(old, 0)
        self.assertLessEqual(fresh, 1)

    def test_evidence_signals_affect_rank_without_becoming_a_probability_claim(self):
        import public_rank
        supported = public_rank.draft_priority(70, 1, 1, True, True, True)
        weak = public_rank.draft_priority(-40, 0, 0, False, False, False)
        self.assertGreater(supported, weak)


URL = "https://agency.example/eligibility"
RULE = "A pass requires a mobility award."
# Only the two X scores are from the December 13 case. The missing drafts are not reconstructed.
SCORES = (-0.3225686252117157, -0.35488182306289673)


def draft(score, text=RULE):
    note = ProposedMisleadingNote(post_id="123", note_text=f"{text} {URL}", misleading_tags=["factual_error"])
    return Draft("positive" if score > 0 else "nonpositive", note, score, generated=True)


class SelectionTests(TestCase):
    def setUp(self):
        self.log = Path(self.enterContext(TemporaryDirectory())) / "mock.jsonl"
        self.now = time.time()
        self.post = PostWithContext(post=Post(
            post_id="123", text="All residents get a pass.", author_id="a", media=[],
            created_at=datetime.fromtimestamp(self.now - 600, UTC)))
        self.policy = quota.rsi.ResearchStrategy("base", separate_research=True, open_citations=True).encode()
        self.relation = "direct_evidence"
        self.excerpt = RULE
        self.primary = URL
        self.readable = True
        self.verifier = self.enterContext(patch("note_writer.write_note.get_grok_search_json_response",
                                                side_effect=self.material))
        self.auditor = self.enterContext(patch.object(support, "get_grok_search_json_response",
                                                     side_effect=self.check_claims))
        self.assess = Mock()

    def material(self, prompt, schema, *, page_actions, **kwargs):
        page_actions.append(URL)
        data = next(json.loads(line) for line in prompt.splitlines() if line.startswith('{"post":'))
        span = support.prose_only(data["draft"])
        return dict(supported=True, fluent=True, scope_checks=[dict(
                    span=span, kind="fact", basis="explicit_record", evidence=[dict(url=URL, excerpt=RULE)])],
                    relation=self.relation, target_claim="All residents qualify",
                    cited_finding=RULE)

    def check_claims(self, prompt, schema, **kwargs):
        if schema == support.EXTRACT_SCHEMA:
            if self.readable:
                kwargs["page_actions"].append(URL)
            return {"passages": [RULE]}
        self.assertFalse(kwargs["search"])
        self.assertIn("primary_source", schema["required"])
        return dict(verdict="supported", subject_match="established", material_correction=RULE,
                    primary_source=self.primary, central_claim=RULE, explanation="Direct rule", claims=[
                        dict(wording=RULE, evidence=[dict(source=URL, location="passage 1", excerpt=self.excerpt)])
                    ])

    def study(self, *attempts):
        self.assess.side_effect = attempts
        return quota._study_claimed(self.post, self.log, self.policy, self.assess, (), None, wide=True)

    def test_two_nonpositive_drafts_prompt_a_blind_search_and_keep_exact_earlier_evidence(self):
        first, second = draft(SCORES[0], "Other words."), draft(SCORES[1])
        chosen, route = self.study(first, second, Draft("PREVIOUSLY SCORED DRAFT"))
        self.assertEqual(self.assess.call_count, 3)
        blind = self.assess.call_args
        self.assertNotIn("rejected", blind.kwargs)
        self.assertNotIn(first.note.note_text, blind.args[2])
        self.assertIn(selection.BLIND_GUIDE, quota.rsi.ResearchStrategy.decode(blind.args[2]).instruction)
        self.assertEqual(blind.kwargs["previously_scored_hashes"],
                         (selection.digest(first), selection.digest(second)))
        self.assertEqual((chosen.note, chosen.outcome, chosen.score), (second.note, "nonpositive", SCORES[1]))
        self.assertEqual(route, "gateway_pages")
        self.assertTrue(selection.eligible(chosen, route, wide=True))
        for changed in (replace(chosen, note=first.note), replace(chosen, score=0), replace(chosen, quota_review=None)):
            self.assertFalse(selection.eligible(changed, route, wide=True))
        self.assertFalse(selection.eligible(chosen, "mixed", wide=True))

    def test_new_primary_draft_with_positive_score_takes_ordinary_path(self):
        third = draft(0.4)
        chosen, route = self.study(draft(SCORES[0], "First."), draft(SCORES[1], "Second."), third)
        self.assertEqual(chosen.note, third.note)
        self.assertEqual(chosen.quota_review.policy, self.assess.call_args.args[2])
        self.assertTrue(selection.eligible(chosen, route, wide=True))
        self.auditor.assert_not_called()

    def test_inclusive_edges_keep_original_when_rewrite_cannot_find_a_new_source(self):
        for score in (0, -0.5):
            with self.subTest(score=score):
                chosen, route = self.study(draft(score), Draft("NOT ENOUGH EVIDENCE"))
                self.assertTrue(selection.eligible(chosen, route, wide=True))
                self.assertEqual(chosen.score, score)

    def test_no_need_finding_still_goes_to_the_abstention_path(self):
        chosen, route = self.study(draft(-0.2), Draft(NO_NOTE_NEEDED))
        self.assertEqual((chosen.outcome, route), (NO_NOTE_NEEDED, None))
        self.verifier.assert_not_called()

    def test_ranked_abstention_preserves_only_independently_checked_drafts(self):
        first = draft(-0.2)
        for quality in (None, 83):
            with patch.object(selection.pair_review, "grade", return_value=quality) as grade:
                chosen, route = selection.choose(self.post, self.log,
                    [(first, self.policy), (Draft(NO_NOTE_NEEDED), self.policy)], (), None,
                    quota.verify_positive, wide=True, expand=True, rank_pairs=True)
                grade.assert_called_once()
                self.assertEqual(bool(route), quality is not None)
                if route:
                    self.assertEqual(chosen.note, first.note)

    def test_unqualified_evidence_cannot_be_promoted(self):
        for field, value in (("relation", "documented_limitation"), ("primary", ""),
                             ("primary", "https://unrelated.example/"), ("excerpt", "Wrong passage"),
                             ("readable", False)):
            with self.subTest(field=field), patch.object(self, field, value):
                chosen, route = self.study(draft(-0.2), Draft("NOT ENOUGH EVIDENCE"))
                self.assertIsNone(route)
                self.assertEqual(chosen.outcome, "unverified")

    def test_below_band_invalid_scores_and_missing_context_do_not_trigger_expensive_checks(self):
        for score in (-0.5001, None, False, "0", float("nan"), float("-inf"), float("inf"), 2):
            with self.subTest(score=score):
                bad = replace(draft(-0.1), score=score)
                self.assertIsNone(self.study(bad, bad)[1])
        self.post.post.attachment_count = 1
        self.assertIsNone(self.study(draft(-0.2), draft(-0.1, "Alternative."))[1])
        self.verifier.assert_not_called()

    def test_expansion_binds_below_floor_score_to_primary_passage_and_exact_text(self):
        original = draft(-1.75)
        def review():
            return selection.choose(self.post, self.log, [(original, self.policy)], (), None, quota.verify_positive,
                                    wide=True, expand=True)
        checked, route = review()
        self.assertTrue(selection.eligible(checked, route, wide=True))
        self.assertFalse(selection.eligible(checked, route, wide=False))
        self.assertEqual(checked.quota_review.basis, selection.EXPANDED)
        with sqlite3.connect(":memory:") as db:
            compete.initialize(db)
            digest = selection.digest(original)
            db.execute("""INSERT INTO public_quota_candidates(post,level,score,scored_digest,review_basis)
                       VALUES('123',2,?,?,?)""", (original.score, digest, selection.EXPANDED))
            self.assertEqual(quota.send_review(db, "123", digest, True, expand=True), (None, True))
            self.assertTrue(quota.send_review(db, "123", digest, True)[0])
            self.assertTrue(quota.send_review(db, "123", "mismatch", True, expand=True)[0])
        self.excerpt = "A different fact."
        self.assertIsNone(review()[1])
        self.post.post.attachment_count = 1
        self.assertIsNone(review()[1])

    def test_sourced_review_keeps_real_x_score_and_requires_primary_evidence_and_panel_mode(self):
        self.post.probe_record_url = URL
        original = draft(-1.88)

        def research():
            return quota._study_claimed(self.post, self.log, self.policy, Mock(return_value=original),
                                        (), None, wide=True, multi_agent=True, allow_revision=False)

        checked, route = research()
        self.assertTrue(selection.eligible(checked, route, wide=True))
        self.assertEqual(checked.score, -1.88)
        self.assertEqual(checked.quota_review.basis, selection.SOURCED)
        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        compete.initialize(db)
        digest = selection.digest(checked)
        db.execute("""INSERT INTO public_quota_candidates(post,level,score,scored_digest,review_basis)
                      VALUES('123',1,?,?,?)""", (checked.score, digest, selection.SOURCED))
        self.assertEqual(quota.send_review(db, "123", digest, True, multi_agent=True), (None, True))
        self.assertTrue(quota.send_review(db, "123", digest, True)[0])
        self.assertTrue(quota.send_review(db, "123", "wrong", True, multi_agent=True)[0])
        self.relation = "documented_limitation"
        self.assertIsNone(research()[1])
        self.relation = "direct_evidence"
        self.primary = ""
        self.assertIsNone(research()[1])
        self.primary = URL
        self.post.probe_record_url = None
        self.assertIsNone(research()[1])
        self.assertIsNone(self.study(original, original)[1])

    def test_source_first_only_retries_eligible_unsubmitted_leads_once(self):
        from rising_posts import Pace
        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        compete.initialize(db)
        posts, pace = [], {}
        for pid, outcome in [("123", "NOT ENOUGH EVIDENCE"), ("124", NO_NOTE_NEEDED),
                             ("125", "unverified"), ("126", "pair_withheld")]:
            db.execute("INSERT INTO public_quota_candidates(post,level,last_attempt,attempts,outcome) VALUES(?,1,?,1,?)",
                       (pid, self.now - 600, outcome))
            p = self.post.model_copy(deep=True)
            p.post.post_id = pid
            p.suggested_source_links_with_counts = [{"url": "https://example.org/record", "count": "1"}]
            posts.append(p)
            pace[pid] = Pace("unknown", 0, 0)
        db.execute("INSERT INTO submissions(mode,post,stage) VALUES('public','125','rejected')")
        [chosen] = quota.source_first_candidates(db, posts, pace, self.now, 48*3600, 16)
        self.assertEqual(chosen.post.post_id, "123")
        self.assertEqual(chosen.probe_record_url, "https://example.org/record")
        self.assertFalse(quota.source_first_candidates(db, posts, pace, self.now, 48*3600, 16))
        db.execute("UPDATE public_quota_candidates SET outcome='error',last_attempt=? WHERE post='123'", (self.now,))
        self.assertFalse(quota.source_first_candidates(db, posts, pace, self.now+10, 48*3600, 16))
        self.assertEqual(len(quota.source_first_candidates(db, posts, pace, self.now+301, 48*3600, 16)), 1)
        self.assertFalse(quota.source_first_candidates(db, posts, pace, self.now+610, 48*3600, 16))

    def test_claim_pass_ranks_abstentions_without_reopening_submissions(self):
        from rising_posts import Pace
        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        compete.initialize(db)
        posts, pace = [], {}
        for pid, label in [("123", NO_NOTE_NEEDED), ("124", "NOT ENOUGH EVIDENCE"), ("125", NO_NOTE_NEEDED)]:
            db.execute("INSERT INTO public_quota_candidates(post,level,attempts,outcome,last_attempt) VALUES(?,1,1,?,?)",
                       (pid, label, self.now-301))
            item = self.post.model_copy(deep=True)
            item.post.post_id = pid
            posts.append(item)
            pace[pid] = Pace("unknown", 0, 0)
        db.execute("INSERT INTO submissions(mode,post,stage) VALUES('public','125','rejected')")
        self.assertFalse(quota.claim_batch(db, posts, pace, self.now, 48*3600, 1, reserved=[posts[1]]))
        self.assertEqual(quota.claim_batch(db, posts, pace, self.now, 48*3600, 2, reserved=[posts[0]]), [posts[1]])
        self.assertEqual(quota.claim_batch(db, posts, pace, self.now, 48*3600, 16), [posts[0]])
        self.assertFalse(quota.claim_batch(db, posts, pace, self.now, 48*3600, 16))

    def test_technical_recovery_is_bounded_and_excludes_submissions(self):
        from rising_posts import Pace
        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        compete.initialize(db)
        posts, pace = [], {}
        for pid, outcome in [("123", "error"), ("124", NO_NOTE_NEEDED), ("125", "error")]:
            db.execute("INSERT INTO public_quota_candidates(post,level,attempts,outcome,last_attempt) VALUES(?,1,1,?,?)",
                       (pid, outcome, self.now-121))
            item = self.post.model_copy(deep=True)
            item.post.post_id = pid
            posts.append(item)
            pace[pid] = Pace("unknown", 0, 0)
        db.execute("INSERT INTO submissions(mode,post,stage) VALUES('public','125','rejected')")
        self.assertEqual(quota.recovery_batch(db, posts, pace, self.now, 48*3600, 16), posts[:1])
        self.assertFalse(quota.recovery_batch(db, posts, pace, self.now, 48*3600, 16))
        from unittest.mock import patch
        db.execute("UPDATE public_quota_candidates SET last_attempt=?", (self.now+1,))
        with patch("note_writer.write_note.attached_images", return_value=(("preview", "url"),)), patch(
            "note_writer.paratera.inline_image", return_value="image"
        ) as read:
            self.assertEqual(quota.restored_media_batch(db, posts, pace, self.now+130, 48*3600, 16), posts[:1])
            self.assertFalse(quota.restored_media_batch(db, posts, pace, self.now+300, 48*3600, 16))
            read.assert_called_once_with("url")

    def test_expand_only_once_never_reopens_vetoes_or_abstentions(self):
        from rising_posts import Pace
        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        compete.initialize(db)
        posts, pace = [], {}
        for pid, outcome in [("123", "nonpositive"), ("124", NO_NOTE_NEEDED), ("125", "unverified")]:
            db.execute("INSERT INTO public_quota_candidates(post,level,attempts,outcome) VALUES(?,1,1,?)", (pid, outcome))
            p = self.post.model_copy(deep=True)
            p.post.post_id = pid
            posts.append(p)
            pace[pid] = Pace("unknown", 0, 0)
        db.execute("INSERT INTO submissions(mode,post,stage) VALUES('public','125','rejected')")
        self.assertEqual(quota.expanded_candidates(db, posts, pace, self.now, 48*3600), [self.post])
        self.assertFalse(quota.expanded_candidates(db, posts, pace, self.now, 48*3600))
        self.auditor.assert_not_called()

    def test_direct_record_ranks_before_indirect_context_then_score_breaks_ties(self):
        direct = self.study(draft(-0.2), Draft("NOT ENOUGH EVIDENCE"))
        better = self.study(draft(0.1))
        self.relation = "documented_limitation"
        indirect = self.study(draft(1.0))
        self.assertGreater(selection.preference(*better), selection.preference(*direct))
        self.assertGreater(selection.preference(*direct), selection.preference(*indirect))

    def run_queue(self, verdict, quota_values=None):
        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        db.row_factory = sqlite3.Row
        compete.initialize(db)
        compete.save(db, "quota_driven_public", True)
        compete.save(db, "public_research_on_quota", True)
        args = SimpleNamespace(log=self.log, model="mock", workers=1, public_research_on_quota=True)
        self.assess.side_effect = [draft(SCORES[0]), Draft("NOT ENOUGH EVIDENCE")]
        self.send = self.enterContext(patch.object(compete, "submit_note", return_value={"data": {"id": "456"}}))
        self.receipt = self.enterContext(patch.object(compete.receipt_audit, "run"))
        self.final = self.enterContext(patch.object(compete.public_source_review, "review_for_public_send",
                                                  return_value=verdict))
        self.enterContext(patch.object(compete, "END", self.now+3600))
        self.enterContext(patch.object(quota, "refresh", return_value=1, side_effect=quota_values))
        self.enterContext(patch.object(quota, "candidates", return_value=[self.post]))
        self.enterContext(patch.object(quota, "reserve_vote_slot", side_effect=AssertionError("No vote trial")))
        self.enterContext(patch.object(quota.rsi, "latest_trial",
                                       return_value=SimpleNamespace(generation=1, serving_policy=self.policy)))
        quota.step(db, args, [self.post], self.assess, compete.remember, compete.flush, self.now+3600, 1)
        return db

    def test_queue_keeps_original_score_and_requires_final_approval_and_receipt(self):
        db = self.run_queue("approved")
        self.final.assert_called_once()
        self.assertTrue(self.final.call_args.kwargs["require_primary"])
        self.send.assert_called_once_with(draft(SCORES[0]).note, test_mode=False)
        self.receipt.assert_called_once()
        self.assertEqual(tuple(db.execute("SELECT outcome,score,verified FROM public_quota_candidates").fetchone()),
                         ("nonpositive", SCORES[0], "gateway_pages"))
        self.assertEqual(tuple(db.execute("SELECT stage,note_id,draft_digest FROM submissions").fetchone()),
                         ("confirmed", "456", selection.digest(draft(SCORES[0]))))
        decision = next(e for e in map(json.loads, self.log.read_text().splitlines())
                        if e["event"] == "public_quota_decision")
        self.assertEqual(decision["basis"], "primary_passage")
        self.assertEqual(decision["draft_hash"], selection.digest(draft(SCORES[0])))
        self.assertEqual(tuple(db.execute("SELECT attempts,scored_digest,review_basis FROM public_quota_candidates")
                               .fetchone()), (1, decision["draft_hash"], selection.PRIMARY))

    def test_restart_checks_digest_and_keeps_strict_review_when_switching_modes(self):
        db = self.run_queue("approved", [1, 0])
        digest = selection.digest(draft(SCORES[0]))
        self.assertEqual(quota.send_review(db, "123", digest, False), (None, True))
        self.assertEqual(quota.send_review(db, "123", "different", True)[0], "quota_score_identity_mismatch")
        db.execute("UPDATE public_quota_candidates SET score=-3, review_basis='quota_fill'")
        self.assertEqual(quota.send_review(db, "123", digest, True)[0], "below_review_band")
        db.execute("UPDATE public_quota_candidates SET score=NULL")
        self.assertEqual(quota.send_review(db, "123", digest, True)[0], "missing_quota_score")

    def test_final_withhold_blocks_even_after_full_primary_check(self):
        db = self.run_queue("withhold")
        self.final.assert_called_once()
        self.send.assert_not_called()
        self.assertEqual(db.execute("SELECT stage FROM submissions").fetchone()[0], "rejected")

    def test_lost_quota_blocks_send(self):
        db = self.run_queue("approved", [1, 0])
        self.final.assert_not_called()
        self.send.assert_not_called()
        self.assertEqual(db.execute("SELECT stage FROM submissions").fetchone()[0], "ready")


class ContinuousPriorityTests(TestCase):
    def test_candidate_score_is_continuous_and_never_zeroes_old_posts(self):
        import public_rank
        recent = public_rank.priority(age_hours=1, has_source_lead=True, has_reader_hint=True,
                                      context_complete=True, early_growth=.8)
        old = public_rank.priority(age_hours=200, has_source_lead=False, has_reader_hint=False,
                                   context_complete=False, early_growth=0)
        self.assertGreater(recent, old)
        self.assertGreater(old, 0)
        self.assertLessEqual(recent, 1)

    def test_draft_score_uses_source_and_evidence_signals(self):
        import public_rank
        strong = public_rank.draft_priority(60, 2, 2, True, True, True)
        weak = public_rank.draft_priority(-30, 2, 0, False, False, False)
        self.assertGreater(strong, weak)

    def test_nonfinite_inputs_do_not_crash_or_produce_nan(self):
        import math
        import public_rank
        self.assertTrue(math.isfinite(public_rank.priority(
            age_hours=1e300, has_source_lead=False, has_reader_hint=False,
            context_complete=False, early_growth=float("nan"))))
        self.assertTrue(math.isfinite(public_rank.draft_priority(
            float("nan"), 1, 0, False, False, False)))
