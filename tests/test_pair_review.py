import json
import math
import time
from concurrent.futures import Future
from datetime import UTC, datetime
from unittest import TestCase
from unittest.mock import Mock, patch

import public_quota as quota
import quota_selection as selection
import rising_posts
from data_models import Post, PostWithContext, ProposedMisleadingNote
from draft import Draft, QuotaReview
from note_writer import pair_review as pairs
from replay_pair_review import resolved


def post(pid="123", age=100):
    return PostWithContext(post=Post(post_id=pid, text="Every resident qualifies.", author_id="a",
        media=[], created_at=datetime.fromtimestamp(time.time()-age, UTC)))


def proposal(pid="123", precheck=.1, text="A permit is required."):
    note = ProposedMisleadingNote(post_id=pid, note_text=text + " https://example.org/rules",
                                  misleading_tags=["factual_error"])
    return Draft("positive" if precheck > 0 else "nonpositive", note, precheck)


REPORT = dict(premise="eligibility", reader_change="permit", objection="hidden objection",
              risk="none", necessity=4, support=4, scope=4, clarity=4)
COMPARISON = dict(original_span="Every resident qualifies", claim_as_read="residence suffices",
                 note_span="permit",
                 compatible_scenario="", missing_fact="", finding="necessary_condition",
                 explanation="The official rule also requires a permit.")
CHALLENGE = dict(whole_note="fair", comparisons=[COMPARISON])


def verified(*args, audit, final, **kwargs):
    assert final
    audit.update(claim_verdict="supported", claim_review={"subject_match": "established",
                 "claims": [{"wording": "A permit is required.",
                             "evidence": [{"excerpt": "A valid permit is mandatory."}]}]}, relation="direct_evidence")
    return "gateway_pages"


class PairReviewTests(TestCase):
    def test_verified_low_positive_without_lead_gets_one_evidence_checked_comparison(self):
        policy = quota.rsi.ResearchStrategy("base", separate_research=True).encode()
        original = proposal(precheck=.2)
        revision = proposal(precheck=1.4, text="The rule requires a permit.")
        for grade, expected in ((95, revision), (80, original), (None, original)):
            assess = Mock(side_effect=[original, revision])
            with patch.object(quota, "verify_positive", side_effect=verified) as verify, patch.object(
                    pairs, "grade", side_effect=[90, grade]):
                draft, route = quota._study_claimed(post(), None, policy, assess, (), None,
                                                    wide=True, rank_pairs=True)
            self.assertEqual(draft.note, expected.note)
            self.assertEqual(route, "gateway_pages")
            self.assertEqual(verify.call_count, 2)
            self.assertEqual(assess.call_args.kwargs["previously_scored_hashes"], (selection.digest(original),))
            self.assertIn("speculation", assess.call_args.kwargs["revision_hint"])

    def test_strong_precheck_does_not_spend_extra_research(self):
        policy = quota.rsi.ResearchStrategy("base", separate_research=True).encode()
        assess = Mock(return_value=proposal(precheck=1))
        with patch.object(quota, "verify_positive", side_effect=verified), patch.object(
                pairs, "grade", return_value=85):
            quota._study_claimed(post(), None, policy, assess, (), None, wide=True, rank_pairs=True)
        self.assertEqual(assess.call_count, 1)

    def test_blind_check_has_no_access_to_draft_or_scores_and_requires_verbatim_evidence(self):
        plan = dict(span="Every resident qualifies", question="Is residence sufficient?",
                    required_record="Admission requirements")
        proof = dict(source="https://example.org/rules", location="passage 2",
                     excerpt="Admission is limited to permit holders.")
        claims = [dict(wording="SECRET DRAFT", evidence=[proof])]
        answer = dict(answer="No", quote="limited to permit holders", finding="missing_condition")
        for change in ({}, {"quote": "Invented"}, {"finding": "consistent"}, {"finding": "insufficient"}):
            with patch.object(pairs.blind_check, "get_grok_search_json_response",
                              side_effect=[plan, dict(answer, **change)]) as ask:
                audit = {}
                self.assertEqual(pairs.blind_check.check(post().post.text, [plan["span"]], claims,
                                                       None, audit), not change)
                self.assertNotIn(proof["excerpt"], ask.call_args_list[0].args[0])
                self.assertIn(proof["excerpt"], ask.call_args_list[1].args[0])
                for call in ask.call_args_list:
                    self.assertNotIn("SECRET DRAFT", call.args[0])
                    self.assertFalse(call.kwargs["search"])
        with patch.object(pairs.blind_check, "get_grok_search_json_response", return_value=plan):
            for target in ("resident", "invented"):
                with self.assertRaises(ValueError):
                    pairs.blind_check.question(post().post.text, [target], None)

    def test_mixed_claim_must_pass_independent_check_even_at_full_score(self):
        mixed = dict(CHALLENGE, comparisons=[dict(COMPARISON, finding="compatible"), COMPARISON])
        for outcome in (False, True):
            with patch.object(pairs, "get_grok_search_json_response", side_effect=[REPORT, mixed]), patch.object(
                    pairs.blind_check, "check", return_value=outcome) as verify:
                audit = {}
                verified(audit=audit, final=True)
                self.assertEqual(pairs.grade(post(), proposal().note, audit, None), 100 if outcome else None)
                self.assertEqual(verify.call_args.args[1], [COMPARISON["original_span"]])

    def test_vetoes_and_invalid_output_do_not_pass(self):
        self.assertEqual(pairs.score(REPORT), (100, True))
        for risk in pairs.RISKS[1:]:
            self.assertFalse(pairs.score(dict(REPORT, risk=risk))[1])
        for key in ("support", "necessity", "scope"):
            self.assertFalse(pairs.score(dict(REPORT, **{key: 2.9}))[1])
        for number in (True, math.nan, math.inf, -1, 5, "4"):
            with self.assertRaises(ValueError):
                pairs.score(dict(REPORT, scope=number))

    def test_anchor_tolerates_line_wraps_but_preserves_qualifiers(self):
        self.assertTrue(pairs.decisive(CHALLENGE, "Every  resident\nqualifies.", "A permit is required."))
        self.assertFalse(pairs.decisive(CHALLENGE, "Every eligible resident qualifies.", "A permit is required."))
        self.assertFalse(pairs.anchored("1,000", "1000"))
        self.assertFalse(pairs.anchored(" ", "Any statement"))

    def test_counterexample_can_veto_a_perfect_score(self):
        for changes in ({"finding": "compatible"}, {"compatible_scenario": "Only a subset applies."},
                        {"missing_fact": "Number actually affected."}, {"original_span": "Invented claim"}):
            with patch.object(pairs, "get_grok_search_json_response",
                              side_effect=[REPORT, dict(CHALLENGE, comparisons=[dict(COMPARISON, **changes)]),
                                           {"finding": "compatible"}]) as ask:
                draft, route = selection.choose(post(), None, [(proposal(), "base")], (), None,
                                                verified, wide=True, rank_pairs=True)
                self.assertIsNone(route)
                self.assertEqual(draft.outcome, "pair_withheld")
                self.assertNotIn(REPORT["objection"], ask.call_args.args[0])
                self.assertFalse(ask.call_args.kwargs["search"])

    def test_implicit_eligibility_requires_exact_anchor_and_costs_priority(self):
        challenge = dict(CHALLENGE, comparisons=[dict(COMPARISON, finding="compatible")])
        appeal = dict(framing="Every resident", specific_claim="qualifies", condition_in_note="permit",
                      claim_type="sufficiency", required_condition_excerpt="A valid permit is mandatory.",
                      counterexample="Residents without permits are excluded.", reason="Explicit in rules.",
                      finding="misleading_sufficiency")
        for change, accepted in (({}, True), ({"framing": "Invented"}, False), ({"counterexample": ""}, False),
                                 ({"finding": "unresolved"}, False)):
            with patch.object(pairs.blind_check, "check", return_value=True), patch.object(
                    pairs, "get_grok_search_json_response",
                              side_effect=[REPORT, challenge, dict(appeal, **change)]):
                draft, route = selection.choose(post(), None, [(proposal(), "base")], (), None,
                                                verified, wide=True, rank_pairs=True)
                self.assertEqual(bool(route), accepted)
                if accepted:
                    self.assertEqual(draft.quota_review.quality, 90)

    def test_conflicting_review_needs_proof_of_sufficiency(self):
        claim = dict(COMPARISON, finding="contradiction", compatible_scenario="Resident has a permit",
                     missing_fact="Whether a permit was issued.")
        challenge = dict(CHALLENGE, comparisons=[claim, COMPARISON])
        reader = dict(framing="Every resident", specific_claim="qualifies", condition_in_note="permit",
                      claim_type="sufficiency", required_condition_excerpt="A valid permit is mandatory.",
                      counterexample="A resident without a permit fails.", reason="Mandatory rule.",
                      finding="misleading_sufficiency")
        for change in ({}, {"claim_type": "prevalence"}, {"claim_type": "possibility"},
                       {"required_condition_excerpt": "A permit is recommended."}, {"finding": "unresolved"}):
            with self.subTest(change=change), patch.object(pairs.blind_check, "check", return_value=True), patch.object(
                    pairs, "get_grok_search_json_response",
                    side_effect=[REPORT, challenge, dict(reader, **change)]) as ask:
                audit = {}
                verified(audit=audit, final=True)
                result = pairs.grade(post(), proposal().note, audit, None)
                self.assertEqual(result, None if change else 90)
                self.assertNotIn(claim["compatible_scenario"], ask.call_args.args[0])
        for change in ({"finding": "unresolved"}, {"original_span": "wrong"}, {"note_span": "wrong"}):
            self.assertFalse(pairs.needs_condition_review(dict(CHALLENGE, comparisons=[dict(claim, **change)]),
                                                        post().post.text, proposal().note.note_text))

    def test_no_lead_unreadable_record_gets_one_independent_attempt(self):
        first = proposal(text="Six plants closed in May.")
        second = proposal(text="The dated register shows one plant still operating in May.")
        policy = quota.rsi.ResearchStrategy("base", separate_research=True).encode()
        for failure, replacement, attempts, accepted in (
                ("unresolved", second, 2, True), ("unresolved", first, 2, False),
                ("silence_only", second, 1, False), ("background_only", second, 1, False)):
            def verify(post, note, hosts, *, audit, final):
                if note == first.note:
                    audit.update(relation=failure, all_citations_checked=True, target_claim="Every resident")
                    return None
                return verified(audit=audit, final=final)
            assess = Mock(side_effect=[first, replacement])
            with patch.object(quota.blind_check, "question", return_value={"question": "Check opening date"}) as plan, patch.object(
                    quota, "verify_positive", side_effect=verify) as check, patch.object(
                    pairs, "grade", return_value=85) as grade:
                result, route = quota._study_claimed(post(), None, policy, assess, (), None,
                                                      wide=True, rank_pairs=True)
                self.assertEqual(assess.call_count, attempts)
                self.assertEqual(bool(route), accepted)
                self.assertEqual(check.call_count, 1 + int(accepted))
                self.assertEqual(grade.call_count, int(accepted))
                if accepted:
                    self.assertEqual(result.note, second.note)
                    self.assertIn("Check opening date", assess.call_args.args[2])
                    plan.assert_called_once_with(post().post.text, ["Every resident"], None)
                    self.assertEqual(assess.call_args.kwargs["prior_urls"], ("https://example.org/rules",))
                    self.assertNotIn(first.note.note_text, assess.call_args.args[2])
        self.assertEqual(selection.source_gap({"citation_capture": {"page": "unreadable"}}),
                         "unreadable_citation")
        self.assertEqual(selection.source_gap({"all_citations_checked": False}), "incomplete_citation_check")
        self.assertIsNone(selection.source_gap({"claim_review": {"verdict": "unsupported"},
                                                "all_citations_checked": False}))

    def test_compatible_detail_does_not_hide_a_decisive_correction(self):
        mixed = dict(CHALLENGE, comparisons=[dict(COMPARISON, finding="compatible"), COMPARISON])
        self.assertTrue(pairs.decisive(mixed, post().post.text, proposal().note.note_text))
        self.assertFalse(pairs.decisive(dict(mixed, whole_note="misleading"), post().post.text, "permit"))
        self.assertFalse(pairs.decisive(mixed, post().post.text, "other text"))

    def test_fails_closed_on_unavailable_evidence_or_model(self):
        for verify in (verified, Mock(return_value="gateway_pages")):
            with patch.object(pairs, "get_grok_search_json_response", side_effect=TimeoutError):
                draft, route = selection.choose(post(), None, [(proposal(), "base")], (), None,
                                                verify, wide=True, rank_pairs=True)
            self.assertEqual((draft.outcome, route), ("error", None))

    def test_mixed_claim_can_get_one_fully_reverified_narrower_draft(self):
        mixed = dict(whole_note="misleading", comparisons=[
            dict(COMPARISON, finding="compatible"), COMPARISON])
        original = proposal(text="A permit is required. Several districts issue permits.")
        narrower = proposal(text="Residents need a permit.")
        policy = quota.rsi.ResearchStrategy("base", separate_research=True).encode()
        for revision in (original, narrower):
            assess = Mock(side_effect=[original, revision])
            with patch.object(quota, "verify_positive", side_effect=verified) as verify, patch.object(
                    pairs, "get_grok_search_json_response", side_effect=[REPORT, mixed, REPORT, CHALLENGE]):
                result, route = quota._study_claimed(post(), None, policy, assess, (), None,
                                                      wide=True, expand=True, rank_pairs=True)
            self.assertEqual(assess.call_count, 2)
            self.assertEqual(assess.call_args.kwargs["previously_scored_hashes"], (selection.digest(original),))
            if revision is original:
                self.assertIsNone(route)
                self.assertEqual(verify.call_count, 1)
            else:
                self.assertEqual((route, result.note), ("gateway_pages", narrower.note))
                self.assertEqual(verify.call_count, 2)

    def test_better_correction_beats_higher_precheck_for_same_original(self):
        first = proposal(precheck=2, text="Applicants need a supporting permit.")
        second = proposal(precheck=.1)
        weaker = dict(REPORT, necessity=3, clarity=3)
        with patch.object(pairs, "get_grok_search_json_response",
                          side_effect=[weaker, CHALLENGE, REPORT, CHALLENGE]):
            draft, route = selection.choose(post(), None, [(first, "a"), (second, "b")], (), None,
                                            verified, wide=True, rank_pairs=True)
        self.assertEqual((draft.score, draft.quota_review.quality, draft.quota_review.policy), (.1, 100, "b"))
        self.assertTrue(selection.eligible(draft, route, wide=True))
        draft.note.note_text += " altered"
        self.assertFalse(selection.eligible(draft, route, wide=True))

    def test_exploration_considers_tail_once_without_duplicate_posts(self):
        pool = [post(str(i), age=40000) for i in range(20)] + [post("new", age=60)]
        pace = {p.post.post_id: rising_posts.Pace("unknown", 0, 0) for p in pool}
        selected = quota.discovery_batch(pool, 16, pace, time.time())
        self.assertEqual(selected[:14], pool[:14])
        self.assertEqual(len({p.post.post_id for p in selected}), 16)
        self.assertIn(pool[-1], selected)

    def test_stream_does_not_wait_for_slow_peer(self):
        slow, fast = Future(), Future()
        draft = proposal("fast")
        draft.quota_review = QuotaReview(selection.digest(draft), draft.score, "review",
                                         "direct_evidence", "positive", "", 90)
        fast.set_result((draft, "review"))
        stream = quota._ready_ranked({slow: (post("slow"), ""), fast: (post("fast"), "")}, None)
        self.assertIs(next(stream), fast)
        self.assertFalse(slow.done())
        slow.set_exception(RuntimeError("provider failure"))
        self.assertEqual(list(stream), [slow])

    def test_weak_fast_worker_cannot_take_last_slot(self):
        jobs = {}
        for pid, raw, quality in (("1", 2, 78), ("2", .01, 95), ("3", .1, 85)):
            job = Future()
            draft = proposal(pid, raw)
            draft.quota_review = QuotaReview(selection.digest(draft), raw, "review", "direct_evidence",
                                             "positive", "", quality)
            job.set_result((draft, "review"))
            jobs[job] = post(pid), ""
        with patch.object(quota, "record") as logged:
            ordered = quota._rank_batch(jobs, "fixture")
        self.assertEqual([jobs[j][0].post.post_id for j in ordered], ["2", "3", "1"])
        self.assertEqual(logged.call_args.kwargs["ranked"][0]["post_id"], "2")
        self.assertNotIn("permit", json.dumps(logged.call_args.kwargs))

    def test_unresolved_receipts_never_become_negative_labels(self):
        data = [dict(id=i, status=s) for i, s in enumerate(("NMR", "unknown", "CRH", "CRNH"))]
        self.assertEqual(set(resolved(data + data)), {"2", "3"})
