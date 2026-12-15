"""Offline selection and draft comparison with synthetic claims and stubbed X scores."""

import json
import sqlite3
from datetime import UTC, datetime
from unittest import TestCase
from unittest.mock import Mock, patch

import claim_focus
import compete
import public_quota as quota
import quota_rank
import rising_posts
from data_models import Post, PostWithContext, ProposedMisleadingNote
from draft import Draft
from note_writer import write_note

CASES = {
    "roster": "Vaya nivel, el equipo de tres campeones perdió otra vez.",
    "eligibility": "Students get free services. Is that fair?\n• Rail pass\n• Tuition",
    "language": "Tenemos miles de palabras pero no hay una para ‘dawn’.",
}
NOW = 1700000000

SPECIFIC = {
    "roster": "Team ABC lost against the visitors with five champions. What a game!",
    "eligibility": "Recipients of a student grant get free services.\n• City Rail passes\n• Tuition",
    "language": "El francés no tiene palabra para «madrugada».",
}


def item(pid, text, hours=3):
    return PostWithContext(post=Post(post_id=pid, text=text, author_id="a", media=[],
                                     created_at=datetime.fromtimestamp(NOW - 3600 * hours, UTC)))


def scored(score, wording):
    note = ProposedMisleadingNote(post_id="1", note_text=wording + " https://agency.example/rule",
                                  misleading_tags=["factual_error"])
    return Draft("positive" if score > 0 else "nonpositive", note, score)


class ClaimTests(TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        compete.initialize(self.db)
        compete.save(self.db, "public_max_post_age_hours", 48)
        self.enterContext(patch.object(quota_rank, "record"))
        self.enterContext(patch.object(quota, "record"))

    def test_mixed_claims_and_controls(self):
        for kind, text in CASES.items():
            self.assertEqual(claim_focus.detect(text), kind)
        for text in ("Such a great team, 4 goals!", "No words for that!", "So unfair!",
                     "Nobody gets a free lunch.", "Top 4 cities\n• A\n• B", "No hay nada mejor.",
                     "We have a translation for this term.", "https://example.org/team/4"):
            self.assertIsNone(claim_focus.detect(text))

    def test_priority_requires_a_target_scope_freshness_and_full_context(self):
        for kind, text in SPECIFIC.items():
            p = item(kind, text)
            result = quota_rank.high_priority(p, NOW)
            self.assertEqual(result["kind"], kind)
            self.assertGreater(result["score"], quota_rank.local_precheck(p, NOW+3600)["score"])
            self.assertIsNone(quota_rank.high_priority(item(kind, text, 24), NOW))
            self.assertIsNone(quota_rank.high_priority(item(kind, text, -1), NOW))
            p.post.attachment_count = 1
            self.assertIsNone(quota_rank.high_priority(p, NOW))
        for text in [*CASES.values(), "Team champions! https://example.org/ABC",
                     "The team has two champions against us. https://example.org/ABC",
                     "Spanish has no word for this."]:
            self.assertIsNone(quota_rank.high_priority(item("1", text), NOW))

    def test_three_checks_reach_workers_in_a_busy_feed_even_with_a_cached_zero(self):
        posts = [item(str(i), "A very popular report.", .1) for i in range(65)]
        posts.extend(item(k, v, 11.9) for k, v in SPECIFIC.items())
        fast = rising_posts.Pace("rising", 50000, 1, 50000, .9)
        pace = {p.post.post_id: rising_posts.Pace("unknown", 0, 0) if p.post.post_id in SPECIFIC else fast
                for p in posts}
        fresh = quota.early_arrivals(self.db, posts, pace, NOW, 172800)
        self.assertEqual([p.post.post_id for p in fresh], [*SPECIFIC, "0"])
        zero = {"issue": 0, "evidence": 0, "clarity": 0, "direct": False}
        self.db.execute("INSERT INTO quota_record_probe VALUES(?,?,?)", ("roster", NOW-60, json.dumps(zero)))

        def probe(batch, model):
            return {p.post.post_id: zero if p.post.post_id in SPECIFIC else
                    {"issue": 1, "evidence": 1, "clarity": 1, "direct": True} for p in batch}

        with patch.object(quota, "classify", side_effect=lambda batch, model: [0] * len(batch)), \
                patch.object(quota_rank, "probe", side_effect=probe):
            for delay in (0, 10):
                result = quota.candidates(self.db, posts, "model", NOW+delay, None, wide=True,
                                          pace=pace, public_multi_agent=True, early=True)
                ids = [p.post.post_id for p in result]
                if delay:
                    self.assertTrue(set(SPECIFIC).isdisjoint(ids))
                else:
                    self.assertCountEqual(ids[:3], SPECIFIC)
        self.assertEqual(self.db.execute("SELECT COUNT(*) FROM quota_focus_checks").fetchone()[0], 3)

    def test_missing_and_negative_prechecks_get_one_retry_before_high_traffic_posts(self):
        posts = [item(str(i), "Report", .1) for i in range(8)]
        posts.extend(item(k, v, 11) for k, v in SPECIFIC.items())
        pace = dict.fromkeys((p.post.post_id for p in posts), rising_posts.Pace("rising", 50000, 1))
        for p in posts:
            pid = p.post.post_id
            score = {"roster": None, "language": .3, "eligibility": -2.2}.get(pid, 2.5)
            self.db.execute("""INSERT INTO public_quota_candidates(post,level,attempts,outcome,score)
                               VALUES(?,?,1,?,?)""", (pid, 1 if pid in SPECIFIC else 3,
                                                       "unverified" if score is None else "nonpositive", score))
        results = quota.expanded_candidates(self.db, posts, pace, NOW, 172800)
        self.assertEqual({p.post.post_id for p in results[:3]}, set(SPECIFIC))
        self.assertEqual(dict(self.db.execute("SELECT post,prior_score FROM public_expanded_research"))["eligibility"], -2.2)
        self.assertFalse(quota.expanded_candidates(self.db, posts[-3:], pace, NOW, 172800))

    def test_list_checks_are_bounded_and_unselected_details_do_not_reach_composer(self):
        text = CASES["eligibility"] + "\n• Food\n• Lodging"
        self.assertEqual(len(claim_focus.list_checks(text)), 3)
        self.assertEqual(claim_focus.list_checks(CASES["roster"]), {})
        research = {"item_1": "An award is required.", "item_2": "Unrelated detail", "item_3": "unknown",
                    "decision": "WRITE NOTE", "post_claim": "Students get a pass.", "material_difference": "Award",
                    "sources": [{"url": "https://agency.example/pass", "support": "Award required."}]}
        with patch.object(write_note, "get_grok_search_json_response",
                          side_effect=[research, {"decision": "NO NOTE NEEDED"}]) as model:
            write_note.draft_from_sources(text, (), original_text=text)
        first, second = model.call_args_list
        self.assertEqual(first.args[1]["required"][:3], ["item_1", "item_2", "item_3"])
        self.assertIn("Lodging", first.args[0])
        self.assertNotIn("Unrelated detail", second.args[0])
        self.assertNotIn("item_1", write_note.SOURCE_RECORD_SCHEMA["properties"])

    def test_checkable_floor_is_only_a_search_request(self):
        posts = [item(str(i), t) for i, t in enumerate([*CASES.values(), "LOL"])]
        with patch.object(quota, "get_grok_search_json_response", return_value=dict.fromkeys("0123", "skip")):
            self.assertEqual(quota.classify(posts, "model"), [1, 1, 1, 0])
        with patch.object(quota_rank, "probe", return_value={
            str(i): {"issue": 0, "evidence": 0, "clarity": 0} for i in range(4)
        }):
            result = quota_rank.shortlist(self.db, {p.post.post_id: p for p in posts}, {},
                                          dict.fromkeys("0123", rising_posts.Pace("unknown", 0, 0)),
                                          NOW, 172800, None, None)
        self.assertFalse(result)

    def test_crowded_pool_preserves_age_slots_and_three_distinct_checks(self):
        posts = [item(str(i), "A verified record.") for i in range(30)]
        posts.extend([item("old", "Record", 40), item("mid", "Record", 30)])
        posts.extend(item(k, v) for k, v in CASES.items())
        visible = {p.post.post_id: p for p in posts}
        rows = [{"post": pid} for pid in visible]
        sample = quota_rank._research_sample(rows, visible, NOW, 172800)
        self.assertEqual(len(sample), 20)
        self.assertTrue({"mid", "old", *CASES} <= {r["post"] for r in sample})
        pace = dict.fromkeys(visible, rising_posts.Pace("unknown", 0, 0))
        self.assertEqual(quota.early_arrivals(self.db, posts, pace, NOW, 172800),
                         [*posts[:3], visible["roster"]])

    def test_fresh_multi_agent_gets_one_independent_search_without_forging_evidence(self):
        posts = [item(k, t) for k, t in CASES.items()]
        posts.extend([item("old", CASES["roster"], 27), item("repeat", CASES["language"]),
                      item("joke", "LOL"), item("incomplete", CASES["roster"])])
        posts[-1].post.attachment_count = 1
        pace = {p.post.post_id: rising_posts.Pace("unknown", 0, 0) for p in posts}
        ratings = {pid: {"issue": 0, "evidence": 0, "clarity": 0} for pid in pace}
        ratings["repeat"] = {"issue": 1, "evidence": 1, "clarity": 1}
        with patch.object(quota, "classify", return_value=[0] * len(posts)), \
                patch.object(quota_rank, "probe", return_value=ratings):
            for delay, expected in [(0, {"repeat", *CASES}), (10, {"repeat"})]:
                picks = quota.candidates(self.db, posts, "model", NOW+delay, None, wide=True,
                                         pace=pace, public_multi_agent=True, early=True)
                self.assertEqual({p.post.post_id for p in picks}, expected)
        self.assertEqual(self.db.execute(
            "SELECT json_extract(ratings, '$.evidence') FROM quota_record_probe WHERE post='roster'"
        ).fetchone()[0], 0)

    def test_untrusted_lead_only_reaches_first_researcher(self):
        post = item("1", CASES["language"])
        url = "https://example.org/lexicon"
        rating = quota_rank.probe_signals({"issue": 2, "evidence": 2, "clarity": 2,
                                           "record_url": url, "difference": "A documented equivalent."})
        with patch.object(quota_rank, "probe", return_value={"1": rating}):
            [selected] = quota_rank.shortlist(self.db, {"1": post}, {}, {"1": rising_posts.Pace("unknown", 0, 0)},
                                              NOW, 172800, "model", None)
        self.assertEqual(selected.probe_record_url, url)
        self.assertEqual(post.model_dump(), selected.model_dump())
        assess = Mock(side_effect=[Draft("NOT ENOUGH EVIDENCE"), Draft("NO NOTE NEEDED")])
        result, route = quota._study_claimed(selected, None, quota.research_policy("", wide=True, expand=True),
                                            assess, (), None, wide=True)
        self.assertIn(url, assess.call_args_list[0].args[2])
        self.assertNotIn(url, assess.call_args_list[1].args[2])
        self.assertEqual(result.outcome, "NO NOTE NEEDED")
        self.assertIsNone(route)

    def test_high_score_cannot_override_missing_source_check(self):
        assess = Mock(side_effect=[scored(1.4, "First."), scored(.8, "Other record.")])
        with patch.object(quota, "verify_positive", side_effect=[None, "gateway_pages"]):
            chosen, route = quota._study_claimed(item("1", CASES["roster"]), None,
                                                quota.research_policy("", wide=True, expand=True),
                                                assess, (), None, wide=True)
        self.assertEqual(chosen.score, .8)
        self.assertEqual(route, "gateway_pages")
        self.assertEqual(len(assess.call_args.kwargs["previously_scored_hashes"]), 1)

    def test_failed_evidence_goes_to_repair_without_counting_as_a_score(self):
        previous = "The previous wording made an overbroad claim."
        assess = Mock(side_effect=[Draft("DRAFT FAILED EVIDENCE CHECK", failed_evidence=previous),
                                   scored(.9, "A travel pass requires an award.")])
        with patch.object(quota, "verify_positive", return_value="gateway_pages"):
            chosen, _ = quota._study_claimed(item("1", CASES["eligibility"]), None,
                                            quota.research_policy("", wide=True, expand=True),
                                            assess, (), None, wide=True)
        self.assertEqual(assess.call_args.kwargs["failed_evidence"], previous)
        self.assertIn("Never use the prior draft as evidence", assess.call_args.args[2])
        self.assertEqual(chosen.score, .9)

    def test_compare_distinct_prechecks_and_verify_winner(self):
        post = item("1", CASES["eligibility"])
        policy = quota.research_policy("", wide=True, expand=True)
        for first, second, best in [(.1, .9, .9), (.3, -.4, .3), (1.2, .4, 1.2)]:
            assess = Mock(side_effect=[scored(first, "An award is required."), scored(second, "A pass requires proof.")])
            with patch.object(quota, "verify_positive", return_value="gateway_pages") as verify:
                chosen, route = quota._study_claimed(post, None, policy, assess, (), None, wide=True, expand=True)
            self.assertEqual(chosen.score, best)
            self.assertEqual(route, "gateway_pages")
            self.assertEqual(verify.call_args.args[1], chosen.note)
            self.assertEqual(assess.call_count, 2 if first < quota.REVISION_TARGET else 1)
            if assess.call_count == 2:
                self.assertTrue(assess.call_args.kwargs["require_changed_text"])
                self.assertIn("eligibility rule", assess.call_args.kwargs["revision_hint"])

    def test_positive_comparison_honors_abstention(self):
        assess = Mock(side_effect=[scored(.2, "An award is required."), Draft("NO NOTE NEEDED")])
        chosen, route = quota._study_claimed(item("1", CASES["eligibility"]), None,
                                            quota.research_policy("", wide=True, expand=True),
                                            assess, (), None, wide=True)
        self.assertEqual(chosen.outcome, "NO NOTE NEEDED")
        self.assertIsNone(route)
