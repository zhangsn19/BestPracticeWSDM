"""Offline selection and draft comparison with synthetic claims and stubbed X scores."""

import sqlite3
from datetime import UTC, datetime
from unittest import TestCase
from unittest.mock import Mock, patch

import compete
import post_prior
import public_quota as quota
import quota_rank
import rising_posts
from data_models import Post, PostWithContext, ProposedMisleadingNote
from draft import Draft

NOW = 1700000000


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

    def test_archive_features_use_structure_not_entities_or_bullet_style(self):
        def estimate(text):
            return post_prior.estimate(text, post_prior.load())

        self.assertEqual(estimate("Town ABC reported 40 cases."), estimate("Town XYZ reported 83 cases."))
        self.assertEqual(estimate("No term for ‘word’"), estimate("No term for “word”"))
        self.assertEqual(estimate("A record https://example.org/1"), estimate("A record https://other.org/42"))
        self.assertEqual(estimate(""), post_prior.load()["baseline"])
        self.assertEqual(post_prior.estimate("Another original", {"active": False, "baseline": .1}), .1)
        self.assertNotIn("text", post_prior.load())

    def test_no_keyword_floor_or_reserved_position(self):
        posts = [item(str(i), text) for i, text in enumerate([
            "Team ABC lost against five champions.",
            "Recipients of a grant get free things.\n• City Rail\n• Tuition",
            "French has no word for ‘dawn’.",
            "A survey reported 12 responses.",
        ])]
        with patch.object(quota, "get_grok_search_json_response", return_value=dict.fromkeys("0123", "skip")):
            self.assertEqual(quota.classify(posts, "mock"), [0] * len(posts))
        ahead = [item(str(i), "Other arrivals.", .1) for i in range(4, 34)]
        visible = {p.post.post_id: p for p in [*ahead, *posts]}
        pace = dict.fromkeys(visible, rising_posts.Pace("unknown", 0, 0))
        self.assertEqual(quota.early_arrivals(self.db, list(visible.values()), pace, NOW, 172800), ahead[:4])
        rows = [{"post": pid} for pid in visible]
        self.assertEqual(quota_rank._research_sample(rows, visible, NOW, 172800), rows[:20])

    def test_expanded_research_scales_but_keeps_a_hard_concurrency_ceiling(self):
        posts = [item(str(i), "Local budget announcement") for i in range(60)]
        pace = {p.post.post_id: rising_posts.Pace("unknown", 0, 0) for p in posts}
        for width, expected in ((10, 30), (16, 48), (50, 48)):
            with patch.object(quota, "classify", side_effect=lambda batch, model: [1]*len(batch)), \
                    patch.object(quota_rank, "probe_batch", return_value={}):
                result = quota.candidates(self.db, posts, "mock", NOW, None, wide=True, pace=pace,
                                          public_multi_agent=True, early=True, research_width=width)
            self.assertEqual(len(result), expected)
            self.assertEqual(len({p.post.post_id for p in result}), expected)

    def test_evidence_reorders_any_topic_without_removing_weaker_candidates(self):
        texts = ["Team ABC lost against five champions.",
                 "Recipients of a grant get free things.\n• City Rail\n• Tuition",
                 "English has no word for ‘dawn’.", "A bridge closed for three days."]
        posts = [item(str(i), t) for i, t in enumerate(texts)]
        pace = {p.post.post_id: rising_posts.Pace("unknown", 0, 0) for p in posts}
        for strong in pace:
            self.db.execute("CREATE TABLE IF NOT EXISTS quota_record_probe(post TEXT PRIMARY KEY, checked REAL, ratings TEXT)")
            self.db.execute("DELETE FROM quota_record_probe")
            ratings = {pid: {"evidence": int(pid == strong), "issue": 1, "clarity": 1,
                             "direct": pid == strong} for pid in pace}
            with patch.object(quota, "classify", return_value=[1] * len(posts)), \
                    patch.object(quota_rank, "probe", return_value=ratings):
                result = quota.candidates(self.db, posts, "mock", NOW, None, wide=True, pace=pace,
                                          public_multi_agent=True, early=True)
            self.assertEqual(result[0].post.post_id, strong)
            self.assertCountEqual([p.post.post_id for p in result], pace)

    def test_soft_ranking_is_monotone_and_keeps_zeroes_across_cache_hits(self):
        posts = [item(str(i), "A public notice was issued.") for i in range(5)]
        pace = {p.post.post_id: rising_posts.Pace("unknown", 0, 0) for p in posts}
        ratings = {pid: {"issue": int(pid)/4, "evidence": int(pid)/4, "clarity": int(pid)/4}
                   for pid in pace}
        with patch.object(quota, "classify", return_value=[0] * len(posts)), \
                patch.object(quota_rank, "probe", return_value=ratings) as probe:
            for delta in (0, 5):
                result = quota.candidates(self.db, posts, "mock", NOW+delta, None, wide=True, pace=pace,
                                          public_multi_agent=True, early=True)
                self.assertEqual(result, posts[::-1])
            self.assertEqual(probe.call_count, 2)
        self.assertGreater(quota_rank.research_weight(0, 0, 0), 0)
        self.assertAlmostEqual(quota_rank.age_prior(12*3600, [.2, .6, .3, .1]), .4)

    def test_soft_ranking_never_reopens_confirmed_or_explicit_abstentions(self):
        posts = [item(str(i), "A public notice was issued.") for i in range(3)]
        self.db.execute("INSERT INTO submissions(mode,post,stage) VALUES('public','0','confirmed')")
        self.db.execute("INSERT INTO public_quota_candidates(post,level,outcome,attempts) VALUES('1',1,'NO NOTE NEEDED',1)")
        pace = {p.post.post_id: rising_posts.Pace("unknown", 0, 0) for p in posts}
        with patch.object(quota, "classify", return_value=[0]), patch.object(quota_rank, "probe", return_value={}):
            result = quota.candidates(self.db, posts, "mock", NOW, None, wide=True, pace=pace,
                                      public_multi_agent=True, early=True)
            self.assertEqual(result, [posts[2]])

    def test_history_is_bounded_and_does_not_replace_source_quality(self):
        pace = rising_posts.Pace("unknown", 0, 0)
        fit = quota_rank.post_cohorts.monthly_fit()
        p = item("1", "The facility registered 32 visits.")
        with patch.object(post_prior, "estimate", return_value=.999):
            weak = quota_rank.score(p, pace, NOW, 172800, fit, .5, .5, .5)
        with patch.object(post_prior, "estimate", return_value=.001):
            strong = quota_rank.score(p, pace, NOW, 172800, fit, 1, 1, 1, direct=True)
        self.assertLess(weak["history_points"], 1)
        self.assertGreater(strong["score"], weak["score"])

    def test_each_claim_must_have_its_own_discrepancy_and_evidence(self):
        first = {"claim": "The road closed", "issue": 0, "evidence": 2, "clarity": 2,
                 "difference": "", "record_url": "https://city.example/traffic"}
        second = {"claim": "The fare doubled", "issue": 2, "evidence": 0, "clarity": 2,
                  "difference": "The fare may have changed", "record_url": ""}
        third = {"claim": "The bridge opened", "issue": 1, "evidence": 2, "clarity": 1,
                 "difference": "Opening postponed", "record_url": "https://city.example/bridge"}
        for rows in ([], [first, second], [second, first]):
            result = quota_rank.strongest_claim(rows)
            self.assertFalse(result["issue"] and result["evidence"])
            self.assertFalse(result["direct"])
        with patch.object(quota_rank, "get_grok_search_json_response",
                          return_value={"0": [first, second, third], "1": []}):
            results = quota_rank.probe([item("x", "Several announcements"), item("y", "Opinion")], "model")
        self.assertEqual(results["x"], quota_rank.probe_signals(third))
        self.assertEqual(results["y"]["issue"], 0)

    def test_local_priority_never_depends_on_a_known_post_id(self):
        text = "Travel costs fell by half according to a public bulletin."
        pace = rising_posts.Pace("unknown", 0, 0)
        fit = quota_rank.post_cohorts.monthly_fit()
        rows = [quota_rank.score(item(pid, text), pace, NOW, 172800, fit, 1, 1, 1, True)
                for pid in ("one", "two")]
        self.assertEqual(rows[0]["score"], rows[1]["score"])
        self.assertEqual(rows[0]["history_points"], rows[1]["history_points"])

    def test_missing_evaluation_does_not_automatically_lose_a_retry(self):
        posts = [item(str(i), "The facility closed on Tuesday.") for i in range(5)]
        pace = {p.post.post_id: rising_posts.Pace("unknown", 0, 0) for p in posts}
        self.db.executemany("""INSERT INTO public_quota_candidates(post,level,attempts,outcome,score)
                               VALUES(?,1,1,'unverified',?)""",
                            [(pid, None if pid == "0" else -1) for pid in pace])
        first = quota.expanded_candidates(self.db, posts, pace, NOW, 172800)
        self.assertIn(posts[0], first)
        self.assertTrue({p.post.post_id for p in first}.isdisjoint(
            p.post.post_id for p in quota.expanded_candidates(self.db, posts, pace, NOW, 172800)))

    def sourced(self):
        return item("1", "The site closed last week.").model_copy(
            update={"probe_record_url": "https://agency.example/record"})

    def test_untrusted_lead_only_reaches_first_researcher(self):
        post = item("1", "The facility closed in May.")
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

    def test_expanded_gap_gets_one_narrow_proposal_but_no_unverified_send(self):
        assess = Mock(side_effect=[Draft("NOT ENOUGH EVIDENCE"), scored(1.8, "A narrow correction.")])
        with patch.object(quota, "verify_positive", return_value=None) as verify:
            result, route = quota._study_claimed(self.sourced(), None,
                quota.research_policy("", wide=True, expand=True), assess, (), None,
                wide=True, expand=True, rank_pairs=True)
        self.assertEqual(assess.call_count, 2)
        retry = quota.rsi.ResearchStrategy.decode(assess.call_args.args[2])
        self.assertTrue(retry.separate_research)
        self.assertTrue(retry.open_citations)
        self.assertTrue(verify.call_args.kwargs["final"])
        self.assertIsNone(route)
        self.assertEqual(result.outcome, "unverified")

    def test_high_score_cannot_override_missing_source_check(self):
        assess = Mock(side_effect=[scored(1.4, "First."), scored(.8, "Other record.")])
        with patch.object(quota, "verify_positive", side_effect=[None, "gateway_pages"]):
            chosen, route = quota._study_claimed(self.sourced(), None,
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
            chosen, _ = quota._study_claimed(self.sourced(), None,
                                            quota.research_policy("", wide=True, expand=True),
                                            assess, (), None, wide=True)
        self.assertEqual(assess.call_args.kwargs["failed_evidence"], previous)
        self.assertIn("Never use the prior draft as evidence", assess.call_args.args[2])
        self.assertEqual(chosen.score, .9)

    def test_compare_distinct_prechecks_and_verify_winner(self):
        post = self.sourced()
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
                self.assertIn("decisive value", assess.call_args.kwargs["revision_hint"])

    def test_positive_comparison_honors_abstention(self):
        assess = Mock(side_effect=[scored(.2, "An award is required."), Draft("NO NOTE NEEDED")])
        chosen, route = quota._study_claimed(self.sourced(), None,
                                            quota.research_policy("", wide=True, expand=True),
                                            assess, (), None, wide=True)
        self.assertEqual(chosen.outcome, "NO NOTE NEEDED")
        self.assertIsNone(route)
