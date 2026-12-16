import json
import sqlite3
import time
from datetime import UTC, datetime
from unittest import TestCase
from unittest.mock import patch

import abstention_review
import compete
import quota_rank
from data_models import Post, PostWithContext
from rising_posts import Pace


class SecondPassTests(TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        compete.initialize(self.db)
        self.db.execute("CREATE TABLE quota_record_probe(post TEXT PRIMARY KEY, checked REAL, ratings TEXT)")
        self.now = int(time.time())
        self.visible, self.pace, self.rows, self.stats = {}, {}, {}, {}
        self.log = self.enterContext(patch.object(quota_rank, "record"))
        self.search = self.enterContext(patch.object(abstention_review, "get_grok_search_json_response"))
        self.search.return_value = {"finding": "already_accurate"}
        self.probe = self.enterContext(patch.object(quota_rank, "probe"))
        self.probe.side_effect = lambda batch, model: {
            item.post.post_id: dict(issue=0, evidence=0, clarity=0) for item in batch}

    def add(self, pid, *, level=1, evidence=0, issue=0, state="flat", age=300, cached=True):
        item = PostWithContext(post=Post(post_id=pid, author_id="a", text="The city recorded 512 cases.",
                                         created_at=datetime.fromtimestamp(self.now-age, UTC), media=[]))
        self.visible[pid] = item
        self.pace[pid] = Pace(state, 100 if state == "rising" else 0, 0)
        self.rows[pid] = (level, None, None, 0)
        if cached:
            rating = dict(evidence=evidence, issue=issue, clarity=1)
            self.db.execute("INSERT INTO quota_record_probe VALUES(?,?,?)", (pid, self.now-300, json.dumps(rating)))
        return item

    def run_pass(self, enabled=True):
        return quota_rank.shortlist(self.db, self.visible, self.rows, self.pace, self.now, 86400, "test", None,
                                    public_multi_agent=enabled, second_pass_stats=self.stats)

    def verdicts(self, *, url="https://city.gov/report", first=True, second=True, difference="The total was 152."):
        def check(prompt, schema, *, page_actions, **kwargs):
            if schema == abstention_review.REVIEW:
                if first:
                    page_actions.append(url)
                return dict(finding="material_discrepancy", claim="512 cases", difference=difference,
                            url=url, passage="The total was 152.")
            if second:
                page_actions.append(url)
            return dict(finding="correction_supported", url=url)
        self.search.side_effect = check

    def test_opt_in_only_and_only_after_ordinary_queue_is_empty(self):
        self.add("1")
        self.assertFalse(self.run_pass(enabled=False))
        ordinary = self.add("2", issue=1, evidence=1)
        self.assertEqual(self.run_pass(), [ordinary])
        self.search.assert_not_called()
        self.assertFalse(self.stats)

    def test_extended_review_covers_older_posts_but_still_requires_two_page_opens(self):
        def check(hours):
            return quota_rank.shortlist(self.db, self.visible, self.rows, self.pace, self.now,
                                        hours*3600, "test", None, public_multi_agent=True, second_pass_stats=self.stats)
        self.add("1", age=30*3600)
        self.verdicts()
        self.assertFalse(check(36))
        self.search.assert_not_called()
        self.assertEqual([p.post.post_id for p in check(48)], ["1"])
        self.add("2", age=40*3600, issue=1, evidence=1)
        self.pace["2"] = Pace("rising", 1500, 1)
        self.verdicts(second=False)
        self.assertFalse(check(48))
        self.assertEqual(self.stats["attempted"], 1)
        self.add("3", age=41*3600, cached=False)
        self.pace["3"] = Pace("rising", 2000, 1)
        self.probe.side_effect = TimeoutError()
        self.verdicts()
        self.assertEqual([p.post.post_id for p in check(48)], ["3"])
        self.assertEqual(self.search.call_count, 6)
        self.assertEqual(self.stats["recovered"], 1)

    def test_prior_solo_search_gap_needs_two_independent_source_opens(self):
        self.add("1", level=0, issue=1, evidence=0)
        self.db.execute("CREATE TABLE quota_solo_search(post TEXT PRIMARY KEY, checked REAL)")
        self.db.execute("INSERT INTO quota_solo_search VALUES('1',?)", (self.now-100,))
        self.verdicts(second=False)
        self.assertFalse(self.run_pass())
        self.assertEqual(self.search.call_count, 2)
        self.assertEqual(self.db.execute("SELECT reason FROM quota_second_pass").fetchone(), ("evidence_gap",))
        self.assertFalse(self.run_pass())
        self.assertEqual(self.search.call_count, 2)
        self.add("2", level=0, issue=1, evidence=0)
        self.verdicts()
        self.assertEqual([p.post.post_id for p in self.run_pass()], ["2"])
        self.assertFalse(self.db.execute("SELECT 1 FROM submissions").fetchone())

    def test_verified_lead_is_only_a_hint_and_original_cache_stays_negative(self):
        original = self.add("1")
        self.verdicts()
        result, = self.run_pass()
        self.assertEqual(self.search.call_count, 2)
        self.assertEqual(result.post, original.post)
        self.assertEqual(result.suggested_source_links_with_counts, [{"url": "https://city.gov/report", "count": "0"}])
        self.assertFalse(original.suggested_source_links_with_counts)
        self.assertEqual(self.stats["recovered"], 1)
        self.assertFalse(self.db.execute("SELECT 1 FROM submissions").fetchone())
        self.assertEqual(json.loads(self.db.execute("SELECT ratings FROM quota_record_probe").fetchone()[0])["issue"], 0)
        self.assertFalse(self.run_pass())
        self.assertEqual(self.search.call_count, 2)
        self.probe.assert_not_called()

    def test_neither_unopened_source_nor_blank_discrepancy_nor_self_reference_can_reopen(self):
        for i, bad in enumerate([dict(first=False), dict(second=False), dict(difference=" "),
                                 dict(url="https://x.com/author/status/3"), dict(url="http://city.gov/report")]):
            with self.subTest(bad=bad):
                self.add(str(i))
                self.verdicts(**bad)
                self.assertFalse(self.run_pass())
                self.assertEqual(self.stats["attempted"], 1)
                self.assertEqual(self.stats["recovered"], 0)

    def test_never_touches_prior_drafts_submissions_abstentions_or_missing_context(self):
        self.add("1")
        self.db.execute("INSERT INTO submissions(mode,post,stage) VALUES('public','1','confirmed')")
        self.add("2")
        self.rows["2"] = (1, "NO NOTE NEEDED", self.now-600, 1)
        self.add("3")
        self.rows["3"] = (1, "nonpositive", self.now-600, 1)
        self.add("4")
        self.db.execute("INSERT INTO public_quota_candidates(post,level,attempts) VALUES('4',1,1)")
        self.add("5").post.attachment_count = 1
        self.add("6", age=86400)
        self.assertFalse(self.run_pass())
        self.search.assert_not_called()
        self.assertEqual(self.stats["eligible"], 0)

    def test_growth_conflict_and_unseen_source_prioritized_and_attempts_persist(self):
        self.add("1", state="rising")
        self.add("2", level=0, state="rising", evidence=1)
        self.add("3", level=0).suggested_source_links_with_counts = [{"url": "https://city.gov/report"}]
        self.add("4", level=0, state="rising")
        self.add("5", level=0, state="rising")
        self.add("6", level=0)
        self.assertFalse(self.run_pass())
        self.assertEqual(self.stats, dict(eligible=5, attempted=4, remaining=1, recovered=0, unprobed=0))
        tried = dict(self.db.execute("SELECT post,reason FROM quota_second_pass"))
        self.assertEqual([tried[pid] for pid in ("1", "2", "3")], ["conflict", "conflict", "unseen_lead"])
        self.search.side_effect = RuntimeError("transport")
        self.assertFalse(self.run_pass())
        self.assertEqual(self.stats["remaining"], 0)
        self.assertFalse(self.run_pass())
        self.assertEqual(self.search.call_count, 5)

    def test_suggestion_only_url_triggers_research_but_never_reaches_the_judge_uncited(self):
        item = self.add("4", level=0)
        url = "https://x.com/other/status/44"
        item.note_request_suggestions = [{"source_link": url, "suggestion": "UNTRUSTED CLAIM"}]
        self.verdicts()
        self.assertEqual(len(self.run_pass()), 1)
        first, judge = [call.args[0] for call in self.search.call_args_list]
        self.assertIn(url, first)
        self.assertNotIn(url, judge)
        self.assertNotIn("UNTRUSTED CLAIM", first + judge)
        self.assertIn("https://city.gov/report", judge)

    def test_first_scan_tracks_unprobed_tail_and_notices_new_sources_without_waiting_for_expiry(self):
        for i in range(22):
            self.add(str(i), level=0, cached=False)
        self.assertFalse(self.run_pass())
        self.assertEqual(self.stats["unprobed"], 2)
        self.search.assert_not_called()
        self.visible["0"].suggested_source_links_with_counts = [{"url": "https://city.gov/report"}]
        self.assertFalse(self.run_pass())
        self.assertEqual(self.stats["unprobed"], 0)
        self.assertEqual(self.stats["attempted"], 1)
        self.assertEqual(self.db.execute("SELECT post,reason FROM quota_second_pass").fetchone(), ("0", "unseen_lead"))

    def prior_draft(self, pid, outcome="unverified", *, attempts=1, delay=600, digest=None, verified=None):
        self.add(pid, age=1800)
        self.rows[pid] = (1, outcome, self.now-delay, attempts)
        self.db.execute("""INSERT INTO public_quota_candidates
            (post,level,outcome,last_attempt,attempts,drafted,scored_digest,verified)
            VALUES(?,?,?,?,?,1,?,?)""", (pid, *self.rows[pid], digest, verified))

    def test_unsent_prior_draft_can_reopen_once_with_a_new_verified_lead(self):
        self.verdicts()
        for i, outcome in enumerate(("unverified", "nonpositive", "DRAFT FAILED FORMAT CHECK",
                                     "DRAFT FAILED EVIDENCE CHECK", "DRAFT CITATION OUTSIDE RESEARCH RECORD",
                                     "NOT ENOUGH EVIDENCE")):
            with self.subTest(outcome=outcome):
                pid = str(i)
                self.prior_draft(pid, outcome, attempts=1+i%2, delay=300, digest="a"*64 if i%2 else None)
                self.assertFalse(self.run_pass(enabled=False))
                results = self.run_pass()
                self.assertEqual([r.post.post_id for r in results], [pid])
                self.assertEqual(results[0].suggested_source_links_with_counts[0]["url"], "https://city.gov/report")
                self.assertEqual(self.db.execute("SELECT reason FROM quota_second_pass WHERE post=?",
                                                 (pid,)).fetchone(), ("prior_draft",))
                self.assertFalse(self.run_pass())
                self.assertEqual(self.search.call_count, 2*(i+1))
        self.assertFalse(self.db.execute("SELECT 1 FROM submissions").fetchone())

    def test_prior_draft_requires_both_reviewers_to_open_the_record(self):
        for pid, first, second in (("1", False, True), ("2", True, False)):
            self.prior_draft(pid)
            self.verdicts(first=first, second=second)
            self.assertFalse(self.run_pass())
            self.assertEqual(self.stats["attempted"], 1)
            self.assertFalse(self.run_pass())
            self.assertEqual(self.stats["attempted"], 0)
        self.assertEqual(self.search.call_count, 3)

    def test_only_missing_open_can_receive_one_dedicated_retrieval(self):
        self.add("1")
        self.add("2")
        self.verdicts(first=False)
        self.assertFalse(self.run_pass())
        self.db.execute("UPDATE quota_second_pass SET reviewer='already_accurate' WHERE post='2'")
        self.verdicts()
        with patch.object(abstention_review, "page_capture", return_value={
                "url": "https://city.gov/report", "passages": ["The total was 152."]}) as capture:
            def check():
                return quota_rank.shortlist(self.db, self.visible, self.rows, self.pace, self.now, 86400,
                                            "test", None, public_multi_agent=True, check_missing_pages=True)
            self.assertEqual([i.post.post_id for i in check()], ["1"])
            self.assertFalse(check())
            capture.assert_called_once()
        self.assertEqual(self.db.execute("SELECT post FROM quota_page_checks").fetchall(), [("1",)])
        self.assertFalse(self.db.execute("SELECT 1 FROM submissions").fetchone())

    def test_prior_draft_excludes_missing_record_cooldown_final_outcomes_and_submissions(self):
        self.prior_draft("1", "NO NOTE NEEDED")
        self.prior_draft("2", verified="review")
        self.prior_draft("3", delay=240)
        self.prior_draft("4", attempts=3)
        self.prior_draft("5", "positive")
        self.prior_draft("6")
        self.db.execute("DELETE FROM public_quota_candidates WHERE post='6'")
        for pid, stage in (("7", "ready"), ("8", "sending"), ("9", "confirmed")):
            self.prior_draft(pid)
            self.db.execute("INSERT INTO submissions(mode,post,stage) VALUES('public',?,?)", (pid, stage))
        self.assertFalse(self.run_pass())
        self.search.assert_not_called()
        self.assertEqual(self.stats["eligible"], 0)
