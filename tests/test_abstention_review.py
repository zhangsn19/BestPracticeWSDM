import json
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import abstention_review as reviews
import compete
import public_quota as quota
import rising_posts
from data_models import Post, PostWithContext, ProposedMisleadingNote
from draft import Draft
from note_writer.write_note import NO_NOTE_NEEDED

URL = "https://example.org/dated-record"
OPINION = dict(finding=reviews.DISAGREE, url=URL, claim="Opened on Monday",
               difference="Opened Tuesday", passage="Grand opening: Tuesday")
RULING = dict(finding=reviews.REOPEN, url=URL)


def item(pid="123", age=1800):
    return PostWithContext(post=Post(
        post_id=pid, author_id="writer", created_at=datetime.fromtimestamp(time.time()-age, UTC),
        text="Our local library opened Monday.", media=[]))


def answer(prompt, schema, *, page_actions, **kwargs):
    page_actions.append(URL)
    return OPINION if schema is reviews.REVIEW else RULING


class ReviewerTests(TestCase):
    def setUp(self):
        self.ask = self.enterContext(patch.object(reviews, "get_grok_search_json_response"))

    def check(self):
        return reviews.review(item(), "first-private-reason", "fixture-model")

    def test_blind_first_call_and_independent_page_checks(self):
        self.ask.side_effect = answer
        self.assertEqual(self.check().lead, URL)
        first, second = self.ask.call_args_list
        self.assertNotIn("first-private-reason", first.args[0])
        self.assertIn("first-private-reason", second.args[0])
        self.assertIn(OPINION["difference"], second.args[0])
        self.assertIsNot(first.kwargs["page_actions"], second.kwargs["page_actions"])
        self.assertTrue(all(c.kwargs["search"] and c.kwargs["model_override"] == "fixture-model"
                            for c in (first, second)))

    def test_agreement_or_missing_evidence_never_calls_judge(self):
        for result in [dict(finding="already_accurate"), dict(OPINION, passage=" "),
                       dict(OPINION, finding="yes"), dict(OPINION, claim=False), OPINION]:
            with self.subTest(result=result):
                self.ask.reset_mock()
                self.ask.return_value = result  # No provider-reported open_page action.
                self.assertIsNone(self.check().lead)
                self.ask.assert_called_once()

    def test_judge_must_agree_and_reopen_the_same_record(self):
        for ruling, opened in [(RULING, False), (dict(RULING, url=URL+"-other"), True),
                               (dict(finding="context_sufficient"), True), ({}, True)]:
            with self.subTest(ruling=ruling, opened=opened):
                def respond(prompt, schema, *, page_actions, **opts):
                    if schema is reviews.REVIEW or opened:
                        page_actions.append(URL)
                    return OPINION if schema is reviews.REVIEW else ruling
                self.ask.side_effect = respond
                self.assertIsNone(self.check().lead)


    def test_missing_open_can_only_recover_from_matching_body_and_independent_open(self):
        with patch.object(reviews, "page_capture") as capture:
            def retry():
                return reviews.review(item(), "missing_page_open", "mock")
            self.ask.return_value = OPINION
            for source in (None, {"url": URL, "passages": ["Opening time not announced"]},
                           {"url": URL + "-different", "passages": [OPINION["passage"]]}):
                capture.return_value = source
                self.assertIsNone(retry().lead)
            capture.return_value = {"url": URL, "passages": ["Grand opening:  Tuesday morning"]}
            self.ask.side_effect = [OPINION, RULING]
            self.assertIsNone(retry().lead)
            self.ask.side_effect = answer
            self.assertEqual(retry().lead, URL)
            self.assertNotIn(OPINION["passage"], capture.call_args.args[1])


class ReviewIntegrationTests(TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        compete.initialize(self.db)
        self.args = SimpleNamespace(model="fixture", workers=1, public_research_on_quota=True,
                                    log=Path(self.enterContext(TemporaryDirectory())) / "run.jsonl")
        self.post = item()
        self.note = ProposedMisleadingNote(post_id="123", note_text="Opened Tuesday. " + URL,
                                           misleading_tags=["factual_error"])
        self.refresh = self.enterContext(patch.object(quota, "refresh", return_value=1))
        self.enterContext(patch.object(quota.rsi, "latest_trial", return_value=SimpleNamespace(
            serving_policy="", generation=1)))
        self.ask = self.enterContext(patch.object(reviews, "get_grok_search_json_response", side_effect=answer))
        self.verify = self.enterContext(patch.object(quota, "verify_positive", return_value="verified"))
        self.assess = Mock()
        self.flush = Mock()
        self.submit = self.enterContext(patch.object(compete, "submit_note", side_effect=AssertionError("no live sends")))

    def seed(self, post):
        self.db.execute("""INSERT INTO public_quota_candidates(post,level,last_attempt,attempts,outcome)
                           VALUES(?,3,?,3,?)""", (post.post.post_id, time.time()-900, NO_NOTE_NEEDED))

    def step(self, posts=None):
        return quota.step(self.db, self.args, posts or [self.post], self.assess, compete.remember,
                          self.flush, time.time()+600, 1)

    def test_new_abstention_can_only_return_via_ordinary_writer_and_verification(self):
        self.assess.side_effect = [Draft(NO_NOTE_NEEDED, abstention_reason="context_sufficient"),
                                   Draft("positive", self.note, 1, True)]
        with patch.object(quota, "candidates", return_value=[self.post]):
            self.step()
        self.assertEqual(self.assess.call_count, 2)
        revised = quota.rsi.ResearchStrategy.decode(self.assess.call_args.args[2])
        self.assertIn(URL, revised.instruction)
        self.assertNotIn(OPINION["passage"], revised.instruction)
        self.assertTrue(revised.open_citations and revised.separate_research)
        self.verify.assert_called_once()
        self.flush.assert_called_once()
        self.assertEqual(self.flush.call_args.kwargs["selected_post"], "123")
        audit = self.db.execute("SELECT first_reason,reviewer,judge FROM quota_abstention_reviews").fetchone()
        self.assertEqual(audit, ("context_sufficient", reviews.DISAGREE, reviews.REOPEN))
        logs = [json.loads(s) for s in self.args.log.read_text().splitlines()]
        review = next(e for e in logs if e["event"] == "public_abstention_review")
        self.assertNotIn(URL, str(review))
        self.assertNotIn(OPINION["passage"], str(review))

    def test_old_abstention_once_even_if_fresh_draft_fails_verification(self):
        self.seed(self.post)
        self.verify.return_value = None
        self.assess.return_value = Draft("positive", self.note, 1, True)
        self.step()
        self.step()
        self.verify.assert_called_once()
        self.assertEqual(self.ask.call_count, 2)
        self.assertEqual(self.db.execute("SELECT attempts,outcome FROM public_quota_candidates").fetchone(),
                         (4, "unverified"))
        self.flush.assert_not_called()

    def test_research_with_nonpositive_score_cannot_be_sent(self):
        self.seed(self.post)
        self.assess.return_value = Draft("nonpositive", self.note, -1, True)
        self.step()
        self.flush.assert_not_called()
        self.assertFalse(self.db.execute("SELECT 1 FROM submissions").fetchall())

    def test_real_queue_respects_the_final_review_veto(self):
        self.seed(self.post)
        self.db.row_factory = sqlite3.Row
        compete.save(self.db, "quota_driven_public", True)
        self.assess.return_value = Draft("positive", self.note, 1, True)
        self.flush = compete.flush
        with patch.object(compete.public_source_review, "review_for_public_send", return_value="withhold") as final:
            self.step()
        final.assert_called_once()
        self.assertEqual(self.db.execute("SELECT stage FROM submissions").fetchone()[0], "rejected")
        self.submit.assert_not_called()

    def test_quota_lost_during_review_cannot_start_a_new_draft(self):
        self.seed(self.post)
        self.refresh.side_effect = [1, 1, 0]
        self.step()
        self.assertEqual(self.ask.call_count, 2)
        self.assess.assert_not_called()
        self.flush.assert_not_called()

    def test_non_wide_mode_and_insufficient_evidence_do_not_start_a_review(self):
        self.seed(self.post)
        self.args.public_research_on_quota = False
        self.step()
        self.args.public_research_on_quota = True
        self.db.execute("UPDATE public_quota_candidates SET outcome='NOT ENOUGH EVIDENCE'")
        self.step()
        self.ask.assert_not_called()
        self.assess.assert_not_called()

    def test_timeout_and_second_abstention_cannot_loop(self):
        for pid, callback in [("23", TimeoutError()), ("24", answer)]:
            self.ask.reset_mock()
            self.ask.side_effect = callback
            self.assess.return_value = Draft(NO_NOTE_NEEDED)
            post = item(pid)
            self.seed(post)
            self.step([post])
            self.step([post])
            self.assertEqual(self.ask.call_count, 1 if pid == "23" else 2)
        self.assess.assert_called_once()
        self.flush.assert_not_called()

    def test_recheck_only_unresolved_sources_once_and_never_posted_or_judged(self):
        posts = [item(str(i)) for i in range(6)]
        for post, reason in zip(posts, ("unverified_source", "insufficient_evidence", "already_accurate",
                                       "opinion_or_satire", "unverified_source", "unverified_source")):
            self.seed(post)
            self.db.execute("INSERT INTO quota_abstention_reviews(post,checked,reviewer) VALUES(?,?,?)",
                            (post.post.post_id, time.time()-60, reason))
        self.db.execute("UPDATE quota_abstention_reviews SET judge='already_accurate' WHERE post='4'")
        self.db.execute("INSERT INTO submissions(post,mode,stage) VALUES('5','public','rejected')")
        pace = {p.post.post_id: rising_posts.Pace("rising", 2000, 1) for p in posts}
        def check():
            return quota.candidates(self.db, posts, "fixture", time.time(), self.args.log,
                                    wide=True, pace=pace, public_multi_agent=True, early=True)
        with patch.object(reviews, "page_capture", return_value={"url": URL, "passages": [OPINION["passage"]]}):
            selected = check()
            self.assertEqual({p.post.post_id for p in selected}, {"0", "1"})
            self.assertTrue(all(p.probe_record_url == URL for p in selected))
            self.assertFalse(check())
            self.assertEqual(self.ask.call_count, 4)
        self.submit.assert_not_called()

    def test_only_recent_unsubmitted_posts_with_a_bounded_budget(self):
        posts = [item(str(i)) for i in range(8)] + [item("old", 90000)]
        for post in posts:
            self.seed(post)
        for pid, stage in enumerate(("sending", "confirmed", "ready", "rejected")):
            self.db.execute("INSERT INTO submissions(post,mode,stage) VALUES(?, 'public', ?)", (str(pid), stage))
        pace = {p.post.post_id: rising_posts.Pace("rising", 2000, 1) for p in posts}
        selected = reviews.pending(self.db, posts, pace, time.time(), 36*3600)
        self.assertEqual(len(selected), 3)
        wider = reviews.pending(self.db, posts, pace, time.time(), 36*3600, width=16)
        self.assertEqual({p.post.post_id for p, _ in wider}, {"4", "5", "6", "7"})
        self.assertEqual(wider[:3], selected)
        self.assertTrue(all(p.post.post_id in {"4", "5", "6", "7"} for p, _ in selected))
        self.refresh.return_value = 0
        self.step(posts)
        self.ask.assert_not_called()

    def test_expanded_recheck_scores_both_outcomes_and_excludes_errors_and_receipts(self):
        now = time.time()
        posts = [item(str(i)) for i in range(6)]
        pace = {p.post.post_id: rising_posts.Pace("rising", 2000, 1) for p in posts}
        for post in posts:
            self.seed(post)
        self.db.execute("UPDATE public_quota_candidates SET outcome='NOT ENOUGH EVIDENCE' WHERE post IN ('1','2','3')")
        self.db.execute("UPDATE public_quota_candidates SET outcome='error' WHERE post='4'")
        self.db.execute("INSERT INTO submissions(post,mode,stage) VALUES('3','public','confirmed')")
        self.db.execute("CREATE TABLE IF NOT EXISTS quota_record_probe(post TEXT PRIMARY KEY, checked REAL, ratings TEXT)")
        self.db.execute("INSERT INTO quota_record_probe VALUES('2',?,?)", (now, json.dumps(
            dict(evidence=.9, issue=1., clarity=.8, direct=True))))
        selected = reviews.pending(self.db, posts, pace, now, 48*3600, ranked=True, log=self.args.log, width=3)
        rows = json.loads(self.args.log.read_text())["ranked"]
        self.assertEqual({r["post_id"] for r in rows}, {"0", "1", "2", "5"})
        self.assertEqual([p.post.post_id for p, _ in selected[:2]], ["2", "1"])
        self.assertGreater(rows[1]["priority"], rows[2]["priority"])
        self.assertGreater(rows[-1]["priority"], 0)
        self.assertEqual(len(selected), 3)
        self.ask.side_effect = lambda *a, **kw: dict(finding="insufficient_evidence")
        with ThreadPoolExecutor(max_workers=2) as workers:
            self.assertFalse(reviews.reconsider(self.db, self.args.log, workers, selected, "fixture", now+600, 48*3600))
        self.assertEqual(len(reviews.pending(self.db, posts, pace, now, 48*3600, ranked=True)), 1)
        self.assess.assert_not_called()
        self.submit.assert_not_called()

    def test_failed_research_can_reenter_full_writer_only_after_independent_review(self):
        self.seed(self.post)
        self.db.execute("UPDATE public_quota_candidates SET outcome='NOT ENOUGH EVIDENCE'")
        self.args.public_multi_agent = self.args.public_expand_review = True
        self.assess.return_value = Draft(NO_NOTE_NEEDED)
        with patch.object(quota, "candidates", return_value=[]):
            self.step()
        self.assertEqual(self.ask.call_count, 2)
        self.assertTrue(self.assess.called)
        self.flush.assert_not_called()
        self.submit.assert_not_called()

    def test_extended_window_reopens_screened_abstentions_until_48_hours(self):
        posts = [item(str(h), h*3600) for h in (30, 42, 49)]
        pace = {p.post.post_id: rising_posts.Pace("rising", 1500, 1) for p in posts}
        for post in posts:
            self.seed(post)
        now = time.time()
        self.assertFalse(reviews.pending(self.db, posts, pace, now, 36*3600))
        selected = reviews.pending(self.db, posts, pace, now, 48*3600)
        self.assertEqual({post.post.post_id for post, _ in selected}, {"30", "42"})
        with ThreadPoolExecutor(max_workers=2) as workers:
            leads = reviews.reconsider(self.db, self.args.log, workers, selected, "fixture", now+600, 48*3600)
        self.assertEqual({(p.post.post_id, url) for p, url in leads}, {("30", URL), ("42", URL)})
        self.assertEqual(self.ask.call_count, 4)
        self.assertFalse(reviews.pending(self.db, posts, pace, now, 48*3600))
        self.submit.assert_not_called()

    def test_ambiguous_send_stops_review_but_keeps_first_reason(self):
        other = item("456")
        def assess(post, *args, **kwargs):
            if post.post.post_id == "456":
                return Draft(NO_NOTE_NEEDED, abstention_reason="opinion_or_satire")
            return Draft("positive", self.note, 1, True)
        self.assess.side_effect = assess
        self.flush.side_effect = lambda *a, **kw: self.db.execute(
            "UPDATE submissions SET stage='sending',send_attempted=1 WHERE post='123'")
        with patch.object(quota, "candidates", return_value=[self.post, other]):
            self.step([self.post, other])
        self.assertEqual(self.db.execute("SELECT post,first_reason,checked FROM quota_abstention_reviews").fetchone(),
                         ("456", "opinion_or_satire", None))
        self.ask.assert_not_called()
        self.flush.assert_called_once()
