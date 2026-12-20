import tempfile
import unittest
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import compete
import rsi
import writer_lock


class SessionTests(unittest.TestCase):
    def test_contest_window_is_bounded_by_end_of_day_anywhere_on_earth(self):
        self.assertEqual(datetime.fromtimestamp(compete.START, UTC), datetime(2026, 12, 12, 12, tzinfo=UTC))
        self.assertEqual(datetime.fromtimestamp(compete.END, UTC), datetime(2027, 2, 6, 12, tzinfo=UTC))

    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.db = rsi.connect(":memory:")
        self.addCleanup(self.db.close)
        compete.initialize(self.db)
        self.args = SimpleNamespace(log=self.root / "events.jsonl", model="mock", public_page_size=100,
                                    workers=2, public_research_on_quota=True, public_multi_agent=True)
        for key in ("quota_driven_public", "public_multi_agent", "public_research_on_quota"):
            compete.save(self.db, key, True)
        compete.save(self.db, "public_max_post_age_hours", 24)
        self.now = compete.START + 90000
        self.enterContext(patch("compete.time.time", return_value=self.now))
        self.quota = self.enterContext(patch("public_quota.quota", return_value={
            "can_write_notes": True, "remaining_quota": 1}))
        self.pages = self.enterContext(patch("compete.get_public_page", return_value=([], None)))
        self.history = self.enterContext(patch("compete.get_notes_written", return_value=[]))
        self.send = self.enterContext(patch("compete.submit_note", side_effect=AssertionError("unexpected POST")))

    def item(self, pid, age):
        return SimpleNamespace(post=SimpleNamespace(post_id=pid, impression_count=400,
                               created_at=datetime.fromtimestamp(self.now - age, UTC)))

    def test_watch_refreshes_empty_feed_and_stops_on_quota(self):
        self.args.public_expand_review = True
        self.args.public_session_cap = 2
        self.quota.side_effect = [
            {"can_write_notes": True, "remaining_quota": n} for n in (2, 2, 0, 0)
        ]
        with patch.dict("os.environ", NOTE_WATCH_QUOTA="1", NOTE_RANKED_ONCE="1"), \
             patch("compete.time.sleep") as sleep, patch("public_quota.step", return_value=0):
            compete.run_public_session(self.db, self.args)
        self.assertEqual(self.pages.call_count, 2)
        self.assertEqual(sleep.call_count, 2)
        sleep.assert_called_with(300)
        self.send.assert_not_called()

    def test_retry_only_transient_failures(self):
        import ranked_once
        rows = [
            dict(event="draft_attempt", mode="public", post_id=pid, outcome="error",
                 error_stage="Research failed (ReadTimeout)") for pid in ("1", "2")
        ]
        rows.extend([
            dict(event="ranked_check", post_id="2", passed=False),
            dict(event="ranked_check_error", post_id="3", error="SchemaMismatch"),
            dict(event="draft_attempt", mode="public", post_id="4", outcome="NO NOTE NEEDED"),
            dict(event="ranked_evidence_review", post_id="5", panel="retry", draft_hash="a"),
            dict(event="ranked_check", post_id="5", passed=False, draft_hash="a"),
            dict(event="ranked_evidence_review", post_id="6", panel="retry", draft_hash="a"),
            dict(event="ranked_check", post_id="6", passed=False, draft_hash="b"),
            dict(event="ranked_draft_error", post_id="7", error="ReadTimeout"),
        ])
        with patch("public_quota.read_events", return_value=rows):
            self.assertEqual(ranked_once.retryable(self.args.log), {"1", "3", "5", "7"})

    def test_research_only_latest_public_abstention(self):
        import ranked_once
        rows = [dict(event="draft_attempt", mode="public", post_id=pid, outcome="NOT ENOUGH EVIDENCE")
                for pid in ("1","2","3","4")]
        rows.extend([
            dict(event="draft_attempt", mode="test", post_id="1", outcome="NO NOTE NEEDED"),
            dict(event="draft_attempt", mode="public", post_id="2", outcome="NO NOTE NEEDED"),
            dict(event="submitted", post_id="3"),
            dict(event="draft_attempt", mode="public", post_id="4", outcome="DRAFT FAILED EVIDENCE CHECK"),
        ])
        with patch("public_quota.read_events", return_value=rows):
            self.assertEqual(ranked_once.recoverable_candidates(self.args.log), {"1", "2", "4"})

    def test_alternate_research_resets_context_after_error(self):
        import ranked_once
        from note_writer.paratera import fresh_research
        def fail(*args, **kwargs):
            self.assertTrue(fresh_research.get()["alternate"])
            raise TimeoutError()
        with self.assertRaises(TimeoutError):
            ranked_once.research(fail, self.item("10", 100), self.args.log, "", "model", True)
        self.assertIsNone(fresh_research.get())

    def test_zero_or_unavailable_quota_stops_before_research(self):
        self.quota.return_value["remaining_quota"] = 0
        compete.run_public_session(self.db, self.args)
        self.quota.side_effect = TimeoutError
        compete.run_public_session(self.db, self.args)
        self.pages.assert_not_called()
        self.send.assert_not_called()

    def test_ineligible_post_is_not_researched_again_in_same_session(self):
        self.pages.return_value = ([self.item("1", 50), self.item("2", 60)], None)
        batches = []
        def study(db, args, posts, *rest, **options):
            batches.append([item.post.post_id for item in posts])
            if len(batches) == 1:
                compete.record(args.log, event="evaluation_error", post_id="1", reason="IneligibleEvaluationError")
                compete.record(args.log, event="evaluation_error", post_id="2", reason="TimeoutError")
                return 2
            return 0
        with patch("public_quota.step", side_effect=study):
            compete.run_public_session(self.db, self.args)
            compete.run_public_session(self.db, self.args)
        self.assertEqual(batches, [["1", "2"], ["2"], ["1", "2"]])
        self.send.assert_not_called()

    def test_empty_feed_exits_without_fallback(self):
        with patch("compete.batch") as other:
            compete.run_public_session(self.db, self.args)
            other.assert_not_called()
        self.pages.assert_called_once_with(100, None)
        self.send.assert_not_called()
        self.assertEqual(compete.setting(self.db, "public_session_limit"), 0)

    def test_unique_recent_feed_stops_on_cursor_loop_and_excludes_account_posts(self):
        self.pages.side_effect = [
            ([self.item("1", 180), self.item("2", 86400), self.item("3", -1)], "a"),
            ([self.item("1", 180), self.item("4", 86399), self.item("5", 3600)], "a")]
        self.history.return_value = [{"info": {"post_id": "1"}}, {"post_id": 5}]
        pool = compete._public_feed(self.db, self.args)
        self.assertEqual([p.post.post_id for p in pool], ["4"])
        self.assertEqual(self.pages.call_count, 2)

    def test_more_searches_but_no_additional_quota_release_consumed(self):
        passes = []
        def study(db, args, posts, assess, remember, flush, end, budget, *, second_pass_stats):
            self.assertEqual(budget, 1)
            passes.append(budget)
            if len(passes) == 1:
                second_pass_stats["remaining"] = 1
                self.quota.return_value["remaining_quota"] = 6
                return 0
            with db:
                db.execute("INSERT INTO submissions(mode,post,stage) VALUES('public','2','confirmed')")
            return 1
        with patch("public_quota.step", side_effect=study) as step:
            compete.run_public_session(self.db, self.args)
        self.assertEqual(step.call_count, 2)
        self.assertEqual(self.pages.call_count, 1)
        self.assertEqual(compete.setting(self.db, "public_session_limit"), 0)

    def test_search_beyond_four_pages_until_two_pages_without_new_fresh_posts(self):
        self.pages.side_effect = [([self.item(str(i), 3600)], str(i)) for i in range(5)] + [
            ([self.item("5", 90000)], "5"), ([self.item("4", 3600)], "6")]
        self.assertEqual(len(compete._public_feed(self.db, self.args)), 5)
        self.assertEqual(self.pages.call_count, 7)

    def test_uncertain_write_halts_session(self):
        def study(db, *args, **kwargs):
            with db:
                db.execute("INSERT INTO submissions(mode,post,stage) VALUES('public','1','sending')")
            return 1
        with patch("public_quota.step", side_effect=study) as step:
            compete.run_public_session(self.db, self.args)
        self.assertEqual(step.call_count, 1)
        self.send.assert_not_called()

    def test_session_cap_limits_a_larger_allowance(self):
        self.args.public_session_cap = 3
        self.quota.return_value["remaining_quota"] = 7
        with patch("public_quota.step", return_value=0) as step:
            compete.run_public_session(self.db, self.args)
        self.assertEqual(step.call_args.args[-1], 3)

    def test_cold_session_refreshes_once_after_five_minutes_for_late_posts(self):
        compete.save(self.db, "public_max_post_age_hours", 48)
        self.pages.return_value = ([self.item("old", 37*3600)], None)
        with patch("compete.time.time", return_value=self.now) as clock, patch("compete.time.sleep") as sleep, \
                patch("public_quota.step", return_value=0):
            sleep.side_effect = lambda seconds: setattr(clock, "return_value", self.now+seconds)
            compete.run_public_session(self.db, self.args)
        self.assertEqual(self.pages.call_count, 2)
        sleep.assert_called_once_with(301)
        self.send.assert_not_called()

    def test_retry_excludes_prior_scored_text_from_database_log_and_current_round(self):
        self.db.execute("""INSERT INTO public_quota_candidates(post,level,attempts,scored_digest)
                          VALUES('1',1,1,'first')""")
        self.args.log.write_text(
            '{"event":"draft_attempt","mode":"public","post_id":"1","draft_hash":"second","score":0}\n'
            '{"event":"draft_attempt","mode":"public","post_id":"2","draft_hash":"other","score":1}\n')
        item = self.item("1", 600)
        def check(post, **options):
            return options["previously_scored_hashes"]
        retry = compete.public_quota._fresh_assessor(self.db, self.args.log, [item], check)
        self.assertEqual(retry(item, previously_scored_hashes=("third",)), ("first", "second", "third"))

    def test_lock_excludes_second_writer_then_releases_on_close(self):
        lock = self.root / "writer.lock"
        with lock.open("a") as first, lock.open("a") as second:
            writer_lock.acquire(first)
            with self.assertRaises(BlockingIOError):
                writer_lock.acquire(second)
        with lock.open("a") as next_writer:
            writer_lock.acquire(next_writer)
