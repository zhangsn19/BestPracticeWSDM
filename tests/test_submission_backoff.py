import json
import subprocess
from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

import compete
import public_quota
import rsi
from cnapi import legacy_auth, submit_note
from cnapi.submission_error import POST_FULL, POST_INELIGIBLE, SubmissionError, retry_time
from data_models import ProposedMisleadingNote


class SubmissionBackoffTests(TestCase):
    def setUp(self):
        self.review = self.enterContext(
            patch("public_source_review.review_for_public_send", return_value="approved")
        )
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        folder = Path(tmp.name)
        self.db = rsi.connect(folder / "db")
        self.addCleanup(self.db.close)
        compete.initialize(self.db)
        self.log = folder / "trace"
        self.now = compete.START - 86400

    def events(self, name):
        return [event for line in self.log.read_text().splitlines()
                if (event := json.loads(line))["event"] == name]

    def ready(self, post, age, stage="ready"):
        note = ProposedMisleadingNote(
            post_id=post,
            note_text="Dated public record https://example.org/source",
            misleading_tags=["factual_error"],
        )
        with self.db:
            self.db.execute(
                "INSERT INTO submissions(mode,post,arm,body,stage,at,created) VALUES('public',?,'incumbent',?,?,?,?)",
                (post, note.model_dump_json(), stage, self.now, self.now - age),
            )
        return note

    def test_public_withhold_and_retry_leave_slot_for_approved_exact_text(self):
        compete.save(self.db, "quota_driven_public", True)
        for i in range(1, 5):
            self.ready(str(i), i * 10)
        self.review.side_effect = ["withhold", "retry", TimeoutError(), "approved"]
        with (patch("compete.time.time", return_value=self.now),
              patch("public_quota.quota", return_value={"can_write_notes": True, "remaining_quota": 1}),
              patch("compete.submit_note", return_value={"data": {"id": "77"}}) as send):
            compete.flush(self.db, self.log, "public")
        send.assert_called_once()
        self.assertEqual(send.call_args.args[0].post_id, "4")
        self.assertEqual(dict(self.db.execute("SELECT post,stage FROM submissions")),
                         {"1": "rejected", "2": "ready", "3": "ready", "4": "confirmed"})
        retries = self.db.execute("SELECT retry_at FROM submissions WHERE stage='ready'").fetchall()
        self.assertTrue(all(row[0] == self.now + 300 for row in retries))
        self.assertEqual([e["verdict"] for e in self.events("public_final_review")],
                         ["withhold", "retry", "retry", "approved"])

    def test_full_post_does_not_block_the_next_eligible_original(self):
        compete.save(self.db, "quota_driven_public", True)
        self.ready("1", 10)
        self.ready("2", 20)
        problem = {"title": "Forbidden", "detail": POST_FULL}
        self.assertFalse(SubmissionError(403, problem, {"Retry-After": "80"}).post_specific)
        self.assertFalse(SubmissionError(403, problem, {"x-rate-limit-remaining": "0"}).post_specific)
        with (patch("compete.time.time", return_value=self.now),
              patch("public_quota.quota", return_value={"can_write_notes": True, "remaining_quota": 1}),
              patch("compete.receipt_audit.run"),
              patch("compete.submit_note", side_effect=[SubmissionError(403, problem), {"data":{"id":"9"}}])):
            compete.flush(self.db, self.log, "public")
        self.assertEqual(dict(self.db.execute("SELECT post,stage FROM submissions")), {"1":"rejected","2":"confirmed"})
        self.assertIsNone(compete.setting(self.db, "submit_after_public"))

    def test_reconcile_only_matching_local_cooldown_for_full_post(self):
        self.ready("1", 10)
        self.db.execute("UPDATE submissions SET retry_at=123,send_attempted=1")
        compete.save(self.db, "submit_after_public", 123)
        for server_wait, retry_at in [(True, 123), (False, 124), (False, 123)]:
            compete.record(self.log, event="submission_error", mode="public", post_id="1",
                           retry_scope="account", http_status=403, retry_at=retry_at, server_wait=server_wait,
                           provider_codes=[], provider_messages=["Forbidden", POST_FULL])
            compete.reconcile_post_limit(self.db, self.log)
            self.assertEqual(compete.setting(self.db, "submit_after_public"),
                             123 if server_wait or retry_at != 123 else None)
        self.assertEqual(self.db.execute("SELECT withheld_reason FROM submissions").fetchone()[0], "post_full")

    def test_mismatched_saved_text_and_target_cannot_be_submitted(self):
        self.ready("1", 10)
        self.ready("2", 20)
        self.db.execute("UPDATE submissions SET draft_digest='different' WHERE post='1'")
        self.db.execute("UPDATE submissions SET body=json_set(body,'$.post_id','1') WHERE post='2'")
        with patch("compete.time.time", return_value=self.now), patch("compete.submit_note") as send:
            compete.flush(self.db, self.log, "public")
            compete.flush(self.db, self.log, "public")
        self.review.assert_not_called()
        send.assert_not_called()
        self.assertEqual([e["reason"] for e in self.events("public_final_review")],
                         ["queued_identity_mismatch", "queued_identity_mismatch"])

    def test_changed_queued_text_must_receive_its_own_review(self):
        self.ready("3", 10)
        def replace(note, hosts, audit):
            changed = note.model_copy(update={"note_text": "Different https://example.org"})
            self.db.execute("UPDATE submissions SET body=? WHERE post='3'", (changed.model_dump_json(),))
            return "approved"
        self.review.side_effect = replace
        with patch("compete.time.time", return_value=self.now), patch("compete.submit_note") as send:
            compete.flush(self.db, self.log, "public")
        send.assert_not_called()
        self.assertEqual(self.db.execute("SELECT stage FROM submissions WHERE post='3'").fetchone()[0], "ready")

    def test_quota_or_deadline_can_change_during_review_and_quota_refresh(self):
        for expires in (False, True):
            pid = str(70 + int(expires))
            self.ready(pid, 8 * 3600 - 210)
            compete.save(self.db, "quota_driven_public", True)
            with patch("compete.time.time", return_value=self.now) as clock:
                def review(*_):
                    clock.return_value = self.now + 181
                    return "approved"
                def quota():
                    if clock.return_value > self.now:
                        clock.return_value = self.now + (220 if expires else 190)
                        return {"can_write_notes": expires, "remaining_quota": int(expires)}
                    return {"can_write_notes": True, "remaining_quota": 1}
                self.review.side_effect = review
                with patch("public_quota.quota", side_effect=quota) as read, patch("compete.submit_note") as send:
                    compete.flush(self.db, self.log, "public")
            self.assertEqual(read.call_count, 2)
            send.assert_not_called()
            self.assertEqual(self.db.execute("SELECT stage FROM submissions WHERE post=?", (pid,)).fetchone()[0],
                             "expired" if expires else "ready")
            self.db.execute("DELETE FROM submissions WHERE post=?", (pid,))
            self.db.execute("DELETE FROM state WHERE key='public_quota_snapshot'")

    def test_full_quota_screens_once_and_release_requires_a_new_exact_review(self):
        compete.save(self.db, "quota_driven_public", True)
        self.ready("1", 20)
        self.ready("2", 30)
        self.review.side_effect = ["withhold", "approved", "withhold"]
        closed = {"can_write_notes": False, "daily_writing_limit": 10,
                  "notes_written_in_past_24_hours": 10, "remaining_quota": 0}
        with (patch("compete.time.time", return_value=self.now) as clock,
              patch("public_quota.quota", return_value=closed) as read,
              patch("compete.submit_note") as send):
            for _ in range(3):
                compete.flush(self.db, self.log, "public")
            self.assertEqual(self.review.call_count, 2)
            send.assert_not_called()
            row = self.db.execute("SELECT stage,screened_digest,draft_digest FROM submissions WHERE post='2'").fetchone()
            self.assertEqual(row[0], "ready")
            self.assertTrue(row[1] and row[1] == row[2])
            clock.return_value += 181
            read.return_value = {"can_write_notes": True, "remaining_quota": 1}
            compete.flush(self.db, self.log, "public")
            send.assert_not_called()
        self.assertEqual(self.review.call_count, 3)
        self.assertEqual([r["verdict"] for r in self.events("public_queue_review")], ["withhold", "approved"])
        self.assertEqual(self.events("public_final_review")[0]["verdict"], "withhold")

    def test_screen_at_full_quota_skips_expiring_draft_and_retries_source_outages(self):
        snapshot = {"available": 0, "next_check": self.now + 180, "remaining_quota": 0,
                    "daily_writing_limit": 10, "notes_written_in_past_24_hours": 10,
                    "estimated_release": self.now + 3600}
        compete.save(self.db, "quota_driven_public", True)
        compete.save(self.db, "public_quota_snapshot", snapshot)
        self.ready("short", 7.5 * 3600)
        self.ready("long", 6 * 3600)
        self.review.side_effect = TimeoutError
        with patch("compete.time.time", return_value=self.now), patch("compete.submit_note") as send:
            compete.flush(self.db, self.log, "public")
            compete.flush(self.db, self.log, "public")
            send.assert_not_called()
        self.assertEqual(self.review.call_count, 1)
        self.assertEqual(self.review.call_args.args[0].post_id, "long")
        self.assertEqual(dict(self.db.execute("SELECT post,retry_at FROM submissions")),
                         {"long": self.now + 300, "short": 0})

    def test_forecast_cannot_jump_past_a_blind_approved_waiting_draft(self):
        compete.save(self.db, "quota_driven_public", True)
        fit = [public_quota.VOTE_TYPE_FIT, "model"]
        compete.save(self.db, "public_ready_vote_fit", fit)
        for pid, age, tag, score in (("old", 100, "event", .12), ("new", 50, "media", .25)):
            self.ready(pid, age)
            self.db.execute("""INSERT INTO public_type_shadow(post,fit,model,weights,status,tag,score,judged)
                               VALUES(?,?,?,'{}','scored',?,?,?)""", (pid,*fit,tag,score,self.now))
        from hashlib import sha256
        note = ProposedMisleadingNote.model_validate_json(self.db.execute(
            "SELECT body FROM submissions WHERE post='old'").fetchone()[0])
        digest = sha256(note.note_text.encode()).hexdigest()
        self.db.execute("UPDATE submissions SET draft_digest=?,screened_digest=? WHERE post='old'", (digest,digest))
        with (patch("compete.time.time", return_value=self.now),
              patch("public_quota.quota", return_value={"can_write_notes": True, "remaining_quota": 1}),
              patch("compete.submit_note", return_value={"data": {"id": "71"}}) as send):
            compete.flush(self.db, self.log, "public")
        self.assertEqual(send.call_args.args[0].post_id, "old")
        self.review.assert_called_once()

    def test_checked_writing_quota_preserves_ready_drafts_and_rolling_deadlines(self):
        from public_quota import ARM

        compete.save(self.db, "quota_driven_public", True)
        for pid,age in [("7", 9 * 3600), ("8", 9 * 3600), ("9", 24 * 3600)]:
            self.ready(pid, age)
        self.db.execute("UPDATE submissions SET arm=? WHERE post IN ('7','9')", (ARM,))
        with (patch.object(compete.time, "time", return_value=self.now),
              patch("public_quota.quota", return_value={"can_write_notes": False, "remaining_quota": 0}) as check,
              patch.object(compete,"submit_note") as submit):
            compete.flush(self.db, self.log, "public")
            compete.flush(self.db, self.log, "public")
            check.assert_called_once()
            submit.assert_not_called()
        self.assertEqual(dict(self.db.execute("SELECT post,stage FROM submissions")),
                         {"7":"ready","8":"expired","9":"expired"})
        with (patch.object(compete.time, "time", return_value=self.now+190),
              patch("public_quota.quota", return_value={"can_write_notes":True,"remaining_quota":1}),
              patch.object(compete,"submit_note",return_value={"data":{"id":"123"}}) as submit):
            compete.flush(self.db, self.log, "public")
            self.assertEqual(submit.call_args.args[0].post_id,"7")
            self.assertEqual(self.db.execute("SELECT note_id FROM submissions WHERE post='7'").fetchone()[0],"123")

    def test_last_public_slot_uses_both_forecasts_and_tracks_confirmed_text(self):
        fit = [public_quota.VOTE_TYPE_FIT, "writer"]
        tags = [
            ("1", 60, "event", .13),
            ("2", 90, "media", .14),
            ("3", 100, "quantity", .19),  # fewer expected votes
            ("4", 110, "rule", .20),      # retry pending
            ("5", 120, "rule", .21),      # earlier refusal
            ("6", 130, "rule", .22),      # classification still unavailable at decision
        ]
        for post, age, tag, score in tags:
            self.ready(post, age)
            self.db.execute("""INSERT INTO public_type_shadow(post,fit,model,weights,status,tag,score,judged)
                VALUES(?,?,?,'{}','scored',?,?,?)""", (post, *fit, tag, score, self.now + (post=="6")))
        self.db.execute("UPDATE submissions SET retry_at=? WHERE post='4'", (self.now + 60,))
        self.db.execute("UPDATE submissions SET retry_at=? WHERE post='5'", (self.now - 60,))
        compete.save(self.db, "quota_driven_public", True)
        compete.save(self.db, "public_ready_vote_fit", fit)
        with (patch.object(compete.time, "time", return_value=self.now),
              patch.object(public_quota, "quota", return_value={"can_write_notes":True, "remaining_quota":1}),
              patch.object(compete, "submit_note", return_value={"data":{"id":"77"}}) as send):
            compete.flush(self.db, self.log, "public")
        self.assertEqual(send.call_args.args[0].post_id, "2")
        read = public_quota.ready_vote_feedback
        self.assertEqual(read(self.db, compete.START, compete.END, {})[0]["matched_confirmed"], 0)
        digest = self.db.execute("SELECT draft_digest FROM submissions WHERE post='2'").fetchone()[0]
        self.db.execute("UPDATE submissions SET receipt_digest=? WHERE post='2'", (digest,))
        self.db.execute("INSERT INTO public_rating_receipts VALUES('77','2',?,72,'CRH',?)", (digest, 73*3600))
        before, = read(self.db, compete.START, compete.END, {})
        self.assertEqual((before["known_24h_votes"], before["at_72h_CRH"], before["both_endpoints_known"]), (0,1,0))
        after, = read(self.db, compete.START, compete.END, {"77":10})
        self.assertEqual((after["changed_order"], after["ten_raters_and_crh"]), (True,1))

    def test_publish_order_is_preserved_with_capacity_or_without_comparable_forecasts(self):
        fit = [public_quota.VOTE_TYPE_FIT, "writer"]
        self.ready("1", 60)
        self.ready("2", 90)
        for post, tag, score in [("1", "event", .13), ("2", "media", .14)]:
            self.db.execute("""INSERT INTO public_type_shadow(post,fit,model,weights,status,tag,score,judged)
                VALUES(?,?,?,'{}','scored',?,?,?)""", (post, *fit, tag, score, self.now))
        usual = self.db.execute("SELECT * FROM submissions WHERE post='1'").fetchone()
        def choice(remaining):
            return public_quota.prioritize_ready(self.db, usual, remaining, fit, self.now, self.log)["post"]
        self.assertEqual(choice(2), "1")
        self.db.execute("UPDATE public_type_shadow SET tag='no_claim' WHERE post='1'")
        self.assertEqual(choice(1), "1")
        self.assertEqual(choice(1), "1")
        self.assertEqual(self.db.execute("SELECT count(*) FROM public_ready_vote_choices").fetchone()[0], 1)

    def test_one_post_refused_then_other_draft_published_with_same_writer(self):
        self.ready("1", 60)
        self.ready("2", 90)
        err = SubmissionError(403, {"detail": POST_INELIGIBLE, "type": "about:blank"})
        with (
            patch.object(compete.time, "time", return_value=self.now),
            patch.object(
                compete, "submit_note", side_effect=[err, {"data": {"id": "12345"}}]
            ) as send,
        ):
            compete.flush(self.db, self.log, "public")
            compete.flush(self.db, self.log, "public")
            compete.flush(self.db, self.log, "public")
        self.assertEqual([i.args[0].post_id for i in send.call_args_list], ["1", "2"])
        self.assertEqual(
            tuple(
                self.db.execute(
                    "SELECT stage,retry_at FROM submissions WHERE post='1'"
                ).fetchone()
            ),
            ("ready", self.now + 1800),
        )
        self.assertEqual(
            self.db.execute("SELECT stage FROM submissions WHERE post='2'").fetchone()[
                0
            ],
            "confirmed",
        )
        event, = self.events("submission_error")
        self.assertEqual(event["retry_scope"], "post")
        self.assertEqual(compete.setting(self.db, "submit_after_public", 0), 0)

    def test_rate_limit_honors_header_expires_all_old_drafts_and_retains_ambiguous(
        self,
    ):
        self.ready("1", 5)
        self.ready("2", 8 * 3600 - 5)
        self.ready("3", 10 * 3600, "sending")
        self.ready("4", 8 * 3600 - 15)
        date = datetime.fromtimestamp(self.now, UTC)
        with patch("cnapi.submission_error.datetime") as clock:
            clock.now.return_value = date
            err = SubmissionError(
                429,
                {"type": "https://api.x.com/2/problems/rate-limit-exceeded"},
                {"retry-after": "121", "x-rate-limit-reset": str(int(self.now + 600))},
            )
        with (
            patch.object(compete.time, "time", return_value=self.now),
            patch.object(compete, "submit_note", side_effect=err),
        ):
            compete.flush(self.db, self.log, "public")
        with (
            patch.object(compete.time, "time", return_value=self.now + 20),
            patch.object(compete, "submit_note") as send,
        ):
            compete.flush(self.db, self.log, "public")
            send.assert_not_called()
        self.assertEqual(
            compete.setting(self.db, "submit_after_public"), self.now + 121
        )
        rows = {
            p: (s, b is not None)
            for p, s, b in self.db.execute("SELECT post,stage,body FROM submissions")
        }
        self.assertEqual(
            rows,
            {
                "1": ("ready", True),
                "2": ("expired", False),
                "3": ("sending", True),
                "4": ("expired", False),
            },
        )
        event, = self.events("submission_error")
        self.assertEqual(
            (event["server_wait"], event["problem_type"], event["retry_scope"]),
            (True, "rate-limit-exceeded", "account"),
        )

    def test_transport_scope_matches_explicit_provider_problem(self):
        self.ready("1", 60)
        for data in [
            {"detail": "forbidden"},
            {
                "type": "https://api.x.com/2/problems/client-forbidden",
                "detail": POST_INELIGIBLE,
            },
        ]:
            err = SubmissionError(403, data)
            self.assertFalse(err.post_specific)
        with (
            patch.object(compete.time, "time", return_value=self.now),
            patch.object(compete, "submit_note", side_effect=err),
        ):
            compete.flush(self.db, self.log, "public")
        self.assertEqual(
            compete.setting(self.db, "submit_after_public"), self.now + 1800
        )
        note = self.ready("2", 90)
        body = {
            "status": 403,
            "type": "https://api.x.com/2/problems/not-authorized-for-resource",
            "detail": POST_INELIGIBLE,
        }
        response = Mock(status_code=403, headers={})
        response.json.return_value = body
        with (
            patch.dict(
                legacy_auth.os.environ, {k: "fake" for k in legacy_auth.ENV_KEYS}
            ),
            patch.object(legacy_auth.requests, "request", return_value=response),
            self.assertRaises(SubmissionError) as ctx,
        ):
            legacy_auth.request(["-X", "POST", "/2/notes", "-d", "{}"])
        self.assertTrue(ctx.exception.post_specific)
        ex = subprocess.CalledProcessError(1, "xurl", output=json.dumps(body))
        with (
            patch.object(submit_note, "run_xurl", side_effect=ex),
            self.assertRaises(SubmissionError) as ctx,
        ):
            submit_note.submit_note(note, test_mode=False)
        self.assertTrue(ctx.exception.post_specific)
        self.assertNotIn(POST_INELIGIBLE, str(ctx.exception))

    def test_corrupt_queued_draft_never_posts_or_consumes_the_other_slot(self):
        compete.save(self.db, "quota_driven_public", True)
        self.ready("1", 60)
        self.ready("2", 90)
        body, = self.db.execute("SELECT body FROM submissions WHERE post='1'").fetchone()
        draft = json.loads(body)
        draft["note_text"] = "Le dÃ©but. https://example.org"
        self.db.execute("UPDATE submissions SET body=? WHERE post='1'", (json.dumps(draft),))
        with (patch.object(compete.time, "time", return_value=self.now),
              patch.object(public_quota, "quota", return_value={"can_write_notes":True,"remaining_quota":1}),
              patch.object(compete, "submit_note", return_value={"data":{"id":"77"}}) as send):
            compete.flush(self.db, self.log, "public")
        self.assertEqual([call.args[0].post_id for call in send.call_args_list], ["2"])
        self.assertEqual(dict(self.db.execute("SELECT post,stage FROM submissions")),
                         {"1":"rejected", "2":"confirmed"})

    def test_generic_forbidden_does_not_delay_a_different_verified_public_draft(self):
        compete.save(self.db, "quota_driven_public", True)
        self.ready("1", 60)
        self.ready("2", 90)
        err = SubmissionError(403, {"title": "Forbidden", "type": "about:blank"})
        with (patch.object(compete.time, "time", return_value=self.now),
              patch.object(public_quota, "quota", return_value={"can_write_notes":True,"remaining_quota":1}),
              patch.object(compete, "submit_note", side_effect=[err,{"data":{"id":"77"}}]) as send):
            compete.flush(self.db,self.log,"public")
        self.assertEqual([call.args[0].post_id for call in send.call_args_list], ["1","2"])
        self.assertEqual(compete.setting(self.db,"submit_after_public",0), 0)
        self.assertIsNone(compete.setting(self.db,"public_generic_refusal"))
        row = self.db.execute("SELECT retry_at,stage FROM submissions WHERE post='1'").fetchone()
        self.assertEqual(tuple(row), (self.now+1800, "ready"))

    def test_distinct_forbidden_responses_stop_the_queue_and_survive_restart(self):
        compete.save(self.db, "quota_driven_public", True)
        self.ready("1", 10)
        err = SubmissionError(403, {"detail": "Forbidden"})
        with (patch.object(compete.time, "time", return_value=self.now),
              patch.object(public_quota, "quota", return_value={"can_write_notes":True,"remaining_quota":1}),
              patch.object(compete, "submit_note", side_effect=err) as send):
            compete.flush(self.db,self.log,"public")
            self.ready("2", 30)
            self.ready("3", 90)
            with closing(rsi.connect(self.log.parent/"db")) as reopened, reopened:
                compete.flush(reopened,self.log,"public")
                compete.flush(reopened,self.log,"public")
        self.assertEqual([call.args[0].post_id for call in send.call_args_list], ["1","2"])
        self.assertEqual(compete.setting(self.db,"submit_after_public"),self.now+1800)

    def test_x_403_wait_and_explicit_permissions_take_priority_over_remaining_quota(self):
        with patch("cnapi.submission_error.datetime") as clock:
            clock.now.return_value = datetime.fromtimestamp(self.now, UTC)
            err = SubmissionError(403, {"detail":POST_INELIGIBLE}, {"Retry-After":"120"})
        self.assertFalse(err.post_specific or err.generic_forbidden)
        self.assertEqual(err.retry_at,self.now+120)
        for body in ({"detail":"App does not have write access"}, {},
                     {"errors":[{"code":220,"message":"Forbidden"}]},
                     {"type":"https://api.x.com/2/problems/client-forbidden"}):
            self.assertFalse(SubmissionError(403,body).generic_forbidden)
        exhausted = SubmissionError(403, {"detail":"Forbidden"}, {"X-Rate-Limit-Remaining":"0"})
        self.assertFalse(exhausted.generic_forbidden)
        self.assertTrue(SubmissionError(403, {"errors":[{"message":POST_INELIGIBLE}]}).post_specific)

    def test_reset_fallback_and_missing_headers(self):
        date = datetime.now(UTC)
        future = date + timedelta(seconds=2700)
        with patch("cnapi.submission_error.datetime") as clock:
            clock.now.return_value = date
            self.assertEqual(
                retry_time(
                    {
                        "retry-after": "?",
                        "x-rate-limit-reset": str(int(future.timestamp())),
                    }
                ),
                int(future.timestamp()),
            )
            from email.utils import format_datetime

            self.assertEqual(
                retry_time({"retry-after": format_datetime(future, usegmt=True)}),
                int(future.timestamp()),
            )
            self.assertIsNone(
                retry_time({"retry-after": "NaN", "x-rate-limit-reset": "0"})
            )

    def test_feed_intervals_exclude_unfinished_and_cross_boundary_batches(self):
        from public_feed_cadence import report

        def page(t):
            return {
                "at": datetime.fromtimestamp(t, UTC).isoformat(),
                "event": "public_page",
            }

        events = [
            page(self.now - seconds) for seconds in (88000, 86000, 1000, 800, 800)
        ]
        times = [
            self.now - 86000,
            self.now - 2000,
            self.now - 1000,
            self.now - 800,
            self.now - 50,
        ]
        for i, t in enumerate(times):
            self.db.execute(
                "INSERT INTO public_feed_impressions VALUES(?,?,?,?)",
                (str(i), t, t - 2000, 130000),
            )
        self.db.execute(
            "INSERT INTO public_overage_observations VALUES('old',?,?,0)",
            (times[1], times[1] - 30000),
        )
        self.db.execute(
            "INSERT INTO public_overage_observations VALUES('bootstrap',?,?,1)",
            (times[1], times[1] - 30000),
        )
        v = report(self.db, events, self.now)
        self.assertEqual(v["completed_pages_in_window"], 3)
        self.assertEqual(v["complete_intervals"], 2)
        self.assertEqual(v["intervals_at_least_15_minutes"], 1)
        self.assertEqual(v["max_interval_seconds"], 85000)
        self.assertEqual(v["seconds_since_last_completed_page"], 800)
        self.assertEqual(
            v["first_observations_during_long_intervals"],
            {
                "under_8h": 2,
                "under_4h_100k_impressions": 2,
                "aged_out_at_first_observation": 1,
            },
        )
