import json
import subprocess
from datetime import UTC, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

import compete
import rsi
from cnapi import legacy_auth, submit_note
from cnapi.submission_error import POST_INELIGIBLE, SubmissionError, retry_time
from data_models import ProposedMisleadingNote


class SubmissionBackoffTests(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        folder = Path(tmp.name)
        self.db = rsi.connect(folder / "db")
        self.addCleanup(self.db.close)
        compete.initialize(self.db)
        self.log = folder / "trace"
        self.now = compete.START - 86400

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
        event = json.loads(self.log.read_text().splitlines()[0])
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
        event = json.loads(self.log.read_text())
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
