from datetime import UTC, date, datetime
from unittest import TestCase

from public_opportunities import HOUR, attempted_posts, coverage


class PublicOpportunitiesTests(TestCase):
    def test_maturity_at_boundary_and_deduplication(self):
        snapshot = date(2026, 12, 6)
        cutoff = int(datetime(2026, 12, 6, tzinfo=UTC).timestamp()) * 1000
        epoch = 1288834974657

        def pid(hours):
            return str((cutoff - hours * HOUR - epoch) << 22)

        old, young = pid(128), pid(127)
        events = [
            {
                "event": "draft_attempt",
                "mode": "test",
                "post_id": old,
                "outcome": "nonpositive",
                "verified": True,
            },
            {"event": "draft_attempt", "mode": "test", "post_id": old},
            {
                "event": "draft_attempt",
                "mode": "test",
                "post_id": young,
                "draft_hash": "abc",
            },
        ]
        self.assertEqual(attempted_posts(events, "test"), {old: 2, young: 1})

        def note(post, nid, at):
            return {
                "tweetId": post,
                "noteId": nid,
                "createdAtMillis": at,
                "classification": "MISINFORMED_OR_POTENTIALLY_MISLEADING",
            }

        note_at = cutoff - 121 * HOUR
        a = note(old, "1", note_at)
        notes = [a, a, note(old, "2", note_at), note(young, "own", note_at)]
        status = {
            "noteId": "1",
            "currentStatus": "NEEDS_MORE_RATINGS",
            "firstNonNMRStatus": "CURRENTLY_RATED_HELPFUL",
            "timestampMillisOfFirstNonNMRStatus": str(note_at + 72 * HOUR),
        }
        report = coverage(
            attempted_posts(events, "test"), {"own"}, notes, [status], snapshot
        )
        mature = report["mature_attempts"]
        self.assertEqual(mature["attempted_posts"], 1)
        self.assertEqual(mature["public_notes"], 2)
        self.assertEqual(mature["with_timely_helpful_example"], 1)
        self.assertEqual(mature["with_current_crh"], 0)
        self.assertEqual(mature["with_any_joined_status"], 1)
        self.assertEqual(mature["with_all_matched_note_status_rows"], 0)
        self.assertEqual(report["all_attempts"]["with_public_note"], 1)
        self.assertEqual(report["mature_by_highest_logged_stage"]["verified"], mature)
