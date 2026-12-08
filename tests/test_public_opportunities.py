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

    def test_first_abstention_keeps_incomplete_followup_and_later_drafts_separate(self):
        from public_opportunities import attempt_history

        snapshot = date(2026, 12, 8)
        cutoff = int(datetime(2026, 12, 8, tzinfo=UTC).timestamp()) * 1000
        old, later_draft, young, db_draft = [
            str((cutoff - age * HOUR - 1288834974657) << 22)
            for age in (140, 139, 24, 138)
        ]
        events = [
            {
                "event": "draft_attempt",
                "mode": "public",
                "stage": "initial",
                "post_id": pid,
                "outcome": label,
            }
            for pid, label in (
                (old, "NO NOTE NEEDED"),
                (old, "NOT ENOUGH EVIDENCE"),
                (young, "NO NOTE NEEDED"),
                (db_draft, "NOT ENOUGH EVIDENCE"),
                (later_draft, "NO NOTE NEEDED"),
            )
        ]
        events.append(dict(events[-1], stage="retry", draft_hash="d"))
        stages, first = attempt_history(events, "public")
        at = cutoff - 139 * HOUR
        notes = [
            {
                "tweetId": old,
                "noteId": "1",
                "createdAtMillis": str(at),
                "classification": "MISINFORMED_OR_POTENTIALLY_MISLEADING",
            }
        ]
        status = [
            {
                "noteId": "1",
                "currentStatus": "NMR",
                "firstNonNMRStatus": "CRH",
                "timestampMillisOfFirstNonNMRStatus": str(at + 72 * HOUR),
            }
        ]
        report = coverage(
            stages,
            set(),
            notes,
            status,
            snapshot,
            first_outcomes=first,
            early_high={old, young, db_draft},
            drafted={db_draft},
        )
        for group in report["undrafted_by_first_logged_initial_outcome"].values():
            self.assertEqual(set(group), {"NO NOTE NEEDED"})
            b = group["NO NOTE NEEDED"]
            self.assertEqual(
                (
                    b["all"]["attempted_posts"],
                    b["followup_incomplete"],
                    b["mature"]["with_timely_helpful_example"],
                ),
                (2, 1, 1),
            )
