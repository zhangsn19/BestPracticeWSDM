from datetime import UTC, date, datetime, timedelta
from unittest import TestCase

from check_scores import public_report
from public_rating_landmarks import (
    HOUR,
    add_reference,
    build,
    counts_at,
    first_transition,
    note_timing,
)


def snowflake(at):
    return str((int(at.timestamp() * 1000) - 1288834974657) << 22)


class RatingLandmarkTests(TestCase):
    def test_cutoffs_are_per_note_and_cross_release_dates(self):
        created = datetime(2026, 12, 6, 23, 58, 45, 123000, tzinfo=UTC)
        timing = note_timing(snowflake(created))
        bounds = timing["archive_earliest_utc"]
        self.assertEqual(datetime.fromisoformat(timing["created_utc"]), created)
        for key, hours in (
            ("note", 0),
            ("ratings_through_first_8h", 8),
            ("ratings_through_first_24h", 24),
            ("ratings_through_first_72h", 72),
        ):
            self.assertEqual(
                datetime.fromisoformat(bounds[key]),
                created + timedelta(hours=48 + hours),
            )

    def test_citation_hosts_count_notes_with_multiple_urls_and_missing_receipt_text(
        self,
    ):
        urls = "https://www.publisher.example/article https://publisher.example/data https://publisher.example/data"
        rows = [
            {"id": "2", "info": {"text": urls}},
            {"id": "2", "info": {"text": urls}},
            {"id": "3", "info": {"text": "Source https://publisher.example/article"}},
            {"id": "4"},
            {"id": "5", "info": {"text": "No links"}},
        ]
        summary = public_report(rows)["citation_summary"]
        self.assertEqual(
            summary,
            {
                "notes_with_text": 3,
                "notes_without_text": 1,
                "distinct_urls": 3,
                "notes_by_distinct_url_count": {0: 1, 1: 1, 2: 1},
                "notes_citing_host": {"publisher.example": 2},
            },
        )

    def test_first_transition_window_matches_age_links_and_original_post_age(self):
        release = date(2026, 12, 6)
        at = datetime(2026, 11, 8, 19, tzinfo=UTC)
        posted = snowflake(at - timedelta(hours=4))
        ms = int(at.timestamp() * 1000)

        def note(key, **kw):
            return dict(
                {
                    "noteId": key,
                    "tweetId": posted,
                    "noteAuthorParticipantId": "writer",
                    "createdAtMillis": str(ms),
                    "classification": "MISINFORMED_OR_POTENTIALLY_MISLEADING",
                    "summary": "A different date. https://publisher.example/a",
                },
                **kw,
            )

        def status(key, label="", delay=0, current="NMR"):
            return {
                "noteId": key,
                "createdAtMillis": str(ms),
                "firstNonNMRStatus": label,
                "timestampMillisOfFirstNonNMRStatus": str(ms + delay) if label else "",
                "currentStatus": current,
            }

        notes = [note(str(i)) for i in range(10)] + [
            note("10", noteAuthorParticipantId="not-enrolled"),
            note("11", tweetId=snowflake(at - timedelta(hours=8))),
            note(
                "12",
                summary="A different date. https://publisher.example/a https://publisher.example/b",
            ),
            note("13", tweetId=snowflake(at - timedelta(minutes=5))),
            note("0"),
        ]
        history = [
            status("0", "CRH", 2 * HOUR),
            status("1", "CRH", 2 * HOUR + 1),
            status("2", "CRNH", 6 * HOUR),
            status("3", "CRH", 6 * HOUR + 1),
            status("4"),
            status("5", "CRH", -1),
            status("7", "CRH", 72 * HOUR),
            status("8", "CRH", 72 * HOUR + 1),
            status("9", "CRH", HOUR),
            status("9", "CRNH", 5 * HOUR),
            status("12", "CRH", 5 * HOUR),
            status("13", "CRH", 5 * HOUR),
        ]
        ref = build(release, notes, history, {"writer"})
        self.assertEqual(ref["selected_notes"], 12)
        new = datetime(2026, 12, 7, 18, 5, tzinfo=UTC)
        nid = snowflake(new)
        receipt = {
            "id": nid,
            "status": "needs_more_ratings",
            "info": {
                "text": notes[0]["summary"],
                "post_id": snowflake(new - timedelta(hours=4)),
            },
        }
        r = public_report([receipt])
        r["checked_at"] = (new + timedelta(hours=2, minutes=20)).isoformat()
        add_reference(r, ref)
        compare = r["notes"][0]["historical_landmark"]
        self.assertEqual(compare["note_age_hours_floor"], 2)
        self.assertEqual(
            compare["all_weeks"],
            {
                "notes": 10,
                "history_unknown": 3,
                "pending_at_landmark": 6,
                "first_crh_next_4h": 1,
                "first_crnh_next_4h": 1,
                "first_crh_by_72h": 3,
            },
        )
        self.assertEqual(sum(w["pending_at_landmark"] for w in compare["weekly"]), 6)
        r = public_report([receipt])
        r["checked_at"] = new.isoformat()
        r["writer_status_history"] = {
            "histories_with_non_nmr": {nid: [{"rating": "CRH"}, {"rating": "NMR"}]}
        }
        add_reference(r, ref)
        self.assertNotIn("historical_landmark", r["notes"][0])

    def test_inconsistent_history_is_not_pending_and_late_transition_stays_after_followup(
        self,
    ):
        row = {
            "currentStatus": "CRNH",
            "firstNonNMRStatus": "",
            "timestampMillisOfFirstNonNMRStatus": "",
        }
        self.assertEqual(first_transition(row, 10), ("unknown", None))
        row.update(
            firstNonNMRStatus="CRH",
            timestampMillisOfFirstNonNMRStatus=str(10 + 200 * HOUR),
        )
        self.assertEqual(first_transition(row, 10), ("CRH", 169))
        g = {"notes": 2, "unknown": 0, "first_by_hour": {"CRH": {"169": 1}, "CRNH": {}}}
        self.assertEqual(counts_at([g], 164)["first_crh_next_4h"], 0)
        self.assertIsNone(counts_at([g], 164)["first_crh_by_72h"])
