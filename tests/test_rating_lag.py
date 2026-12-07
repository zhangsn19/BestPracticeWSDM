import json
from datetime import UTC, date, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from zipfile import ZipFile

from rating_lag import enrolled_writers, observations
from rsi_feedback import operational


class RatingLagTests(TestCase):
    def test_api_writer_cohort_joins_snapshot_authors_and_keeps_empty_cohorts(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            archive = folder / "enrollment.zip"
            with ZipFile(archive, "w") as z:
                z.writestr(
                    "users.tsv",
                    "participantId\tenrollmentState\na\tapiEarnedIn\nb\tearnedIn\nc\tapiEarnedIn\n",
                )
            writers = enrolled_writers([archive])
            created = int(datetime(2026, 11, 3, tzinfo=UTC).timestamp()) * 1000
            row = {
                "createdAtMillis": created,
                "currentStatus": "CRH",
                "firstNonNMRStatus": "CRH",
                "timestampMillisOfFirstNonNMRStatus": created + 3600000,
            }
            rows = [
                dict(row, noteId=p, noteAuthorParticipantId=p)
                for p in ("a", "b", "other", "a")
            ]
            snapshot = date(2026, 12, 6)
            result = observations(rows, snapshot, writers)
            self.assertEqual(
                (
                    result["enrolled_accounts"],
                    result["cohort_authors"],
                    result["overall"]["notes"],
                ),
                (2, 1, 1),
            )
            self.assertEqual(observations(rows, snapshot, set())["overall"]["notes"], 0)
            (folder / "public-api-writer-rating-lag.json").write_text(
                json.dumps(result)
            )
            self.assertEqual(
                operational(folder, "public")["api_writer_rating_lag_benchmark"][
                    "cohort_authors"
                ],
                1,
            )
            self.assertNotIn(
                "api_writer_rating_lag_benchmark", operational(folder, "test")
            )

    def test_complete_weeks_deduplicate_notes_and_separate_status_changes(self):
        def row(note, day, first, hours, current):
            created = int(datetime(2026, 11, day, tzinfo=UTC).timestamp()) * 1000
            return {
                "noteId": note,
                "createdAtMillis": str(created),
                "currentStatus": current,
                "firstNonNMRStatus": first,
                "timestampMillisOfFirstNonNMRStatus": str(created + hours * 3_600_000)
                if hours is not None
                else "",
            }

        early = row("1", 15, "CRH", 72, "NMR")
        result = observations(
            [
                early,
                early,
                row("2", 15, "CRH", 336, "CRH"),
                row("3", 15, "CRNH", 12, "CRH"),
                row("4", 16, "CRH", 12, "CRH"),
                row("5", 15, "CRH", None, "CRH"),
            ],
            date(2026, 12, 6),
        )
        self.assertEqual(result["cohort_end_exclusive_utc"], "2026-11-16")
        all_notes = result["overall"]
        self.assertEqual(
            (
                all_notes["notes"],
                all_notes["current_crh"],
                all_notes["missing_first_crh_time"],
            ),
            (4, 3, 1),
        )
        self.assertEqual(all_notes["share_of_14d_first_crh_seen_by_72h"], 0.5)
        self.assertEqual(all_notes["unusable_first_status_history"], 1)
        self.assertEqual(all_notes["pending_at_age_hours"]["4"], {
            "awaiting_first_decisive_status": 3, "first_crh_by_72h": 1, "first_crnh_by_72h": 1,
        })
        self.assertEqual(all_notes["pending_at_age_hours"]["12"], {
            "awaiting_first_decisive_status": 2, "first_crh_by_72h": 1, "first_crnh_by_72h": 0,
        })
        no_first = [
            row("6", 15, "", None, "NMR"), row("7", 15, "", None, "CRH"),
            row("8", 15, "", 1, "NMR"), row("9", 15, "CRNH", -1, "NMR"),
        ]
        blank = observations(no_first, date(2026, 12, 6))["overall"]
        self.assertEqual(blank["unusable_first_status_history"], 3)
        self.assertEqual(blank["pending_at_age_hours"]["4"], {
            "awaiting_first_decisive_status": 1, "first_crh_by_72h": 0, "first_crnh_by_72h": 0,
        })
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            path = folder / "public-rating-lag.json"
            path.write_text("{")
            self.assertNotIn(
                "public_rating_lag_benchmark", operational(folder, "public")
            )
            path.write_text(json.dumps(result))
            benchmark = operational(folder, "public")["public_rating_lag_benchmark"]
            self.assertEqual(benchmark["overall"], all_notes)
            self.assertNotIn("public_rating_lag_benchmark", operational(folder, "test"))
