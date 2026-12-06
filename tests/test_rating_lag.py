import json
from datetime import UTC, date, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from rating_lag import observations
from rsi_feedback import operational


class RatingLagTests(TestCase):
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
