from datetime import UTC, date, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from zipfile import ZIP_DEFLATED, ZipFile

from early_rating_reasons import HOUR, first_votes, summarize


class EarlyReaderReasonsTests(TestCase):
    def test_first_vote_excludes_shard_edges_and_ambiguous_ties(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "sample"
            with ZipFile(path, "w", ZIP_DEFLATED) as archive:
                archive.writestr(
                    "ratings.tsv",
                    "noteId\tcreatedAtMillis\thelpfulnessLevel\tnotHelpfulNoteNotNeeded\n"
                    "1\t1\tHELPFUL\t0\n2\t3\tHELPFUL\t0\n2\t2\tNOT_HELPFUL\t1\n"
                    "3\t2\tHELPFUL\t0\n3\t2\tNOT_HELPFUL\t1\n4\t3\tNOT_HELPFUL\t1\n",
                )
            votes, rows = first_votes(path)
        self.assertEqual(rows, 6)
        self.assertEqual(
            votes,
            {
                "2": (2, "NOT_HELPFUL", ["notHelpfulNoteNotNeeded"]),
                "3": (2, "ambiguous", []),
            },
        )

    def test_one_vote_per_note_before_status_with_separate_date_cohorts(self):
        day = date(2026, 7, 20)
        at = int(datetime(2026, 7, 20, tzinfo=UTC).timestamp()) * 1000
        created = {"1": at - HOUR, "2": at, "3": at, "4": at, "5": at, "6": at}
        notes = [
            {
                "noteId": i,
                "classification": "MISINFORMED_OR_POTENTIALLY_MISLEADING",
                "noteAuthorParticipantId": "other" if i == "6" else "writer",
            }
            for i in created
        ]
        votes = {
            i: (
                t + HOUR,
                "NOT_HELPFUL",
                ["notHelpfulNoteNotNeeded", "notHelpfulIncorrect"],
            )
            for i, t in created.items()
        }
        history = [
            {
                "noteId": i,
                "createdAtMillis": t,
                "firstNonNMRStatus": "CURRENTLY_RATED_HELPFUL",
                "timestampMillisOfFirstNonNMRStatus": t + hours * HOUR,
            }
            for (i, t), hours in zip(
                created.items(), (72, 73, 1, 2, 3, 72), strict=True
            )
        ]
        votes["4"] = (at + 6 * HOUR, "HELPFUL", [])
        votes["5"] = (at + HOUR, "ambiguous", [])
        report = summarize(
            votes, notes, history + history, {"writer"}, date(2026, 8, 1), day
        )
        self.assertEqual(report["eligible_with_status_history"], 5)
        earlier, later = (report["cohorts"][key] for key in ("earlier", "later"))
        self.assertEqual(
            earlier["first_vote"]["NOT_HELPFUL"], {"notes": 1, "first_crh_by_72h": 1}
        )
        self.assertEqual(
            later["first_vote"]["NOT_HELPFUL"], {"notes": 1, "first_crh_by_72h": 0}
        )
        self.assertEqual(
            later["reasons"]["NOT_HELPFUL"]["notHelpfulNoteNotNeeded"]["notes"], 1
        )
        self.assertEqual(later["counts"]["included_first_votes"], 1)

    def test_rater_volume_at_eight_hours_precedes_outcome_and_deduplicates_people(self):
        created = int(datetime(2026, 7, 20, tzinfo=UTC).timestamp() * 1000)
        with TemporaryDirectory() as folder:
            path = Path(folder) / "slice.zip"
            # Notes 1 and 6 straddle the edges. Note 2 has a repeated participant.
            rows = [
                (1, "z", 0),
                (2, "a", 7),
                (2, "a", 8),
                (2, "b", 8),
                (2, "c", 9),
                (3, "a", 9),
                (4, "a", 8),
                (5, "", 1),
                (6, "z", 1),
            ]
            with ZipFile(path, "w", ZIP_DEFLATED) as archive:
                archive.writestr(
                    "ratings.tsv",
                    "noteId\traterParticipantId\tcreatedAtMillis\thelpfulnessLevel\n"
                    + "".join(
                        f"{n}\t{r}\t{created + h * HOUR}\tHELPFUL\n" for n, r, h in rows
                    ),
                )
            times = {}
            votes, _ = first_votes(path, rating_times=times)
        self.assertEqual(set(times), {"2", "3", "4", "5"})
        self.assertEqual(sorted(times["2"]), [created + h * HOUR for h in (7, 8, 9)])
        notes = [
            {
                "noteId": n,
                "noteAuthorParticipantId": "writer",
                "classification": "MISINFORMED_OR_POTENTIALLY_MISLEADING",
                "summary": "Record https://a.example/1 https://a.example/1 https://a.example/2",
            }
            for n in times
        ]
        history = [
            {
                "noteId": n,
                "createdAtMillis": created,
                "firstNonNMRStatus": "CURRENTLY_RATED_HELPFUL",
                "timestampMillisOfFirstNonNMRStatus": created + h * HOUR,
            }
            for n, h in [("2", 72), ("3", 73), ("4", 8), ("5", 50)]
        ]
        report = summarize(
            votes,
            notes,
            history + history,
            {"writer"},
            date(2026, 8, 1),
            date(2026, 7, 20),
            rating_times=times,
        )
        group = report["ratings_at_eight_hours"]["cohorts"]["later"]
        self.assertEqual(
            (
                group["eligible_notes"],
                group["already_decisive_by_8h"],
                group["missing_or_invalid_ratings"],
            ),
            (2, 1, 1),
        )
        counts = group["by_eight_hour_raters"]
        self.assertEqual(
            counts["1_to_4"]["2_plus"], {"notes": 1, "first_crh_by_72h": 1}
        )
        self.assertEqual(counts["0"]["all"], {"notes": 1, "first_crh_by_72h": 0})
