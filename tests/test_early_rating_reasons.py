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
