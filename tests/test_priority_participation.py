from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from zipfile import ZipFile

from public_priority_participation import cohort, compare, count_window, fit_activity
from source_history import HOUR


class ParticipationTests(TestCase):
    def test_window_deduplicates_raters_and_preserves_missing_and_invalid_groups(self):
        with TemporaryDirectory() as root:
            path = Path(root) / "ratings-00008.zip"
            header = "noteId\traterParticipantId\tcreatedAtMillis\n"
            rows = [
                ("1", "a", 1000),
                ("1", "a", 1001),
                ("1", "b", 1000 + 24 * HOUR),
                ("1", "c", 1001 + 24 * HOUR),
                ("2", "a", 1001 + 24 * HOUR),
                ("3", "b", 999),
                ("4", "", 1000),
                ("30", "a", 1001),
            ]
            with ZipFile(path, "w") as archive:
                archive.writestr(
                    path.stem + ".tsv",
                    header + "".join(f"{n}\t{r}\t{t}\n" for n, r, t in rows),
                )
            self.assertEqual(
                count_window(path, dict.fromkeys("12345", 1000)),
                {"1": 2, "2": 0, "3": None, "4": None, "5": None},
            )

    def test_fixed_author_comparison_common_denominators_and_bounds(self):
        def row(i):
            return {
                "post": str(i),
                "notes": [{"writer": w, "note": w + str(i)} for w in "ab"],
            }

        rows = [row(i) for i in range(1, 5)]
        tags = {"1": "rule", "2": "media", "3": "rule"}
        scores = {
            "activity": {"rule": 0, "media": 1},
            "reader": {"rule": 1, "media": 0},
        }
        counts = {
            "a1": 5,
            "b1": 1,
            "a2": 7,
            "b2": 6,
            "a3": None,
            "b3": 1,
            "a4": 0,
            "b4": 1,
        }
        statuses = dict.fromkeys(counts, "NMR") | {"a1": "CRH", "a3": None}
        pending = dict.fromkeys(counts, True) | {"a1": False}
        result = compare(rows, tags, scores, counts, statuses, pending)
        self.assertEqual(result["coverage"]["slots"], 2)
        self.assertEqual(result["coverage"]["four_both_known"], 1)
        self.assertEqual(result["policies"]["activity"]["reached_five"], 2)
        self.assertEqual(result["policies"]["reader"]["seven_day_crh"], 1)
        self.assertEqual(result["activity_contrasts"]["reader"]["net_crh_lower"], -1)
        self.assertEqual(result["activity_contrasts"]["reader"]["net_crh_upper"], -1)
        self.assertEqual(
            result["still_awaiting_first_decisive_status_at_24h"]["5_plus"]["CRH"], 0
        )
        self.assertEqual(result["by_raters_at_24h"]["5_plus"]["CRH"], 1)
        _, learned = fit_activity(rows, tags, counts)
        self.assertEqual(learned["training_posts"], 2)
        self.assertEqual(learned["pooled"], 0.75)

    def test_labels_must_be_available_before_the_validation_period(self):
        def row(pid, at):
            return {
                "post": pid,
                "notes": [{"note": w + pid, "at": at, "writer": w} for w in "ab"],
            }

        boundary = 100 * HOUR
        fit = {"model": "m", "reader_fit": "fit", "training_post_hashes": []}
        training = {
            "model": "m",
            "fit": "fit",
            "snapshot": "2026-12-06",
            "holdout_start": boundary,
            "rows": [row("1", 1)],
        }
        universe = {"snapshot": "2026-12-06", "rows": [row("2", boundary)]}
        sample = {"fit": "fit", "selected": ["2"]}
        self.assertEqual(len(cohort(training, universe, sample, fit)[2]), 4)
        training["rows"] = [row("1", 28 * HOUR)]
        with self.assertRaises(ValueError):
            cohort(training, universe, sample, fit)
