from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from zipfile import ZipFile

from public_language_participation import equal_volume_reach, observed_raters, summarize
from source_history import HOUR


class LanguageParticipationTest(TestCase):
    def test_repeated_rater_and_missing_outcome_at_fixed_ages(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "ratings-00000.zip"
            with ZipFile(path, "w") as z:
                z.writestr(
                    path.stem + ".tsv",
                    "noteId\traterParticipantId\tcreatedAtMillis\thelpfulnessLevel\tversion\n"
                    f"20\tr\t{HOUR}\tHELPFUL\t2\n20\tr\t{24 * HOUR}\tNOT_HELPFUL\t2\n"
                    f"20\ts\t{72 * HOUR}\tHELPFUL\t2\n20\tt\t{72 * HOUR + 1}\tHELPFUL\t2\n"
                    "20\tu\t0\t\t2\n",
                )
            voters, _ = observed_raters(
                [path], {nid: SimpleNamespace(at=0) for nid in ["20", "21"]}
            )
        group = summarize(["20", "21"], {"20": True}, voters)
        self.assertEqual((group["known_status"], group["first_crh_by_72h"]), (1, 1))
        self.assertEqual(group["published_raters_by_8h"]["note_rater_pairs"], 1)
        self.assertEqual(group["published_raters_by_72h"]["median_per_note"], 1)

    def test_unique_participants_at_equal_volume_across_weeks(self):
        groups = {
            0: {"english": ["a", "b"], "other": ["x"]},
            1: {"english": ["c", "d"], "other": ["y"]},
        }
        voters = {
            "a": {"r": 1, "s": 1},
            "b": {"s": 1},
            "c": {"r": 1},
            "d": {},
            "x": {"m": 2},
            "y": {"m": 3},
        }
        # R appears with probability 3/4, S appears with probability one.
        got = equal_volume_reach(groups, voters)
        self.assertEqual(got["notes_per_arm_by_week"], {0: 1, 1: 1})
        self.assertAlmostEqual(
            got["expected_distinct_published_raters_72h"]["english"], 1.8
        )
        self.assertEqual(got["expected_distinct_published_raters_72h"]["other"], 1)
