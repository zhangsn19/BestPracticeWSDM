from datetime import UTC, datetime, timedelta
from fractions import Fraction
from unittest import TestCase

from writing_windows import limit, penalty, windows


NOW = datetime(2026, 12, 15, tzinfo=UTC)


def report(labels, counts=None):
    return windows([dict(status=s, note_id=str(1000-i), created_utc=(NOW-timedelta(hours=i)).isoformat(),
                         scoring_access=counts is not None, reported_recent_ratings_per_model=counts or {})
                    for i, s in enumerate(labels)], NOW)


class WindowTests(TestCase):
    def test_recent_penalties_require_both_conditions(self):
        self.assertIsNone(penalty(["CRNH"]*2 + ["NMR"]*18 + ["CRNH"]*6)["penalty_limit"])
        self.assertEqual(penalty(["CRNH"]*3)["penalty_limit"], 5)
        self.assertEqual(penalty(["CRNH"]*8)["penalty_limit"], 2)
        self.assertEqual(report(["CRNH"]*2)["if_next_submission_crnh"]["penalty_limit"], 5)
        self.assertIsNone(report(["CRNH"]*2)["penalty_limit"])

    def test_limit_thresholds_and_volume(self):
        for percent, expected in [(1, 10), (5, 15), (10, 50), (15, 200), (20, 500)]:
            self.assertEqual(limit(0, Fraction(percent, 100), 700), expected)
        self.assertEqual(limit(0, Fraction(1, 2), 40), 28)

    def test_missing_feedback_cannot_be_treated_as_zero(self):
        labels = ["CRH", "CRNH", "CRH"] + ["NMR"]*67
        data = report(labels)
        self.assertIsNone(data["hr_14d"])
        self.assertEqual(data["nmr_14d_unknown"], 67)
        self.assertEqual(data["estimated_limit_range"], [15, 50])
        self.assertEqual(report(labels, {"a": 9, "b": 9})["hr_14d"], 1/3)
        self.assertEqual(report(labels, {"a": 10})["hr_14d"], 1/70)
        self.assertIsNone(report(labels, {"a": 9, "b": 10})["hr_14d"])

    def test_young_writer_and_unknown_labels(self):
        self.assertEqual(report(["NMR"]*49)["estimated_limit_range"], [10, 10])
        self.assertFalse(report(["unknown"])["available"])
        self.assertFalse(report([])["available"])

    def test_older_notes_only_contribute_to_count_windows(self):
        rows = [dict(note_id=str(i+1), created_utc=(NOW-timedelta(days=days)).isoformat(),
                     status=s) for i, (days, s) in enumerate([(14, "CRNH"), (7, "CRH"), (1, "CRH")])]
        data = windows(rows, NOW)
        self.assertEqual(data["count_7d"], 1)
        self.assertEqual(data["hr_14d"], 1)
        self.assertEqual(data["hr_100"], 1/3)
