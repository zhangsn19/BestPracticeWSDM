from unittest import TestCase

from contest_leaderboard import standings


def report(rows, *, demo=False):
    return standings({
        "demo": demo, "generatedAt": "2026-12-16T12:00:00Z",
        "dataThroughUtc": "2026-12-14T00:00:00Z",
        "windows": [{"id": "scoring", "rows": rows}],
    }, "Our team")["rounds"]["scoring"]


class LeaderboardTests(TestCase):
    def test_public_tie_uses_crh_then_fewer_submissions(self):
        rows = [
            {"name": "Our team", "crh": 2, "total": 8},
            {"name": "Tied", "crh": 2, "total": 8},
            {"name": "Fewer", "crh": 2, "total": 6},
            {"name": "More helpful", "crh": 3, "total": 10},
            {"name": "Fewer helpful", "crh": 1, "total": 4},
        ]
        result = report(rows)
        self.assertEqual((result["displayed_rank"], result["teams_at_rank"]), (3, 2))
        self.assertIsNone(report(rows, demo=True)["displayed_rank"])

    def test_empty_round_and_ambiguous_matches_have_no_position(self):
        admitted = {"name": "Our team", "status": "admitted"}
        other = {"name": "Other", "crh": 1, "total": 3}
        self.assertIsNone(report([admitted])["displayed_rank"])
        self.assertEqual(report([admitted, other])["displayed_rank"], 2)
        for rows in ([other], [admitted, admitted, other], [dict(admitted, status="unadmitted"), other]):
            row = report(rows)
            self.assertIsNone(row["displayed_rank"])
            self.assertIsNone(row["total"])
