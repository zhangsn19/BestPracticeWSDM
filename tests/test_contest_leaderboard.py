from unittest import TestCase

from contest_leaderboard import live_standings, standings


def report(rows, *, demo=False):
    return standings({
        "demo": demo, "generatedAt": "2026-12-16T12:00:00Z",
        "dataThroughUtc": "2026-12-14T00:00:00Z",
        "windows": [{"id": "scoring", "rows": rows}],
    }, "Our team")["rounds"]["scoring"]


class LeaderboardTests(TestCase):
    def test_live_board_joins_qualified_ids_and_preserves_file_rank_for_equal_counts(self):
        teams = [{"name": name, "participant_id": pid, "qualified": flag}
                 for name, pid, flag in (("Mine", "ab", "yes"), ("Peer", "CD", "yes"), ("Other", "EF", "no"))]
        rows = [{"participant_id": pid, "rank": str(rank), "alias": alias, "total_notes": "4",
                 "crh_notes": "0", "crnh_notes": "0"}
                for rank, pid, alias in ((3, "AB", "mine"), (1, "EF", "other"), (2, "CD", "peer"))]
        result = live_standings(teams, {"scoring": (rows, "2026-12-12T23:00:00Z", True),
                                       "qualifying": ([], None, False)}, "Mine")
        scoring = result["rounds"]["scoring"]
        self.assertEqual((scoring["displayed_rank"], scoring["teams_at_rank"], scoring["ranked_teams"]), (2, 1, 2))
        self.assertEqual((scoring["crh"], scoring["total"], scoring["writer_alias"]), (0, 4, "mine"))
        self.assertIsNone(result["data_through_utc"])
        self.assertFalse(result["rounds"]["qualifying"]["file_available"])
        self.assertEqual(result["rounds"]["qualifying"]["writer_alias"], "mine")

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
