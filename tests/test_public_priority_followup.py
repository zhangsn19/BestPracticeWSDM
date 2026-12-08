from unittest import TestCase

from public_priority_followup import (
    ENDPOINTS,
    earlier_receipt_check,
    group_report,
    state_at,
)


def history(first="CRH", first_at="200", last="400", current="NMR", rescored="500"):
    return {
        "createdAtMillis": "100",
        "firstNonNMRStatus": first,
        "timestampMillisOfFirstNonNMRStatus": first_at,
        "timestampMillisOfMostRecentStatusChange": last,
        "currentStatus": current,
        "timestampMillisOfCurrentStatus": rescored,
    }


class PriorityFollowupTests(TestCase):
    def test_horizon_and_unknown_status_between_transitions(self):
        row = history()
        self.assertEqual(state_at(row, 150, 700), "NMR")
        self.assertEqual(state_at(row, 200, 700), "CRH")
        self.assertIsNone(state_at(row, 250, 700))
        self.assertEqual(state_at(row, 400, 700), "NMR")
        self.assertIsNone(state_at(row, 701, 700))
        self.assertIsNone(
            state_at(history(first="", first_at="", current="CRH"), 450, 700)
        )
        self.assertEqual(
            state_at(history(first="", first_at="", last="-1"), 220, 700), "NMR"
        )
        self.assertIsNone(state_at(history(last="155"), 450, 700))
        earlier = {
            "a": history(last="200", current="CRH", rescored="200"),
            "b": history(rescored="300"),
            "c": history(last="350", current="CRH", rescored="500"),
        }
        self.assertEqual(
            earlier_receipt_check(earlier, dict.fromkeys(earlier, row), 700),
            {"matched": 1, "mismatch": 1, "unknown": 1},
        )

    def test_fixed_pairs_compare_on_common_support_and_bound_missing_labels(self):
        rows = [
            {"post": str(i), "crh": x}
            for i, x in enumerate((False, True, None, True, False, True))
        ]

        def select(a, b):
            return {"arrival": a, "challenger": b if a["post"] != "2" else a}

        vals = {
            r["post"]: dict.fromkeys(ENDPOINTS, "NMR") | {"first_crh_by_72h": r["crh"]}
            for r in rows
        }
        vals["1"].update(
            status_at_72h="CRH", status_at_168h="NMR", release_status="NMR"
        )
        vals["2"]["release_status"] = None
        vals["5"].update(status_at_168h=None, release_status="CRH")
        result = group_report(rows, vals, select, "arrival", "challenger")
        self.assertEqual(result["same_pairs_early_and_release"], 2)
        self.assertEqual(
            result["crh_on_early_and_release_pairs"],
            {
                "first_crh_by_72h": {"arrival": 0, "challenger": 2},
                "release_status": {"arrival": 0, "challenger": 1},
            },
        )
        self.assertEqual(result["same_pairs_all_endpoints"], 1)
        self.assertEqual(
            result["crh_on_same_pairs"]["first_crh_by_72h"]["challenger"], 1
        )
        self.assertEqual(result["crh_on_same_pairs"]["status_at_168h"]["challenger"], 0)
        self.assertEqual(
            result["treatment_vs_control"]["release_status"]["net_lower"], 1
        )
        self.assertEqual(
            result["treatment_vs_control"]["release_status"]["net_upper"], 1
        )
        self.assertEqual(
            result["release_outcomes_on_early_discordances"]["early_treatment_gain"],
            {"neither": 1, "treatment_only": 1},
        )
