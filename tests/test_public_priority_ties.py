from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import public_priority_ties as ties


class TieTests(TestCase):
    def test_positions_reversed_and_labels_excluded(self):
        rows = [
            SimpleNamespace(post=str(i), helpful=label)
            for i, label in enumerate(
                (False, True, True, None, False, True, False, True), 1
            )
        ]
        inputs = {row.post: {"text": row.post} for row in rows if row.post != "3"}
        calls = []

        def prefer_even(batch, model):
            calls.append(batch)
            self.assertEqual(model, "fixture")
            self.assertTrue(all(set(x) == {"text"} for pair in batch for x in pair))
            return ["A" if int(a["text"]) % 2 == 0 else "B" for a, b in batch]

        with (
            patch.object(ties, "triage", side_effect=lambda x, m: [1] * len(x)),
            patch.object(ties, "judge", side_effect=prefer_even),
        ):
            report = ties.compare(rows, inputs, "fixture")
        self.assertEqual(calls[0], [(b, a) for a, b in calls[1]])
        self.assertEqual(
            (report["known_status_pairs"], report["missing_score_pairs"]), (3, 1)
        )
        self.assertEqual(
            (report["semantic_crh"], report["tiebreak_crh"], report["tie_wins"]),
            (0, 3, 3),
        )

    def test_inconsistent_comparison_and_missing_outcome_keep_original_pairs(self):
        rows = [
            SimpleNamespace(post=str(i), helpful=label)
            for i, label in enumerate((True, False, None, True))
        ]
        inputs = {r.post: {"text": "body"} for r in rows}
        with (
            patch.object(ties, "triage", return_value=[2] * 4),
            patch.object(ties, "judge", return_value=["A", "A"]),
        ):
            result = ties.compare(rows, inputs, "test")
        self.assertEqual(result["tie_comparisons"], {"order_unstable": 2})
        self.assertEqual(
            (
                result["known_status_ties"],
                result["missing_status_in_scored_pairs"],
                result["tiebreak_crh"],
            ),
            (1, 1, 1),
        )
