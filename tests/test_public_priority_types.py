from unittest import TestCase
from unittest.mock import patch

from public_priority_types import calibrate, compare, run


class TypePriorityTests(TestCase):
    def test_rare_types_use_training_prior_and_unknowns_do_not_train(self):
        training = [(str(i), 0, i < 15) for i in range(30)] + [
            ("30", 0, True),
            ("31", 0, None),
            ("32", 0, False),
        ]
        tags = {str(i): "rule" for i in range(30)} | {"30": "event", "31": "event"}
        pooled, scores = calibrate(training, tags)
        self.assertEqual(pooled["rate"], 16 / 31)
        self.assertEqual(scores["event"]["score"], pooled["rate"])
        self.assertEqual(scores["event"]["pending_or_unknown"], 1)
        self.assertEqual(scores["rule"]["score"], (15 + 20 * pooled["rate"]) / 50)
        self.assertEqual(scores["media"]["score"], pooled["rate"])

    def test_missing_labels_do_not_change_assignments_or_pad_the_gain(self):
        groups = [
            (str(i), 0, v)
            for i, v in enumerate(
                [False, True, True, None, None, None, None, False, False]
            )
        ]
        tags = {str(i): "media" if i % 2 else "rule" for i in range(7)}
        scores = {"rule": {"score": 0.1}, "media": {"score": 0.4}}
        cell = compare(groups, tags, {"rate": 0.25}, scores)
        self.assertEqual((cell["pairs"], cell["unpaired"], cell["switched"]), (4, 1, 3))
        self.assertEqual(
            (cell["both_choices_known"], cell["ranked_crh"], cell["fifo_crh"]),
            (1, 1, 0),
        )
        self.assertEqual(cell["net_crh_bounds_all_pairs"], [-1, 2])
        self.assertEqual(cell["fallback_missing_input_or_type"], 1)

    def test_classification_receives_only_originals_and_outcomes_stay_in_their_period(
        self,
    ):
        inputs = {str(i): {"text": f"post {i}"} for i in range(8)}
        training = [(str(i), 0, False) for i in range(4)]
        holdout = [(str(i), i, True) for i in range(4, 8)]
        with patch(
            "public_priority_types.classify", return_value=["event"] * 8
        ) as judge:
            data = run(training, holdout, inputs, [0, 1, 4, 8], "model")
        judge.assert_called_once_with(list(inputs.values()), "model")
        self.assertEqual(data["frozen_type_scores"]["event"]["score"], 0)
        self.assertEqual([g["fifo_crh"] for g in data["holdout_halves"]], [1, 1])
