from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import iterate


class EvaluationScoreTests(TestCase):
    def setUp(self):
        self.request = self.enterContext(patch.object(iterate, "run_xurl"))
        self.record = self.enterContext(patch.object(iterate, "record"))
        self.note = SimpleNamespace(post_id="123", note_text="Private draft")

    def test_preserves_finite_numbers_including_zero_and_negative_scores(self):
        for value in (-1, 0, 1, -0.51, 0.0, 0.72):
            with self.subTest(score=value):
                self.request.return_value = {"data": {"claim_opinion_score": value}}
                score = iterate.evaluate(None, self.note)
                self.assertIs(type(score), type(value))
                self.assertEqual(score, value)
                self.record.assert_called_once_with(
                    None, event="evaluation", post_id="123", claim_opinion_score=value
                )
                self.record.reset_mock()

    def test_invalid_response_is_never_a_scored_draft(self):
        invalid = (True, False, "0.7", "-0.4", None, [], {}, float("nan"), float("inf"), -float("inf"))
        responses = [None, [], {}, {"data": None}, {"data": []}, {"data": {}}]
        responses.extend({"data": {"claim_opinion_score": value}} for value in invalid)
        for response in responses:
            with self.subTest(response=response):
                self.request.return_value = response
                with self.assertRaises(ValueError):
                    iterate.claim_opinion_score(self.note.post_id, self.note.note_text)
                self.assertIsNone(iterate.evaluate(None, self.note))
                self.record.assert_called_once_with(
                    None, event="evaluation_error", post_id="123", reason="ValueError"
                )
                self.record.reset_mock()

    def test_provider_exception_is_preserved_for_direct_callers_and_redacted_in_logs(self):
        self.request.side_effect = TimeoutError("Private draft and raw provider response")
        with self.assertRaises(TimeoutError):
            iterate.claim_opinion_score(self.note.post_id, self.note.note_text)
        self.assertIsNone(iterate.evaluate(None, self.note))
        self.record.assert_called_once_with(
            None, event="evaluation_error", post_id="123", reason="TimeoutError"
        )
