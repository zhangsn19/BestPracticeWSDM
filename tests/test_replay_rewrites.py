import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from replay_feedback_revisions import TRAITS, discovery_result, preference
from replay_rewrites import rejected_drafts, summary


class RewriteReplayTests(TestCase):
    def test_blind_contrasts_and_disjoint_confirmation(self):
        first = dict.fromkeys(TRAITS, "tie")
        first["preserved_scope"] = "A"
        second = dict(first, preserved_scope="B")
        self.assertIsNone(preference([(first, "A")])[0])
        self.assertEqual(
            preference([(first, "A"), (second, "B")])[0], "preserved_scope"
        )
        with TemporaryDirectory() as folder:
            log = Path(folder, "discovery.jsonl")
            rows = [
                {"event": "feedback_revision_pair", "post_id": "seen"},
                {
                    "event": "design_replay_result",
                    "dimension": "feedback_revision",
                    "model": "fixture",
                    "blinded_trait": "preserved_scope",
                    "selected": 1,
                    "candidate_policy": TRAITS["preserved_scope"],
                },
            ]
            log.write_text("\n".join(json.dumps(r) for r in rows))
            self.assertEqual(discovery_result(log, "fixture")[1], {"seen"})
            with self.assertRaises(ValueError):
                discovery_result(log, "wrong-model")
            rows[-1]["selected"] = 2
            log.write_text("\n".join(json.dumps(r) for r in rows))
            with self.assertRaises(ValueError):
                discovery_result(log, "fixture")

    def test_scores_are_attached_only_to_the_pending_draft(self):
        events = [
            ("a", "decision", {"outcome": "model_pass", "draft": "old text"}),
            ("b", "decision", {"outcome": "passed", "draft": "scored text"}),
            ("a", "evaluation_error", {}),
            ("b", "evaluation", {"claim_opinion_score": -0.5}),
            ("a", "evaluation", {"claim_opinion_score": -1.0}),
            ("b", "revision", {"outcome": "model_pass", "draft": "later"}),
            ("b", "evaluation", {"claim_opinion_score": -0.4}),
        ]
        with TemporaryDirectory() as tmp:
            log = Path(tmp, "trace")
            log.write_text(
                "\n".join(
                    json.dumps(dict(post_id=p, event=e, **data))
                    for p, e, data in events
                )
            )
            self.assertEqual(rejected_drafts([log]), {"b": ("scored text", -0.5)})

    def test_abstentions_count_as_zero_and_errors_stay_separate(self):
        results = [
            {
                "control": {"outcome": "NO NOTE NEEDED", "score": None},
                "revisit": {"outcome": "positive", "score": 0.3},
            },
            {
                "control": {"outcome": "error", "score": None},
                "revisit": {"outcome": "positive", "score": 0.1},
            },
        ]
        stats = summary(results)
        self.assertEqual(
            (stats["comparable"], stats["errors"], stats["wins"]), (1, 1, 1)
        )
        self.assertEqual(stats["both_scored"], 0)
