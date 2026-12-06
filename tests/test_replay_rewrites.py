import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from replay_rewrites import rejected_drafts, summary


class RewriteReplayTests(TestCase):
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
