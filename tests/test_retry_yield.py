from datetime import UTC, datetime
from hashlib import sha256
from unittest import TestCase

from quality import REQUIRED
from retry_yield import summarize


class RetryYieldTests(TestCase):
    def test_distinct_texts_temporal_holdout_and_exact_official_match(self):
        def score(post, hour, draft, value, mode="test"):
            return {
                "event": "draft_attempt",
                "mode": mode,
                "verified": True,
                "score": value,
                "post_id": post,
                "at": datetime(2026, 12, 1, hour, tzinfo=UTC).isoformat(),
                "draft_hash": sha256(draft.encode()).hexdigest(),
            }

        successes = [
            {"evaluator_type": t, "evaluator_score_bucket": "High"} for t in REQUIRED
        ]

        def receipt(post, text):
            return {
                "info": {"post_id": post, "text": text},
                "test_result": {"evaluation_outcome": successes},
            }

        events = [
            score("train", 1, "a", -1),
            score("train", 2, "a", 1),
            score("train", 3, "b", 0.2),
            score("crossing", 5, "c", -0.1),
            score("crossing", 12, "d", 1),
            score("late", 10, "e", -0.6),
            score("late", 11, "e2", 0.5),
            score("without_second", 10, "f", -3),
            score("public", 11, "g", -3, "public"),
            score("first_positive", 1, "h", 0.2),
            score("first_positive", 2, "i", -2),
        ]
        report = summarize(
            reversed(events),
            [receipt("train", "b"), receipt("late", "different")],
            datetime(2026, 12, 1, 10, tzinfo=UTC),
        )
        self.assertEqual(report["discovery_pairs"], 1)
        self.assertEqual(report["first_score_threshold"], -1)
        self.assertEqual(
            report["discovery"]["nearer"]["second_text_confirmed_three_high"], 1
        )
        self.assertEqual(report["later"]["nearer"]["second_x_positive"], 1)
        self.assertEqual(
            report["later"]["nearer"]["second_text_matches_official_receipt"], 0
        )
        self.assertEqual(report["later"]["lower"]["initial_nonpositive_posts"], 1)
        self.assertEqual(
            report["later"]["lower"]["with_second_distinct_scored_text"], 0
        )
        self.assertEqual(
            report["whole_population"]["with_second_distinct_scored_text"], 3
        )
