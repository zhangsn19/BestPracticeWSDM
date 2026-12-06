import json
import sqlite3
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import funnel
import quality


class QualityTests(TestCase):
    def test_joint_high_requires_all_three_final_buckets(self):
        rows = [
            {"evaluator_type": name, "evaluator_score_bucket": "High"}
            for name in quality.REQUIRED
        ]

        def outcome(r):
            return quality.triple_high({"test_result": {"evaluation_outcome": r}})

        self.assertIsNone(outcome(rows[:2]))
        self.assertEqual(outcome(rows), 1)
        rows[0]["evaluator_score_bucket"] = "Low"
        self.assertEqual(outcome(rows), 0)
        self.assertEqual(quality.rate([1, 0, None])["rate"], 0.5)

    def test_more_passes_cannot_override_worse_quality_or_per_draft_yield(self):
        c = {"resolved": 8, "successful": 7, "assigned": 100, "drafted_posts": 22}
        strong = {"wins": 8, "losses": 0, "one_sided_sign_p": 0.004}

        def compare(**changes):
            return quality.decision(
                {"incumbent": c, "challenger": dict(c, **changes)}, strong
            )

        self.assertEqual(compare(successful=6), "retained")
        self.assertEqual(compare(successful=8, drafted_posts=40), "retained")
        self.assertIsNone(compare(resolved=7))
        self.assertEqual(compare(successful=8), "promoted")

    def test_freeze_public_quality_at_observation_age(self):
        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        quality.initialize(db)
        row = {"info": {"rating_status": "NEEDS_MORE_RATINGS"}}
        quality.observe_receipt(db, row, "public", "42", 500)
        self.assertEqual(
            db.execute("SELECT count(*) FROM official_quality").fetchone()[0], 0
        )
        quality.observe_receipt(db, row, "public", "42", quality.PUBLIC_AGE + 100)
        row["info"]["rating_status"] = "CURRENTLY_RATED_HELPFUL"
        quality.observe_receipt(db, row, "public", "42", quality.PUBLIC_AGE + 200)
        self.assertEqual(
            db.execute("SELECT value FROM official_quality").fetchone()[0], 0
        )

    def test_rewrites_and_local_overlaps_have_distinct_denominators(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            data = [
                {"at": 1, "event": "decision", "post_id": "1", "draft": "draft"},
                {"at": 2, "event": "revision", "post_id": "1", "draft": "draft"},
                {
                    "at": 3,
                    "event": "evaluation",
                    "post_id": "1",
                    "claim_opinion_score": -0.2,
                },
                {
                    "at": 4,
                    "event": "evaluation",
                    "post_id": "1",
                    "claim_opinion_score": 0.5,
                },
                {"at": 5, "event": "started", "model": "fullfact-local-v1"},
                {"at": 6, "event": "decision", "post_id": "1"},
            ]
            (folder / "history.jsonl").write_text("\n".join(map(json.dumps, data)))
            metrics = funnel.summarize(folder)
        self.assertEqual(metrics["x_score_calls_with_result"], 2)
        self.assertEqual(metrics["network_posts_with_x_score"], 1)
        self.assertEqual(
            metrics["distinct_generated_texts_with_fingerprint_lower_bound"], 1
        )
        self.assertEqual(metrics["unique_posts_across_network_and_local"], 1)
