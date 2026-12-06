import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import compete
import rsi
from funnel import summarize


class FunnelTests(TestCase):
    def test_instrumented_quality_uses_test_posts_and_joint_receipts(self):
        rows = [
            ("a", "test", "v1"),
            ("a", "test", "v2"),
            ("b", "test", None),
            ("c", "test", "pending"),
            ("d", "public", "public-draft"),
        ]
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            with rsi.connect(root / "competition.sqlite3") as db:
                compete.initialize(db)
                db.executemany(
                    "INSERT INTO submissions(mode,post,stage) VALUES('test',?,'confirmed')",
                    [("a",), ("c",), ("old",)],
                )
                db.executemany(
                    "INSERT INTO official_quality(mode,post,value) VALUES('test',?,1)",
                    [("a",), ("old",)],
                )
            db.close()
            events = [
                {
                    "event": "draft_attempt",
                    "at": str(i),
                    "post_id": post,
                    "mode": mode,
                    "draft_hash": digest,
                    "verified": digest is not None,
                    "score": [-0.01, 0.2, None, 0.4, 0.8][i],
                }
                for i, (post, mode, digest) in enumerate(rows)
            ]
            (root / "competition.jsonl").write_text("\n".join(map(json.dumps, events)))
            cohort = summarize(root)["instrumented_test"]
        self.assertEqual(
            cohort["selection"],
            {
                "attempted_posts": 3,
                "drafted_posts": 2,
                "passed_evidence_check_posts": 2,
                "posts_with_x_precheck_result": 2,
                "x_precheck_calls_with_result": 3,
                "posts_with_positive_x_precheck": 2,
                "submitted_posts": 2,
            },
        )
        self.assertEqual(
            cohort["triple_high_per_attempted_post"]["fraction_to_date"], 1 / 3
        )
        self.assertEqual(
            cohort["triple_high_per_drafted_post"]["fraction_to_date"], 1 / 2
        )
        receipts = cohort["triple_high_per_resolved_submission"]
        self.assertEqual(
            (
                receipts["successful"],
                receipts["resolved"],
                receipts["pending_or_unknown"],
            ),
            (1, 1, 1),
        )
