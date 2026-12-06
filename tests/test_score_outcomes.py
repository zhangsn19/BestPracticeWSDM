import json
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import compete
import rsi
from score_outcomes import audit


class SubmittedScoreTests(TestCase):
    def test_exact_text_time_period_and_maturity_determine_attribution(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        folder = Path(tmp.name)
        db = rsi.connect(folder / "db")
        self.addCleanup(db.close)
        compete.initialize(db)
        day = 86400
        start = compete.START
        now = start + 8 * day
        log = folder / "log"
        events = []

        def add(mode, post, at, value, checks, local="match", receipt="match"):
            db.execute(
                """INSERT INTO submissions(mode,post,at,stage,note_id,draft_digest,receipt_digest)
                          VALUES(?,?,?,'confirmed',?,?,?)""",
                (mode, post, at, post, local, receipt),
            )
            if value is not None:
                db.execute(
                    "INSERT INTO official_quality VALUES(?,?,?,?,?)",
                    (mode, post, value, None, 0),
                )
            for offset, score, text in checks:
                events.append(
                    {
                        "event": "draft_attempt",
                        "mode": mode,
                        "post_id": post,
                        "draft_hash": text,
                        "score": score,
                        "verified": True,
                        "at": datetime.fromtimestamp(at + offset, UTC).isoformat(),
                    }
                )

        add("test", "a", start - 5 * day, 1, [(-2, 0.2, "match"), (1, 1.0, "match")])
        add("test", "b", start - 4 * day, 1, [(-2, 0.8, "match")], local=None)
        add(
            "test",
            "ambiguous",
            start - 4 * day,
            1,
            [(-2, 0.2, "match"), (-1, 0.4, "match")],
        )
        add("test", "changed", start - 3 * day, 1, [(-2, 0.1, "match")], local="other")
        add("test", "late", start + day, 1, [(-2, 0.8, "match")])
        add("public", "a", start - day, 1, [(-1, 0.7, "match")])
        add("public", "at_zero", start, 0, [(-3, 0.0, "match")])
        add("public", "at_cutoff", start, None, [(-3, 0.5, "match")])
        add("public", "young", now - 3600, None, [(-3, 0.7, "match")])
        add("public", "unlinked", start, None, [(2, 0.99, "match"), (-2, 0.3, "wrong")])
        for event in events:
            event["draft_ranker_shadow"] = {
                "model_id": "fixture",
                "value": 1.0,
                "above_training_median": True,
            }
        events.append({**events[0], "draft_hash": "another", "verified": False})
        log.write_text("".join(json.dumps(e) + "\n" for e in events))
        report = audit(db, log, start, compete.END, now)
        shadow = report["draft_ranker_shadow"]["fixture"]
        self.assertEqual(
            shadow["coverage"]["public"]["posts_with_multiple_versions"], 1
        )
        self.assertEqual(shadow["coverage"]["test"]["posts_with_multiple_versions"], 0)
        scored = shadow["official_by_period"]["scoring"]["above_training_median"]
        self.assertEqual((scored["exact_submissions"], scored["too_young"]), (3, 1))
        self.assertEqual(scored["official_quality"]["resolved"], 1)
        self.assertEqual(report["comparison_threshold"], 0.5)
        self.assertEqual(report["qualification_scores_for_median"], 2)
        self.assertEqual(
            report["qualification"]["attribution"],
            {
                "confirmed": 5,
                "exact_prior_score": 3,
                "ambiguous_score": 1,
                "receipt_text_changed": 1,
            },
        )
        self.assertEqual(
            report["before_scoring"]["score_groups"]["above_comparison_threshold"][
                "official_quality"
            ]["successful"],
            1,
        )
        scoring = report["scoring"]
        self.assertEqual(scoring["attribution"]["no_matching_prior_score"], 1)
        self.assertEqual(
            scoring["score_groups"]["nonpositive"]["official_quality"]["rate"], 0
        )
        self.assertEqual(
            scoring["score_groups"]["positive_through_threshold"]["official_quality"][
                "pending_or_unknown"
            ],
            1,
        )
        self.assertEqual(
            scoring["score_groups"]["above_comparison_threshold"]["too_young"], 1
        )
        self.assertEqual(
            scoring["score_groups"]["above_comparison_threshold"]["official_quality"][
                "submitted"
            ],
            0,
        )
