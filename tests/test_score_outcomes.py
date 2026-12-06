import json
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import compete
import qualification_ranker_reference as reference
import rsi
from score_outcomes import audit


class SubmittedScoreTests(TestCase):
    def test_team_reference_deduplicates_ignores_grades_and_cannot_overwrite(self):
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            now = datetime.now(UTC)
            future = str((int((now.timestamp() + 60) * 1000) - 1288834974657) << 22)
            notes = [
                {"id": n, "info": {"text": s}}
                for n, s in [
                    ("1", "first"),
                    ("2", "second"),
                    ("1", "first"),
                    ("3", ""),
                    (future, "future"),
                ]
            ]
            notes[1]["test_result"] = {"evaluation_outcome": []}

            def score(path, text):
                return {"value": {"first": 1.0, "second": 2.0}[text]} if text else None

            with (
                patch.object(reference, "load_shadow", return_value=("fixture", (), 3)),
                patch.object(reference, "shadow_prediction", side_effect=score),
            ):
                ref = reference.freeze(folder, notes, now)
                self.assertEqual(
                    (
                        ref["official_test_notes"],
                        ref["scored_texts"],
                        ref["qualification_median"],
                    ),
                    (3, 2, 1.5),
                )
                self.assertEqual(ref["above_public_training_median"], 0)
                self.assertEqual(reference.read(folder)[0]["model_id"], "fixture")
                with self.assertRaises(FileExistsError):
                    reference.freeze(folder, notes, now)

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
        for post, at in (("a", start-day), ("at_cutoff", start), ("young", now-3600)):
            db.execute("INSERT INTO public_feed_impressions VALUES(?,?,?,NULL)", (post, at-20, at-120))
        events.append(dict(next(e for e in events if e["post_id"] == "young")))
        for event in events:
            event["outcome"] = "positive" if event["score"] > 0 else "nonpositive"
            event["draft_ranker_shadow"] = {
                "model_id": "fixture",
                "value": 1.0,
                "above_training_median": True,
            }
        events.append({**events[0], "draft_hash": "another", "verified": False})
        log.write_text("".join(json.dumps(e) + "\n" for e in events))
        (folder / reference.FILENAME).write_text(
            json.dumps(
                {
                    "frozen_at_utc": datetime.fromtimestamp(start - 2, UTC).isoformat(),
                    "model_id": "fixture",
                    "qualification_median": 0.75,
                }
            )
        )
        report = audit(db, log, start, compete.END, now)
        timings = report["public_delivery_seconds"]
        self.assertEqual(timings["before_scoring"]["seconds"]["first_seen_to_note_creation"]["median"], 20)
        self.assertEqual(timings["scoring"]["coverage"]["multiple_matching_positives"], 1)
        self.assertEqual(timings["scoring"]["coverage"]["timed"], 1)
        self.assertEqual(timings["scoring"]["seconds"]["post_creation_to_first_seen"]["median"], 100)
        self.assertEqual(timings["scoring"]["seconds"]["first_seen_to_positive"]["median"], 17)
        self.assertEqual(timings["scoring"]["seconds"]["positive_to_note_creation"]["median"], 3)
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
        prospective = shadow["official_after_qualification_freeze"]["scoring"][
            "above_qualification_median"
        ]
        self.assertEqual(
            (prospective["exact_submissions"], prospective["too_young"]), (1, 1)
        )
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
