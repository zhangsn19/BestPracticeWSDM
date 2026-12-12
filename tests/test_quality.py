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

    def test_admission_uses_latest_50_and_independent_evaluator_thresholds(self):
        notes = []
        for i in range(50):
            grades = {
                "ClaimOpinion": "high" if i < 15 else ("low" if i < 30 else "medium"),
                "UrlValidity": "high" if i >= 2 else "low",
                "HarassmentAbuse": "high" if i >= 1 else "low",
            }
            notes.append(
                {
                    "id": str(i + 1),
                    "test_result": {
                        "evaluation_outcome": [
                            {"evaluator_type": n, "evaluator_score_bucket": g}
                            for n, g in grades.items()
                        ]
                    },
                }
            )
        self.assertTrue(quality.admission_window(notes + notes[:1])["criteria_met"])
        self.assertIsNone(quality.admission_window(notes[1:])["criteria_met"])
        latest = {"id": "51"}
        self.assertIsNone(quality.admission_window([latest, *notes])["criteria_met"])
        latest["test_result"] = notes[-1]["test_result"]
        window = quality.admission_window([latest, *notes])
        self.assertFalse(window["criteria_met"])
        self.assertEqual(window["claim_high"], 14)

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

    def test_factor_buckets_do_not_pool_distinct_models_or_missing_detail(self):
        counts = {
            "helpful_count": 0,
            "not_helpful_count": 2,
            "not_helpful_tag_counts": [{"tag_name": "argumentative", "tag_count": 1}],
        }
        models = [
            {"model_name": name, "value": {"negative_factor_bucket_counts": counts}}
            for name in ("one", "two")
        ]
        notes = [
            {"scoring_status": {"has_access": True, "rating_counts_per_model": models}},
            {
                "scoring_status": {
                    "has_access": False,
                    "rating_counts_per_model": models,
                }
            },
            {},
        ]
        report = quality.rating_reasons(notes)
        self.assertEqual((report["notes"], report["notes_with_access"]), (3, 1))
        self.assertEqual([g["rating_model"] for g in report["groups"]], ["one", "two"])
        for g in report["groups"]:
            self.assertEqual(g["votes"], {"helpful_count": 0, "not_helpful_count": 2})
            self.assertEqual(g["not_helpful_tag_counts"], {"argumentative": 1})
            self.assertEqual(g["notes_reporting_bucket"], 1)

    def test_public_receipt_report_keeps_incomplete_and_separate_model_totals(self):
        from check_scores import public_report

        votes = {
            "helpful_count": 1,
            "somewhat_helpful_count": 0,
            "not_helpful_count": 0,
        }
        full = {
            name + "_factor_bucket_counts": votes
            for name in ("negative", "neutral", "positive")
        }
        models = [
            {"model_name": "core", "value": full},
            {"model_name": "group", "value": full},
            {"model_name": "partial", "value": {"neutral_factor_bucket_counts": votes}},
        ]
        note = {
            "id": "101",
            "status": "needs_more_ratings",
            "scoring_status": {"has_access": True, "rating_counts_per_model": models},
            "info": {"text": "Context https://example.org/a https://example.org/a"},
        }
        unavailable = {
            "id": "102",
            "status": "needs_more_ratings",
            "scoring_status": {"has_access": False},
        }
        result = public_report([note, unavailable, note])
        self.assertEqual(result["statuses"], {"NMR": 2})
        current = result["current_crh_count_and_rate"]
        self.assertEqual(current["all_public_notes"]["crh_per_published"],
                         {"count": 0, "denominator": 2, "rate": 0})
        self.assertIsNone(current["written_in_scoring_window"]["crh_per_published"]["rate"])

        new, old = result["notes"]
        self.assertEqual(new["reported_recent_ratings_per_model"], {})
        self.assertIsNone(new["cited_urls"])
        self.assertEqual(
            old["reported_recent_ratings_per_model"],
            {"core": 3, "group": 3, "partial": None},
        )
        self.assertEqual(old["cited_urls"], ["https://example.org/a"])
        votes["helpful_count"] = 0
        self.assertEqual(
            public_report([note])["notes"][0]["reported_recent_ratings_per_model"][
                "core"
            ],
            0,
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
