import json
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from public_draft_ranker import (
    FEATURES,
    balanced_ranking,
    compare,
    evaluate,
    select_pairs,
    shadow_prediction,
    writer_baseline,
)
from public_length_pairs import Observation


class DraftRankingTests(TestCase):
    def setUp(self):
        url = "https://example.org/a"
        self.a = Observation(
            "1", "train", "writer1", 10, 3, (url,), False, "One " + url
        )
        self.b = replace(
            self.a,
            note="2",
            at=15,
            writer="writer2",
            helpful=True,
            summary="A considerably longer account " + url,
        )

    def test_historical_author_preference_can_disagree_with_structure(self):
        past = [replace(self.a, helpful=True)] * 20 + [
            replace(self.b, helpful=False)
        ] * 20
        holdout = [(self.a, self.b), (self.a, replace(self.b, writer="new"))]
        weights = [1.0] + [0.0] * (len(FEATURES) - 1)
        counts = writer_baseline(past, holdout, weights)["counts"]
        self.assertEqual(counts["both_ranked"], 1)
        self.assertEqual(counts["history_correct"], 0)
        self.assertEqual(counts["structure_correct_on_disagreements"], 1)
        tied = writer_baseline(past, holdout, [0] * len(FEATURES))["counts"]
        self.assertEqual(tied["at_least_one_ranking_tied"], 1)

    def test_balanced_score_requires_same_authors_in_opposite_directions(self):
        weights = [1.0] + [0.0] * (len(FEATURES) - 1)
        x = (self.a, self.b)
        y = (
            replace(self.b, post="two", writer=self.a.writer),
            replace(self.a, post="two", writer=self.b.writer),
        )
        extra = (
            replace(self.a, post="three", writer="third"),
            replace(self.b, post="three"),
        )
        tie = (
            replace(self.a, post="tie"),
            replace(self.b, post="tie", summary=self.a.summary),
        )
        report = balanced_ranking([x, y, extra, tie], weights)
        self.assertEqual(
            (
                report["candidate_posts"],
                report["matched_posts"],
                report["score_ties"],
                report["unmatched_ranked_posts"],
                report["author_pairs"],
            ),
            (4, 2, 1, 1, 1),
        )
        self.assertEqual((report["only_higher_crh"], report["only_lower_crh"]), (2, 0))
        reversed_ratings = [
            (replace(a, helpful=not a.helpful), replace(b, helpful=not b.helpful))
            for a, b in (tie, extra, y, x)
        ]
        self.assertEqual(
            balanced_ranking(reversed_ratings, weights)["only_lower_crh"], 2
        )

    def test_selection_is_blind_and_ties_receive_half_credit(self):
        near = replace(self.a, note="3", at=14, summary="Yet another wording")
        got = select_pairs([self.b, near, self.a])
        self.assertEqual(got, [(near, self.b)])
        flipped = [replace(n, helpful=not n.helpful) for n in [self.b, near, self.a]]
        self.assertEqual([n.note for n in select_pairs(flipped)[0]], ["3", "2"])
        self.assertEqual(select_pairs([near, self.a]), [])
        self.assertEqual(select_pairs([self.a, replace(self.b, at=4_000_000)]), [])
        out = evaluate(got, [0] * len(FEATURES))
        self.assertEqual(out["expected_selected_crh_with_random_ties"], 0.5)
        self.assertEqual(out["accuracy_among_nontied_discordant"]["pairs"], 0)

    def test_training_exclusions_score_direction_and_frozen_live_features(self):
        a = replace(
            self.a,
            post="new",
            note="3",
            at=43,
            summary="A different short note " + self.a.sources[0],
        )
        b = replace(
            self.b,
            post="new",
            note="4",
            at=45,
            summary="A much more extensive different account " + self.a.sources[0],
        )
        rows = [
            self.a,
            self.b,
            a,
            b,
            replace(a, post="train"),
            replace(a, at=35),
            replace(a, post="repeat", summary="  ONE   https://example.org/different"),
        ]
        report = compare(rows, [1, 30, 40, 80])
        self.assertEqual(report["holdout_note_count"], 2)
        self.assertEqual(
            report["holdout"]["by_selected_order"]["later"], {"posts": 1, "correct": 1}
        )
        with TemporaryDirectory() as tmp:
            report_path = Path(tmp) / "public-draft-ranker.json"
            report_path.write_text(json.dumps(report))
            earlier = shadow_prediction(report_path, a.summary)
            later = shadow_prediction(report_path, b.summary)
            self.assertEqual(earlier["model_id"], report["model_id"])
            self.assertGreater(later["value"], earlier["value"])
            self.assertEqual(
                later["above_training_median"],
                later["value"] > report["training_note_median_score"],
            )
            self.assertIsNone(shadow_prediction(report_path, "Unlinked prose"))
            bad = Path(tmp) / "bad.json"
            bad.write_text(json.dumps({**report, "model_id": "different"}))
            self.assertIsNone(shadow_prediction(bad, a.summary))
