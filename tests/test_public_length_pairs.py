import json
from dataclasses import replace
from unittest import TestCase
from unittest.mock import patch

from public_length_pairs import (
    HOUR,
    Observation,
    counts,
    detail_comparison,
    extract,
    pairs,
)


class PublicPairTests(TestCase):
    def setUp(self):
        self.short = Observation(
            "1",
            "post",
            "writer1",
            1,
            70,
            ("https://example.org/a",),
            True,
            "short draft",
        )
        self.long = replace(
            self.short,
            note="2",
            writer="writer2",
            at=11,
            length=92,
            helpful=False,
            summary="long draft",
        )

    def test_pair_uses_post_sources_age_distinct_writers_and_wording_gap(self):
        self.assertEqual(
            extract("This  is a fact. https://example.org/a"), (15, self.short.sources)
        )
        extras = [
            replace(
                self.long, note="different-url", sources=("https://example.org/b",)
            ),
            replace(self.long, note="same-writer", writer="writer1", at=2),
            replace(self.long, note="too-late", at=HOUR + 25),
            replace(self.long, note="too-similar", at=4, length=78),
            replace(self.long, note="later", at=20),
        ]
        self.assertEqual(
            pairs([self.short, self.long, *extras]), [(self.short, self.long)]
        )
        flipped = [
            replace(n, helpful=not n.helpful) for n in [self.short, self.long, *extras]
        ]
        result = pairs(flipped)
        self.assertEqual((result[0][0].note, result[0][1].note), ("1", "2"))
        self.assertEqual(counts(result)["longer_only"], 1)

    @patch("public_length_pairs.get_grok_search_json_response")
    def test_judge_gets_both_orders_and_no_ratings(self, judge):
        observed = []

        def choose(prompt, schema, **kwargs):
            data = json.loads(prompt.splitlines()[-1])
            self.assertEqual(set(data), {"A", "B"})
            self.assertFalse(kwargs["search"])
            observed.append(data["A"])
            return {"choice": "A" if data["A"] == "short draft" else "B"}

        judge.side_effect = choose
        same_outcome = (self.short, replace(self.long, helpful=True))
        report = detail_comparison([(self.short, self.long), same_outcome], "fixture")
        self.assertEqual(set(observed), {"short draft", "long draft"})
        self.assertEqual(report["groups"]["all"]["selected_helpful"], 1)
        judge.side_effect = [{"choice": "A"}, {"choice": "A"}]
        again = detail_comparison([(self.short, self.long)], "fixture")
        self.assertEqual(again["groups"]["all"]["order_disagreement"], 1)
