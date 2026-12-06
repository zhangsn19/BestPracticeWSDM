from dataclasses import replace
from unittest import TestCase

from public_length_pairs import Observation
from public_timing import cohort, study
from source_history import HOUR


class PublicTimingTests(TestCase):
    def pair(self, post, writer, gap, at=0, identical_urls=True):
        a = Observation(
            post + "a",
            post,
            writer,
            at,
            8,
            ("https://example.org/record",),
            True,
            "same text",
        )
        b = replace(
            a,
            note=post + "b",
            writer="B" if writer == "A" else "A",
            at=at + gap,
            helpful=False,
            sources=a.sources if identical_urls else ("https://example.org/other",),
        )
        return [a, b]

    def test_gaps_order_reversal_identical_wording_and_ties(self):
        rows = [
            *self.pair("a", "A", 59_999),
            *self.pair("b", "B", 100),
            *self.pair("c", "A", 60_000),
            *self.pair("d", "B", 599_999, identical_urls=False),
            *self.pair("e", "A", 600_000),
            *self.pair("f", "B", HOUR),
            *self.pair("g", "B", HOUR + 1),
            *self.pair("h", "B", 0),
        ]
        x = cohort(rows)
        self.assertEqual(
            (
                x["overall"]["balanced"]["posts"],
                x["overall"]["balanced"]["only_earlier_crh"],
            ),
            (6, 6),
        )
        self.assertEqual(x["overall"]["author_pair_directions"], {"earlier": 1})
        self.assertEqual(x["identical_urls"]["balanced"]["posts"], 4)
        self.assertTrue(
            all(v["balanced"]["posts"] == 2 for v in x["by_posting_gap"].values())
        )
        flipped = cohort([replace(r, helpful=not r.helpful) for r in reversed(rows)])
        self.assertEqual(flipped["overall"]["balanced"]["only_later_crh"], 6)
        self.assertEqual(
            flipped["overall"]["balanced"]["median_gap_seconds"],
            x["overall"]["balanced"]["median_gap_seconds"],
        )

    def test_later_period_excludes_prior_posts_and_separately_balances_authors(self):
        data = [
            *self.pair("a", "A", 200),
            *self.pair("b", "B", 100),
            *self.pair("a", "A", 100, 1000),
            *self.pair("c", "B", 100, 1000),
            *self.pair("d", "A", 100, 500),
        ]
        report = study(data, [0, 500, 1000, 1500])
        self.assertEqual(report["earlier_period"]["overall"]["balanced"]["posts"], 2)
        later = report["later_period"]
        self.assertEqual(later["eligible_api_notes"], 2)
        self.assertEqual(later["overall"]["eligible"]["posts"], 1)
        self.assertEqual(later["overall"]["balanced"]["posts"], 0)
