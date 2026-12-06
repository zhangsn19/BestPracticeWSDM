from dataclasses import replace
from unittest import TestCase

from source_history import (
    HOUR,
    Note,
    citation_host,
    fit,
    same_post_pairs,
    within_writer_week,
)


class SourceHistoryTests(TestCase):
    def test_one_host_and_observable_temporal_pair(self):
        self.assertEqual(
            citation_host("https://www.example.org/a https://example.org/b"),
            "example.org",
        )
        self.assertIsNone(citation_host("https://example.org/a https://t.co/unknown"))
        self.assertIsNone(
            citation_host(
                "https://example.org/source https://secondary.example/article"
            )
        )
        high = Note("100", "post", "w1", 5 * HOUR, "high.example", 1)
        low = Note("200", "post", "w2", 6 * HOUR, "low.example", 0)
        scores = {"high.example": {"score": 0.2}, "low.example": {"score": -0.1}}
        rows = [
            high,
            low,
            replace(low, at=10 * HOUR),
            replace(low, writer="w1"),
            replace(low, post="other"),
        ]
        self.assertEqual(same_post_pairs(rows, scores), [(high, low)])
        swapped = [replace(n, helpful=1 - n.helpful) for n in rows]
        self.assertEqual(
            [(a.note, b.note) for a, b in same_post_pairs(swapped, scores)],
            [("100", "200")],
        )

    def test_host_minimum_and_within_writer_adjustment(self):
        at = 1710000000000
        post = str(((at - 1288834974657) - HOUR) << 22)
        a = Note("n", post, "w", at, "a.example", 1)
        b = replace(a, host="b.example", helpful=0)
        history = [replace(n, writer=str(i % 3)) for i in range(30) for n in (a, b)]
        scores = fit(history)
        self.assertGreater(scores[a.host]["score"], scores[b.host]["score"])
        self.assertEqual(fit(history[:20]), {})
        only_high_writer = replace(a, writer="other")
        s = within_writer_week([a, b] * 3 + [only_high_writer] * 100, scores, at)
        self.assertEqual(
            (
                s["strata"],
                s["higher_group_notes"],
                s["lower_group_notes"],
                s["weighted_difference"],
            ),
            (1, 3, 3, 1),
        )
