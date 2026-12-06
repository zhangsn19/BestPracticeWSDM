from dataclasses import replace
from unittest import TestCase

from citation_crossover import cohort, study
from public_length_pairs import Observation
from source_history import HOUR


class CitationCrossoverTests(TestCase):
    def pair(self, post, at, more_author, more_wins=True, shared=True):
        first = "https://a.example/page"
        other = "https://b.example/record"
        simple = Observation(
            post + "/f",
            post,
            "B" if more_author == "A" else "A",
            at,
            10,
            (first if shared else "https://c.example/source",),
            not more_wins,
            post + " short",
        )
        more = replace(
            simple,
            note=post + "/m",
            writer=more_author,
            at=at + 4,
            sources=(first, other),
            summary=post + " full",
            helpful=more_wins,
        )
        return [simple, more]

    def test_crossover_balances_author_direction_and_rematches_shared_source_subset(
        self,
    ):
        rows = [
            *self.pair("one", 10, "A"),
            *self.pair("two", 20, "B", shared=False),
            *self.pair("three", 30, "A"),
        ]
        out = cohort(rows)
        self.assertEqual(out["all"]["all_unequal_host_pairs"]["posts"], 3)
        self.assertEqual(out["all"]["balanced"]["more_hosts_crh"], 2)
        self.assertEqual(out["all"]["balanced_blocks"], {"more": 1})
        self.assertEqual(out["shared_url"]["balanced"]["posts"], 0)
        flipped = cohort([replace(r, helpful=not r.helpful) for r in reversed(rows)])
        self.assertEqual(flipped["all"]["balanced_blocks"], {"fewer": 1})

    def test_time_slices_exclude_previous_posts_and_normalized_texts(self):
        start = 1000 * HOUR
        bounds = [start, start + 10 * HOUR, start + 100 * HOUR, start + 300 * HOUR]
        rows = [
            *self.pair("prior", start - 100 * HOUR, "A"),
            *self.pair("training", start, "A"),
            *self.pair("prior", start + 110 * HOUR, "A"),
            *self.pair("training", start + 120 * HOUR, "A"),
            *self.pair("new", start + 130 * HOUR, "A"),
        ]
        duplicate = replace(
            rows[-1], post="other", summary="  TRAINING   FULL  https://new.example"
        )
        out = study([*rows, duplicate], bounds)
        self.assertEqual(out["earlier"]["eligible_api_notes"], 2)
        self.assertEqual(out["later"]["eligible_api_notes"], 2)
