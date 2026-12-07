from dataclasses import replace
from unittest import TestCase

from public_length_pairs import Observation, read_notes
from public_timing import boundary_cohort, cohort, study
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

    def test_boundary_selects_the_closest_crossing_before_balancing(self):
        created = 1_700_000_000_000
        base = (created - 1288834974657) << 22
        rows = []

        def add(pid, nid, writer, age, helpful):
            rows.append(
                Observation(
                    nid,
                    str(base + pid),
                    writer,
                    created + age,
                    8,
                    ("https://example.org/",),
                    helpful,
                    "draft",
                )
            )

        add(1, "a", "B", 8 * HOUR - 3000, True)
        add(1, "b", "A", 8 * HOUR - 500, False)
        add(1, "c", "A", 8 * HOUR - 100, True)
        add(1, "d", "B", 8 * HOUR, False)
        add(2, "e", "B", 7 * HOUR, False)
        add(2, "f", "A", 8 * HOUR, True)
        add(3, "g", "A", 7 * HOUR - 1, True)
        add(3, "h", "B", 8 * HOUR, False)
        add(4, "i", "A", 8 * HOUR - 1, False)
        add(4, "j", "A", 8 * HOUR, True)
        add(5, "k", "B", 12 * HOUR, False)
        add(6, "l", "A", 24 * HOUR, True)
        add(7, "m", "B", -1, True)
        add(8, "n", "A", 8 * HOUR - 1, None)
        add(8, "o", "B", 8 * HOUR, False)
        add(8, "p", "A", 8 * HOUR - 100, True)
        result = boundary_cohort(rows)
        bands = result["by_post_age_at_writing"]
        self.assertEqual(bands["4_to_under_8h"]["eligible_notes"], 8)
        self.assertEqual(bands["8_to_under_12h"]["eligible_notes"], 5)
        self.assertEqual(bands["8_to_under_12h"]["first_crh_by_72h"], 2)
        self.assertEqual(bands["4_to_under_8h"]["missing_status"], 1)
        self.assertEqual(
            bands["4_to_under_8h"]["fraction_bounds_with_missing"], [4 / 8, 5 / 8]
        )
        self.assertEqual(bands["12_to_under_24h"]["eligible_notes"], 1)
        matched = result["same_post_across_eight_hours"]
        self.assertEqual(matched["selected_posts"], 3)
        self.assertEqual(matched["missing_either_status"], 1)
        self.assertEqual(matched["eligible"]["posts"], 2)
        self.assertEqual(matched["balanced"]["only_earlier_crh"], 1)
        self.assertEqual(matched["balanced"]["only_later_crh"], 1)
        self.assertEqual(boundary_cohort(rows[::-1]), result)

    def test_archive_age_limit_defaults_to_eight_and_excludes_the_upper_endpoint(self):
        created = 1_700_000_000_000
        pid = str((created - 1288834974657) << 22)
        notes = [
            {
                "noteId": str(i),
                "tweetId": pid,
                "noteAuthorParticipantId": "w",
                "createdAtMillis": str(created + age),
                "summary": "Text https://example.org/",
                "classification": "MISINFORMED_OR_POTENTIALLY_MISLEADING",
            }
            for i, age in enumerate([8 * HOUR - 1, 8 * HOUR, 24 * HOUR - 1, 24 * HOUR])
        ]
        history = [
            {
                "noteId": n["noteId"],
                "createdAtMillis": n["createdAtMillis"],
                "firstNonNMRStatus": "",
                "timestampMillisOfFirstNonNMRStatus": "",
            }
            for n in notes
        ]
        params = notes, history, created, created + 25 * HOUR
        limited, _, _ = read_notes(*params)
        expanded, _, _ = read_notes(*params, max_post_age_ms=24 * HOUR)
        self.assertEqual([r.note for r in limited], ["0"])
        self.assertEqual([r.note for r in expanded], ["0", "1", "2"])
        all_rows, missing, _ = read_notes(
            notes,
            history[:1],
            created,
            created + 25 * HOUR,
            max_post_age_ms=24 * HOUR,
            include_missing=True,
        )
        self.assertEqual(missing, 2)
        self.assertEqual([n.helpful for n in all_rows], [False, None, None])
