from hashlib import sha256
from unittest import TestCase

from public_priority_replication import (
    before_first_decision,
    calibrate,
    compare,
    matched_seven_day_summary,
    new_sample,
    pair_posts,
    population,
)
from quality import snowflake_timestamp
from source_history import HOUR


class WriterReplicationTests(TestCase):
    def test_later_return_to_nmr_cannot_mask_a_prior_decisive_status(self):
        row = {"notes": [{"note": "a", "at": 10}, {"note": "b", "at": 40}]}
        history = {
            "createdAtMillis": "10",
            "currentStatus": "NMR",
            "firstNonNMRStatus": "CRH",
            "timestampMillisOfFirstNonNMRStatus": "20",
            "timestampMillisOfCurrentStatus": "60",
            "timestampMillisOfMostRecentStatusChange": "30",
        }
        self.assertFalse(before_first_decision(row, {"a": history}, 60))
        row["notes"][1]["at"] = 15
        self.assertTrue(before_first_decision(row, {"a": history}, 60))
        self.assertIsNone(before_first_decision(row, {"a": history}, 14))
        history["timestampMillisOfMostRecentStatusChange"] = "5"
        self.assertIsNone(before_first_decision(row, {"a": history}, 60))

    def test_first_distinct_writer_is_selected_before_reading_status(self):
        post = "2100000000000000000"
        at = round(snowflake_timestamp(post) * 1000)
        bounds = (at - 1, at, at, at + 9 * HOUR)

        def raw(n, writer, delay):
            return {
                "tweetId": post,
                "noteId": str(n),
                "noteAuthorParticipantId": writer,
                "createdAtMillis": str(at + delay),
                "classification": "MISINFORMED_OR_POTENTIALLY_MISLEADING",
                "summary": "An exact supporting record https://example.org/x",
            }

        cohort = {post: {"note": "1", "at": at}}
        rows, counts = population(
            [
                raw(3, "B", 8000),
                raw(2, "A", 1000),
                raw(1, "A", 0),
                raw(0, "C", 8 * HOUR),
                raw(4, "X", 3),
            ],
            {"A", "B", "C"},
            bounds,
            cohort,
        )
        self.assertEqual(counts["canonical_multi"], 1)
        self.assertEqual([n["note"] for n in rows[0]["notes"]], ["1", "3"])
        self.assertTrue(rows[0]["same_text"])
        self.assertEqual(
            new_sample(rows, at, [], {sha256(post.encode()).hexdigest()}, 1), ([], 0)
        )
        with self.assertRaises(ValueError):
            population([raw(9, "A", 0)], {"A"}, bounds, cohort)

    def test_paired_writers_and_unknown_status_differences(self):
        def row(n, writers):
            return {"post": str(n), "notes": [{"writer": s} for s in writers]}

        rows = [row(i, "AB") for i in (1, 4, 5, 7)] + [row(2, "BA")]
        pairs = pair_posts(rows, True)
        self.assertEqual(
            [(a["post"], b["post"]) for a, b in pairs], [("1", "4"), ("5", "7")]
        )
        tags = {"1": "low", "4": "high", "5": "low"}
        scores = {"low": 0.1, "high": 0.2}
        labels = {
            p: {"at_seven_days": v}
            for p, v in (
                ("1", [True, False]),
                ("4", [False, True]),
                ("5", [None, False]),
                ("7", [True, True]),
            )
        }
        result = compare(pairs, scores, tags, labels, {"low": 0.2, "high": 0.1})
        e = result["endpoints"]["at_seven_days"]
        self.assertEqual(
            (
                e["complete_slots"],
                e["loss_first"],
                e["gain_second"],
                e["writers_favor_opposite_posts"],
            ),
            (1, 1, 1, 1),
        )
        self.assertEqual((e["net_low_first"], e["net_high_first"]), (-1, -1))
        alt = result["new_fit_vs_original"]["at_seven_days"]
        self.assertEqual(
            (
                alt["four_known"]["challenger_first"],
                alt["four_known"]["challenger_second"],
            ),
            (1, 0),
        )
        self.assertEqual(alt["first"]["net_upper"], 1)
        result["unpaired"] = 1
        summary = matched_seven_day_summary(
            {"period": {"posts": 5, "rankings": {"same_ordered_writers": result}}}
        )["period"]
        self.assertEqual((summary["paired_slots"], summary["four_known_slots"]), (2, 1))
        self.assertEqual(summary["fifo_crh"], [1, 0])
        self.assertEqual(summary["reader_ranked_crh"], [0, 1])
        self.assertEqual(summary["refit_crh"], [1, 0])
        self.assertEqual(
            summary["ranked_minus_fifo_bounds_all_slots"], [[-1, -1], [1, 1]]
        )

    def test_week_fit_counts_each_post_once_and_requires_mature_distinct_writers(self):
        rows = []
        records = {}
        tags = {}
        for i in range(32):
            pid = str(i)
            tags[pid] = "quantity" if i < 30 else "event"
            notes = [{"writer": name, "at": 1, "note": name + pid} for name in "ab"]
            rows.append({"post": pid, "notes": notes})
            for n in notes:
                positive = i < 30 and n["writer"] == "a"
                records[n["note"]] = {
                    "createdAtMillis": "1",
                    "currentStatus": "CRH" if positive else "NMR",
                    "firstNonNMRStatus": "CRH" if positive else "",
                    "timestampMillisOfFirstNonNMRStatus": "5" if positive else "",
                    "timestampMillisOfCurrentStatus": "100",
                    "timestampMillisOfMostRecentStatusChange": "5" if positive else "",
                }
        del records["a31"]
        s = {
            "rows": rows,
            "holdout_start": 300 * HOUR,
            "fit": "v1",
            "model": "m",
            "rule": "two",
            "snapshot": "2026-12-06",
            "prior_posts": 20,
        }
        fit = calibrate(s, tags, records)
        self.assertEqual(fit["known_posts"], 31)
        self.assertAlmostEqual(fit["pooled"], 15 / 31)
        self.assertGreater(fit["weights"]["quantity"], fit["weights"]["event"])
        for notes in (
            [
                {"writer": "a", "at": 0, "note": "z"},
                {"writer": "a", "at": 1, "note": "x"},
            ],
            [
                {"writer": "a", "at": 0, "note": "z"},
                {"writer": "b", "at": 84 * HOUR, "note": "x"},
            ],
        ):
            with self.assertRaises(ValueError):
                calibrate(dict(s, rows=[{"post": "z", "notes": notes}]), {}, records)
