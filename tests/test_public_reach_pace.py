import sqlite3
from datetime import UTC, datetime
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import compete
import public_reach_pace as pace


class ReachPaceTest(TestCase):
    def test_early_reach_matches_across_threshold_and_compares_additional_impressions(
        self,
    ):
        def row(pid, created, age, count):
            return {
                "post": pid,
                "created": created,
                "seen_at": created + age,
                "impressions": count,
            }

        rows = [
            row("hot", 0, 3600, 100000),
            row("same_band", 10, 3600, 150000),
            row("older_at_arrival", 20, 5500, 20000),
            row("nearby", 30, 3900, 99000),
        ]
        pairs = pace.pair_posts(rows, threshold=True)
        self.assertEqual(
            pairs, [{"posts": ["hot", "nearby"], "high": "hot", "below": "nearby"}]
        )
        plan = {
            "comparison": "threshold",
            "rows": rows,
            "pairs": {"early": pairs},
            "sizes": {"early": len(rows)},
            "frozen": 36000,
        }
        counts = {
            "hot": {"at": 36000, "count": 199999},
            "nearby": {"at": 36000, "count": 199000},
        }
        known = pace.assess(plan, counts)["groups"]["early"]
        self.assertEqual(
            (known["high_picks_gaining_100k"], known["only_below_gained_100k"]), (0, 1)
        )
        del counts["hot"]
        missing = pace.assess(plan, counts)["groups"]["early"]
        self.assertEqual(missing["complete_pairs"], 0)
        self.assertEqual(missing["bounds_on_extra_100k_hits_across_all_pairs"], [-1, 0])

    def test_choices_are_frozen_and_missing_counts_have_bounds(self):
        rows = [
            {"post": "a", "created": 0, "seen_at": 600, "impressions": 2000},
            {"post": "b", "created": 10, "seen_at": 3000, "impressions": 3000},
            {"post": "c", "created": 1000, "seen_at": 6000, "impressions": 4000},
        ]
        pairs = pace.pair_posts(rows)
        self.assertEqual(pairs, [{"posts": ["a", "b"], "volume": "b", "pace": "a"}])
        plan = {
            "rows": rows,
            "sizes": {"one": 3},
            "pairs": {"one": pairs},
            "frozen": 36000,
        }
        counts = {
            "a": {"at": 36000, "count": 102000},
            "b": {"at": 36000, "count": 4000},
        }
        group = pace.assess(plan, counts)["groups"]["one"]
        self.assertEqual(
            (
                group["known_switches"],
                group["unpaired"],
                group["bounds_on_extra_100k_hits_across_all_pairs"],
            ),
            (1, 1, [1, 1]),
        )
        counts["b"]["count"] = 100  # A counter decrease is unknown.
        result = pace.assess(plan, counts)
        self.assertEqual(
            result["groups"]["one"]["bounds_on_extra_100k_hits_across_all_pairs"],
            [0, 1],
        )
        self.assertEqual(result["exclusions"]["counter_decreased"], 1)

    def test_public_lookup_requires_an_unedited_identifier_and_numeric_count(self):
        def post(pid, edits, count):
            return {
                "id": pid,
                "edit_history_tweet_ids": edits,
                "public_metrics": {"impression_count": count},
            }

        page = {
            "data": [
                post("a", ["a"], 5),
                post("b", ["a", "b"], 40),
                post("c", ["c"], False),
            ]
        }
        with patch.object(pace, "run_xurl", return_value=page):
            self.assertEqual(set(pace.current_counts(["a", "b", "c"])), {"a"})
        page["data"].append(post("a", ["a"], 5))
        with (
            patch.object(pace, "run_xurl", return_value=page),
            self.assertRaises(ValueError),
        ):
            pace.current_counts(["a", "b", "c"])

    def test_live_windows_preserve_the_first_reading_and_missing_denominators(self):
        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        compete.initialize(db)
        first = 3600
        inputs = {
            "recent": 5000,
            "average": 40000,
            "off_page": 5000,
            "queued": 5000,
            "too_late": 5000,
        }
        posts = {}
        for pid, count in inputs.items():
            seen = pace.FRESH - 300 if pid == "too_late" else first
            db.execute(
                "INSERT INTO public_feed_impressions VALUES(?,?,0,?)",
                (pid, seen, count),
            )
            posts[pid] = SimpleNamespace(
                post=SimpleNamespace(
                    post_id=pid,
                    impression_count=count,
                    created_at=datetime.fromtimestamp(0, UTC),
                )
            )
        db.execute(
            "INSERT INTO submissions(mode,post,stage,at) VALUES('public','queued','ready',?)",
            (first + 1,),
        )
        pace.observe(db, list(posts.values()), first)
        posts["recent"].post.impression_count = 15000
        posts["average"].post.impression_count = 41000
        subset = [posts[p] for p in ("recent", "average", "queued")]
        pace.observe(db, subset, first + 599)
        self.assertEqual(
            db.execute("SELECT count(*) FROM public_reach_readings").fetchone()[0], 0
        )
        pace.observe(db, subset, first + 600)
        posts["recent"].post.impression_count = 51000
        pace.observe(db, subset, first + 601)
        self.assertEqual(
            db.execute(
                "SELECT impressions FROM public_reach_readings WHERE post='recent'"
            ).fetchone()[0],
            15000,
        )
        pending = pace.forecasts(db, 100000, 200000, first + 601)["periods"][
            "before_scoring"
        ]
        self.assertEqual(pending["forecasts"]["recent_only"]["awaiting_four_hours"], 1)
        self.assertEqual(pending["forecasts"]["average_only"]["awaiting_four_hours"], 1)
        self.assertEqual(pending["intake"]["arrivals"], 4)
        self.assertEqual(pending["intake"]["already_queued"], 1)
        posts["recent"].post.impression_count = 110000
        pace.observe(db, [posts["recent"]], pace.FRESH)
        pace.observe(db, [posts["average"]], pace.FRESH + 600)
        result = pace.forecasts(db, 100000, 200000, pace.FRESH + 601)["periods"][
            "before_scoring"
        ]
        previous = pace.forecasts(db, 100000, 200000, first + 601)["periods"][
            "before_scoring"
        ]
        self.assertEqual(previous, pending)
        self.assertEqual(result["intake"]["missed_repeat"], 1)
        self.assertEqual(result["forecasts"]["recent_only"]["observed_high"], 1)
        self.assertEqual(
            result["forecasts"]["average_only"]["missing_four_hour_reading"], 1
        )
