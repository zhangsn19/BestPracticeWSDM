import sqlite3
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import compete
import public_fresh_reach as reach
import public_reach_monitor as monitor


class PublishedReachMonitorTest(TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        self.published = 1796700000
        self.nid = str((self.published * 1000 - 1288834974657) << 22)
        self.db.execute("""CREATE TABLE published_post_impressions(
            note_id TEXT, hours INTEGER, observed REAL, impressions INTEGER, PRIMARY KEY(note_id,hours))""")
        self.db.execute(
            "INSERT INTO published_post_impressions VALUES('historical',0,11,22)"
        )
        compete.initialize(self.db)
        with self.db:
            self.db.execute(
                "INSERT INTO state VALUES('published_reach_since',?)",
                (self.published - 1,),
            )
            self.db.execute(
                """INSERT INTO submissions(mode,post,stage,note_id)
                VALUES('public','target','confirmed',?)""",
                (self.nid,),
            )

    def sample(self, age, result, *, duration=1, error=None):
        start = self.published + age
        with (
            patch.object(
                monitor.time, "time", side_effect=[start, start, start + duration]
            ),
            patch.object(
                monitor, "current_counts", return_value=result, side_effect=error
            ) as lookup,
        ):
            outcome = monitor.sample(self.db, compete.http_status)
        return outcome, lookup.call_count

    def test_off_feed_missing_retry_restart_and_duplicates(self):
        self.assertEqual(
            self.db.execute(
                "SELECT source,requested FROM published_post_impressions"
            ).fetchone(),
            ("feed", None),
        )
        self.assertEqual(self.sample(5, {}), ({"no_matching_count": 1}, 1))
        self.assertEqual(self.sample(30, {}), (None, 0))
        first = {"target": {"count": 0, "at": self.published + 81}}
        self.assertEqual(self.sample(80, first), ({"saved": 1}, 1))
        self.assertEqual(self.sample(200, {}), (None, 0))
        later = {"target": {"count": 105000, "at": self.published + 14401}}
        self.assertEqual(self.sample(14400, later), ({"saved": 1}, 1))
        report = reach.after_publication(
            self.db, self.published - 1, self.published + 20000, self.published + 14500
        )
        self.assertEqual(
            report["periods"]["scoring_window"]["median_impression_gain"], 105000
        )
        self.assertEqual(
            report["direct_lookups_by_note_age_hours"]["0"]["no_matching_count"],
            {"attempts": 1, "notes": 1},
        )
        self.assertEqual(
            list(
                self.db.execute(
                    """SELECT hours,observed-requested,source FROM published_post_impressions
                         WHERE note_id=? ORDER BY hours""",
                    (self.nid,),
                )
            ),
            [(0, 1, "post_lookup"), (4, 1, "post_lookup")],
        )

    def test_no_late_baseline_and_account_retry_on_429(self):
        self.assertEqual(
            self.sample(
                599, {"target": {"count": 123, "at": self.published + 600}}, duration=2
            ),
            ({"outside_window": 1}, 1),
        )
        self.assertEqual(self.sample(1000, {}), (None, 0))
        self.assertEqual(
            self.sample(14400, {}, error=RuntimeError("HTTP 429")),
            ({"rate_limited": 1}, 1),
        )
        self.assertEqual(self.sample(14500, {}), (None, 0))
        self.assertEqual(
            self.db.execute(
                "SELECT count(*) FROM published_post_impressions WHERE note_id=?",
                (self.nid,),
            ).fetchone()[0],
            0,
        )

    def test_feed_request_spanning_publication_or_followup_does_not_fill_window(self):
        post = SimpleNamespace(
            post=SimpleNamespace(post_id="target", impression_count=300)
        )
        reach.observe_published(self.db, [post], self.published + 1, self.published - 1)
        reach.observe_published(
            self.db, [post], self.published + 14401, self.published + 14399
        )
        self.assertFalse(
            self.db.execute(
                "SELECT 1 FROM published_post_impressions WHERE note_id=?", (self.nid,)
            ).fetchone()
        )
        reach.observe_published(
            self.db, [post], self.published + 14402, self.published + 14400
        )
        self.assertEqual(self.sample(14450, {}), (None, 0))
