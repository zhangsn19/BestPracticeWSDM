import sqlite3
import unittest
from datetime import UTC, datetime
from types import SimpleNamespace

import rising_posts


class RisingPostsTests(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        self.now = 100000
        self.limit = 4 * 3600

    def post(self, pid, age, count):
        created = datetime.fromtimestamp(self.now - age, UTC)
        return SimpleNamespace(post=SimpleNamespace(post_id=pid, created_at=created, impression_count=count))

    def test_deadline(self):
        for age, eligible in [(-1, False), (0, True), (14399, True), (14400, False), (86400, False)]:
            self.assertEqual(rising_posts.fresh(self.post("a", age, 1), self.now, self.limit), eligible)

    def test_short_signal_requires_separate_samples_and_ignores_counter_resets(self):
        posts = [self.post("a", 1200, 1000)]
        for offset, count in ((-210, 1000), (-110, 1020), (0, 1240)):
            posts[0].post.impression_count = count
            rising_posts.observe(self.db, posts, self.now + offset)
        pace = rising_posts.measure(self.db, posts, self.now, self.limit)["a"]
        self.assertEqual(pace.state, "unknown")
        self.assertEqual(pace.recent_rate, 7200)
        self.assertGreater(pace.acceleration, .5)
        posts[0].post.impression_count = 10
        rising_posts.observe(self.db, posts, self.now + 100)
        self.assertIsNone(rising_posts.measure(self.db, posts, self.now + 100, self.limit)["a"].recent_rate)

    def test_growth_and_recency_outweigh_total(self):
        posts = [self.post("flat", 7200, 1000000), self.post("young", 1800, 5000),
                 self.post("older", 10800, 5000)]
        rising_posts.observe(self.db, posts, self.now - 300)
        for item in posts[1:]:
            item.post.impression_count += 3000
        rising_posts.observe(self.db, posts, self.now)
        pace = rising_posts.measure(self.db, posts, self.now, self.limit)
        self.assertEqual(pace["young"].per_hour, 36000)
        self.assertEqual(pace["flat"].state, "flat")
        self.assertEqual(sorted(pace, key=lambda pid: pace[pid].key, reverse=True), ["young", "older", "flat"])

    def test_missing_reset_and_single_readings_are_unconfirmed(self):
        posts = [self.post("missing", 1000, None), self.post("reset", 1000, 100)]
        rising_posts.observe(self.db, posts, self.now - 360)
        posts[1].post.impression_count = 20
        posts.append(self.post("new", 0, 500))
        rising_posts.observe(self.db, posts, self.now)
        pace = rising_posts.measure(self.db, posts, self.now, self.limit)
        self.assertTrue(all(v.state == "unknown" for v in pace.values()))
        self.assertEqual(pace["missing"].priority, 0)
        self.assertEqual(pace["new"].priority, 500)
