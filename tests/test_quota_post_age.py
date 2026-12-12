import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

import compete
import public_quota
from data_models import Post, PostWithContext


class QuotaPostAgeTests(TestCase):
    def test_age_is_checked_before_classifying_and_measured_growth_orders_ties(self):
        now = 1700000000
        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        compete.initialize(db)
        compete.save(db, "public_max_post_age_hours", 4)
        posts = []
        for pid, age, first, current in [
            ("growing", 3600, 100, 1200),
            ("flat", 3600, 10000, 10020),
            ("on_boundary", 14400, 5000, 6000),
        ]:
            posts.append(PostWithContext(post=Post(
                post_id=pid, author_id="a", text="example", media=[],
                created_at=datetime.fromtimestamp(now - age, UTC), impression_count=current,
            )))
            db.execute(
                """INSERT INTO public_feed_impressions(post,seen_at,created,impressions)
                   VALUES(?,?,?,?)""", (pid, now - 600, now - age, first),
            )
        with patch.object(public_quota, "classify", return_value=[2, 2]) as classify:
            selected = public_quota.candidates(
                db, posts, "model", now, Path("unused"), open_quota_fallback=True,
            )
        self.assertEqual({p.post.post_id for p in classify.call_args.args[0]}, {"growing", "flat"})
        self.assertEqual([p.post.post_id for p in selected], ["growing", "flat"])
        compete.save(db, "public_max_post_age_hours", 0)
        self.assertEqual(public_quota.post_age_limit(db), public_quota.HORIZON)

    def test_twelve_hour_window_prefers_younger_bands_at_equal_level(self):
        from rising_posts import Pace
        now = 1700000000
        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        compete.initialize(db)
        compete.save(db, "public_max_post_age_hours", 12)
        posts = [PostWithContext(post=Post(
            post_id=str(age), author_id="a", text="example", media=[],
            created_at=datetime.fromtimestamp(now - age, UTC), impression_count=age,
        )) for age in (43200, 28800, 14400, 14399)]
        pace = {p.post.post_id: Pace("rising", i, i) for i, p in enumerate(reversed(posts))}
        with patch.object(public_quota, "classify", return_value=[2] * 3):
            selected = public_quota.candidates(
                db, posts, "model", now, Path("unused"), pace=pace, open_quota_fallback=True,
            )
        self.assertEqual([p.post.post_id for p in selected], ["14399", "14400", "28800"])
