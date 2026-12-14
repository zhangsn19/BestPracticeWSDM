"""Short-lived public feed observations for research priority."""
from collections import defaultdict
from dataclasses import dataclass


@dataclass(frozen=True)
class Pace:
    state: str
    per_hour: float
    priority: float
    recent_rate: float | None = None
    acceleration: float = 0.0

    @property
    def key(self):
        return self.priority, self.state == "rising"


def fresh(candidate, now, horizon):
    return 0 <= now - candidate.post.created_at.timestamp() < horizon


def observe(db, posts, now):
    # One reading per minute per post, even while the submission quota is full.
    with db:
        db.execute("""CREATE TABLE IF NOT EXISTS post_pace_samples(
            post TEXT, minute INTEGER, observed REAL, impressions INTEGER,
            PRIMARY KEY(post, minute))""")
        db.execute("DELETE FROM post_pace_samples WHERE observed < ?", (now - 1200,))
        db.executemany(
            "INSERT OR IGNORE INTO post_pace_samples VALUES(?,?,?,?)",
            [(p.post.post_id, int(now // 60), now, p.post.impression_count) for p in posts
             if p.post.impression_count is not None and p.post.impression_count >= 0],
        )


def measure(db, posts, now, horizon):
    history = defaultdict(list)
    for pid, at, count in db.execute(
        "SELECT post,observed,impressions FROM post_pace_samples WHERE observed BETWEEN ? AND ? ORDER BY observed",
        (now - 1200, now),
    ):
        readings = history[pid]
        if readings and count < readings[-1][1]:
            readings.clear()
        readings.append((at, count))
    result = {}
    for item in posts:
        post = item.post
        readings = history[post.post_id]
        age = now - post.created_at.timestamp()
        state = "unknown"
        rate = max(0, post.impression_count or 0) * 3600 / max(age, 900)
        recent_rate, acceleration = None, 0.0
        if readings and post.impression_count is not None:
            latest, count = readings[-1]
            # Short samples are a ranking signal only. Never promote them to a verified 5m rate.
            if now - latest <= 120 and count == post.impression_count and latest - readings[0][0] >= 90:
                at, previous = next(r for r in reversed(readings) if latest - r[0] >= 90)
                recent_rate = (count - previous) * 3600 / (latest - at)
                if at - readings[0][0] >= 90:
                    baseline = (previous - readings[0][1]) * 3600 / (at - readings[0][0])
                    acceleration = max(0, (recent_rate - baseline) / (recent_rate + baseline + 1000))
            if now - latest <= 120 and latest - readings[0][0] >= 300:
                at, previous = next(r for r in reversed(readings) if latest - r[0] >= 300)
                rate = (count - previous) * 3600 / (latest - at)
                state = "rising" if rate > 0 else "flat"
        confidence = 0.25 if state == "unknown" else 1.0
        result[post.post_id] = Pace(state, rate, confidence * rate * max(0, 1 - age / horizon),
                                    recent_rate, acceleration)
    return result
