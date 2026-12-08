"""Measure gaps in public feed polling and the ages of posts first observed after each gap."""

from bisect import bisect_left
from collections import Counter
from datetime import datetime
from statistics import median


def report(db, events, now, *, hours=24):
    since = now - hours * 3600
    polls = set()
    for event in events:
        if event.get("event") != "public_page":
            continue
        try:
            stamp = datetime.fromisoformat(event["at"])
        except (KeyError, ValueError, TypeError):
            continue
        if stamp.tzinfo and stamp.timestamp() <= now:
            polls.add(stamp.timestamp())
    times = sorted(polls)
    offset = bisect_left(times, since)
    last = times[-1] if times else None
    # A logged page is a completed batch. Its first observation can precede completion.
    arrivals = list(
        db.execute(
            """SELECT seen_at,created,impressions FROM public_feed_impressions
        WHERE seen_at>? AND seen_at<=?""",
            (since, now),
        )
    )
    overage = list(
        db.execute(
            """SELECT seen_at,created FROM public_overage_observations
        WHERE seen_at>? AND seen_at<=? AND on_audit_start=0""",
            (since, now),
        )
    )
    durations = []
    long_gaps = []
    for i in range(max(1, offset), len(times)):
        lower, upper = times[i - 1 : i + 1]
        if lower < since:
            continue
        seconds = upper - lower
        durations.append(seconds)
        if seconds >= 15 * 60:
            long_gaps.append((lower, upper))
    starts = [lower for lower, _ in long_gaps]
    after = Counter()

    def in_gap(at):
        i = bisect_left(starts, at) - 1
        return i >= 0 and at <= long_gaps[i][1]

    for seen, created, impressions in arrivals:
        if in_gap(seen) and 0 <= seen - created < 8 * 3600:
            after["under_8h"] += 1
            if (
                seen - created < 4 * 3600
                and impressions is not None
                and impressions >= 100_000
            ):
                after["under_4h_100k_impressions"] += 1
    for seen, created in overage:
        if in_gap(seen) and seen - created >= 8 * 3600:
            after["aged_out_at_first_observation"] += 1
    return {
        "lookback_hours": hours,
        "completed_pages_in_window": len(times) - offset,
        "complete_intervals": len(durations),
        "seconds_since_last_completed_page": None
        if last is None
        else round(now - last, 1),
        "median_interval_seconds": round(median(durations), 1) if durations else None,
        "max_interval_seconds": round(max(durations), 1) if durations else None,
        "intervals_at_least_15_minutes": len(long_gaps),
        "first_observations_during_long_intervals": dict(after),
        "limits": "Intervals use completed public pages. Research, feed waits and host sleep can all extend an interval. Only posts returned by X can be counted.",
    }
