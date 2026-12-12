"""Compare time-stamped pre-submission reach signals with exact-text, complete-day ballots."""

from collections import Counter
from itertools import combinations
from statistics import median

from quality import snowflake_timestamp


def agreement(rows, signal):
    complete = [(r[signal], r["votes"]) for r in rows if signal in r]
    counts = Counter()
    for (x, a), (y, b) in combinations(complete, 2):
        if x == y or a == b:
            counts["tied_signal_or_outcome"] += 1
        elif (x > y) == (a > b):
            counts["concordant"] += 1
        else:
            counts["discordant"] += 1
    return dict(notes=len(complete), **counts)


def calibration(db, first_day):
    rows = []
    missing = Counter()
    tables = {
        r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")
    }
    if not {"submissions", "public_feed_impressions"} <= tables:
        return {}
    for nid, post, exact, seen, born, impressions in db.execute("""
        SELECT s.note_id, s.post, s.draft_digest=s.receipt_digest, i.seen_at, i.created, i.impressions
        FROM submissions s LEFT JOIN public_feed_impressions i USING(post)
        WHERE s.mode='public' AND s.stage='confirmed' ORDER BY s.note_id"""):
        if not exact or not nid or not nid.isascii() or not nid.isdecimal():
            missing["unmatched_publication"] += 1
            continue
        if type(first_day.get(nid)) is not int or first_day[nid] < 0:
            missing["without_complete_first_day"] += 1
            continue
        sent = snowflake_timestamp(nid)
        row = {
            "votes": first_day[nid],
            "lag_hours": (sent - snowflake_timestamp(post)) / 3600,
        }
        rows.append(row)
        if "public_quota_reach_shadow" in tables:
            offer = db.execute(
                """SELECT growth_hour FROM public_quota_reach_shadow
                WHERE post=? AND observed<=?""",
                (post, sent),
            ).fetchone()
            if offer and offer[0] is not None:
                row["growth_at_first_quota_offer"] = offer[0]
        if (
            seen is None
            or born is None
            or not born < seen <= sent
            or impressions is None
            or impressions < 0
        ):
            missing["without_prepublication_intake"] += 1
            continue
        row["initial_impressions"] = impressions
        row["average_impressions_per_hour"] = 3600 * impressions / (seen - born)
        if "public_reach_readings" in tables:
            latest = db.execute(
                """SELECT observed,impressions FROM public_reach_readings
                WHERE post=? AND observed>=? AND observed<=? ORDER BY observed DESC,landmark LIMIT 1""",
                (post, seen + 600, sent),
            ).fetchone()
            if latest and latest[1] >= impressions:
                row["measured_growth_per_hour"] = (
                    3600 * (latest[1] - impressions) / (latest[0] - seen)
                )
    groups = {}
    for name, items in (
        ("all", rows),
        ("submitted_under_four_hours", [r for r in rows if 0 <= r["lag_hours"] < 4]),
    ):
        votes = [r["votes"] for r in items]
        groups[name] = {
            "notes": len(items),
            "zero": votes.count(0),
            "ten": sum(n >= 10 for n in votes),
            "median_votes": median(votes) if votes else None,
            "signals": {
                k: agreement(items, k)
                for k in (
                    "initial_impressions",
                    "average_impressions_per_hour",
                    "measured_growth_per_hour",
                    "growth_at_first_quota_offer",
                )
            },
        }
    offers = []
    if "public_quota_reach_shadow" in tables:
        offers = [
            {
                "selected_at_first_offer": bool(picked),
                "posts": n,
                "measurable_growth": measured,
                "contested_pool": contested,
            }
            for picked, n, measured, contested in db.execute("""
            SELECT selected,COUNT(*),COUNT(growth_hour),SUM(pool_size>1)
            FROM public_quota_reach_shadow GROUP BY selected ORDER BY selected""")
        ]
    return {
        "unavailable": dict(missing),
        "groups": groups,
        "first_open_quota_offers": offers,
    }
