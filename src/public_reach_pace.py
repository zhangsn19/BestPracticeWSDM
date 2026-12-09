"""Test first-observation research priorities against subsequent original-post impressions."""

import argparse
import json
import sqlite3
import time
from collections import Counter, defaultdict
from contextlib import closing
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from statistics import median
from urllib.parse import urlencode

from cnapi.xurl_util import check_xurl_ready, run_xurl
from public_fresh_reach import FRESH, HIGH, intake_signal
from research_plan import save_plan

HOUR = 3600


def pair_posts(rows, *, threshold=False):
    """Match without replacement on both creation and first-observation time."""
    remaining = sorted(rows, key=lambda r: (r["created"], r["seen_at"], r["post"]))
    pairs = []
    while remaining:
        first = remaining.pop(0)
        nearest = None
        for idx, other in enumerate(remaining):
            dc = other["created"] - first["created"]
            if dc > HOUR:
                break
            if threshold:
                age_gap = (other["seen_at"] - first["seen_at"]) - dc
                same_band = (first["impressions"] >= HIGH) == (
                    other["impressions"] >= HIGH
                )
                if same_band or abs(age_gap) > HOUR / 2:
                    continue
            ds = abs(other["seen_at"] - first["seen_at"])
            if ds <= HOUR:
                key = (max(dc, ds), dc + ds, idx)
                if nearest is None or key < nearest:
                    nearest = key
        if nearest is None:
            continue
        other = remaining.pop(nearest[-1])
        choices = sorted([first, other], key=lambda r: (r["seen_at"], r["post"]))
        ids = [r["post"] for r in choices]
        if threshold:
            low, high = sorted(choices, key=lambda r: r["impressions"])
            pairs.append({"posts": ids, "below": low["post"], "high": high["post"]})
            continue
        volume = max(choices, key=lambda r: r["impressions"])
        pace = max(
            choices, key=lambda r: r["impressions"] / (r["seen_at"] - r["created"])
        )
        pairs.append(
            {
                "posts": ids,
                "volume": volume["post"],
                "pace": pace["post"],
            }
        )
    return pairs


def freeze(db, now, *, threshold=False, excluded=()):
    rows = [
        dict(r)
        for r in db.execute(
            """SELECT post,created,seen_at,impressions FROM public_feed_impressions
           WHERE seen_at>created AND seen_at-created<? AND impressions>=0 AND (? OR impressions<?)
           AND created<=? AND created>? ORDER BY created,seen_at,post""",
            (FRESH, threshold, HIGH, now - 8 * HOUR, now - 40 * HOUR),
        )
    ]
    rows = [r for r in rows if r["post"] not in excluded]
    half = len(rows) // 2
    return {
        "frozen": now,
        "comparison": "threshold" if threshold else "pace",
        "rows": rows,
        "pairs": {
            "earlier": pair_posts(rows[:half], threshold=threshold),
            "later": pair_posts(rows[half:], threshold=threshold),
        },
        "sizes": {"earlier": half, "later": len(rows) - half},
    }


def current_counts(ids):
    values = {}
    for offset in range(0, len(ids), 100):
        batch = ids[offset : offset + 100]
        params = {
            "ids": ",".join(batch),
            "tweet.fields": "public_metrics,edit_history_tweet_ids,withheld",
        }
        page = run_xurl(["xurl", "/2/tweets?" + urlencode(params)], timeout=30)
        measured = time.time()
        if not (page.get("data") or page.get("errors")):
            raise ValueError("Missing X post-lookup result")
        returned = set()
        for post in page.get("data", []):
            pid = post["id"]
            if pid not in batch or pid in returned:
                raise ValueError("Unexpected or duplicate X post")
            returned.add(pid)
            count = (post.get("public_metrics") or {}).get("impression_count")
            if (
                not post.get("withheld")
                and post.get("edit_history_tweet_ids") == [pid]
                and type(count) is int
                and count >= 0
            ):
                values[pid] = {"count": count, "at": measured}
    return values


def assess(plan, values):
    threshold = plan.get("comparison", "pace") == "threshold"
    baseline, alternative = ("below", "high") if threshold else ("volume", "pace")
    rows = {r["post"]: r for r in plan["rows"]}
    deltas = {}
    excluded = Counter()
    for pid, r in rows.items():
        observation = values.get(pid)
        if observation is None:
            excluded["no_matching_unedited_count"] += 1
        elif not 8 * HOUR <= observation["at"] - r["created"] < 40 * HOUR:
            excluded["outside_followup_age"] += 1
        elif observation["count"] < r["impressions"]:
            excluded["counter_decreased"] += 1
        else:
            deltas[pid] = observation["count"] - r["impressions"]
    # The pace forecast uses only what was known when the post first entered the feed.
    # Include unmatched posts when measuring exposure per flagged candidate.
    forecast_groups = {}
    ordered = plan["rows"]
    offset = 0
    if not threshold:
        for period, size in plan["sizes"].items():
            cells = defaultdict(Counter)
            for r in ordered[offset:offset + size]:
                label = intake_signal(r["impressions"], r["seen_at"] - r["created"])
                c = cells[label]
                c["arrivals"] += 1
                gain = deltas.get(r["post"])
                if gain is None:
                    c["missing"] += 1
                else:
                    c["observed"] += 1
                    c["gained_100k"] += gain >= HIGH
            offset += size
            forecast_groups[period] = dict(cells)
        if offset != len(ordered):
            raise ValueError("Period sizes must cover all frozen arrivals")
    groups = {}
    for name, pairs in plan["pairs"].items():
        c = Counter()
        changes = []
        lower = upper = 0
        for pair in pairs:
            a, b = pair[baseline], pair[alternative]
            p, q = pair["posts"]
            aligned = True
            if p in deltas and q in deltas:
                elapsed_diff = values[p]["at"] - values[q]["at"]
                aligned = all(
                    abs(elapsed_diff - (rows[p][k] - rows[q][k])) <= HOUR
                    for k in ("created", "seen_at")
                )
            va = deltas.get(a) if aligned else None
            vb = deltas.get(b) if aligned else None
            if a != b:
                c["switches"] += 1
                lower += int(vb >= HIGH if vb is not None else False) - int(
                    va >= HIGH if va is not None else True
                )
                upper += int(vb >= HIGH if vb is not None else True) - int(
                    va >= HIGH if va is not None else False
                )
            if not aligned or p not in deltas or q not in deltas:
                c["incomplete_pairs"] += 1
                continue
            c["complete_pairs"] += 1
            c[f"{baseline}_picks_gaining_100k"] += va >= HIGH
            c[f"{alternative}_picks_gaining_100k"] += vb >= HIGH
            if a != b:
                changes.append(vb - va)
                c[f"{alternative}_wins_on_gain"] += vb > va
                c[f"{baseline}_wins_on_gain"] += va > vb
                c["ties_on_gain"] += va == vb
                if threshold:
                    c["only_high_gained_100k"] += vb >= HIGH > va
                    c["only_below_gained_100k"] += va >= HIGH > vb
        groups[name] = {
            "eligible": plan["sizes"][name],
            "pairs": len(pairs),
            "unpaired": plan["sizes"][name] - 2 * len(pairs),
            "complete_pairs": 0,
            "incomplete_pairs": 0,
            "switches": 0,
            f"{baseline}_picks_gaining_100k": 0,
            f"{alternative}_picks_gaining_100k": 0,
            f"{alternative}_wins_on_gain": 0,
            f"{baseline}_wins_on_gain": 0,
            "ties_on_gain": 0,
            **c,
            "known_switches": len(changes),
            "median_gain_difference_on_known_switches": median(changes)
            if changes
            else None,
            "bounds_on_extra_100k_hits_across_all_pairs": [lower, upper],
        }
    return {
        "frozen_utc": datetime.fromtimestamp(plan["frozen"], UTC).isoformat(),
        "eligible_posts": len(rows),
        "known_followup": len(deltas),
        "exclusions": dict(excluded),
        "groups": groups,
        **({
            "intake_forecast": forecast_groups,
            "intake_rule": "Among arrivals below 100,000 impressions, pace projects the first count at its lifetime rate to age four hours. Volume flags a first count of at least 50,000. Each cell counts all arrivals and subsequent gains of at least 100,000 by post age 8–40 hours.",
        } if not threshold else {}),
        "endpoint": "At least 100,000 additional original-post impressions between feed arrival and a lookup at post age 8–40 hours. Each disjoint pair has first-observation times and creation times within one hour.",
        "limits": (
            "Initial post ages differ by at most 30 minutes. One post in each pair already had "
            "100,000 impressions. Matching covers a subset of the feed and leaves content and "
            "author differences uncontrolled. Additional impressions are on the original post. "
            "Note visibility, reader participation and CRH require separate observations."
            if threshold
            else "Pairing is retrospective. The initial rate averages exposure since post creation. It cannot measure recent acceleration, predict exactly when 100,000 impressions accrued, or grade a Note."
        ),
    }


def initialize(db):
    db.execute("""CREATE TABLE IF NOT EXISTS public_reach_readings(
        post TEXT NOT NULL, landmark TEXT NOT NULL, observed REAL NOT NULL,
        impressions INTEGER NOT NULL, already_queued INTEGER NOT NULL,
        PRIMARY KEY(post,landmark))""")


def observe(db, posts, now):
    """Freeze the first available eligible-feed reading in each time window."""
    readings = [
        (p.post.post_id, p.post.impression_count)
        for p in posts
        if p.post.impression_count is not None
        and 0 <= now - p.post.created_at.timestamp() < FRESH + 600
    ]
    with db:
        db.execute(
            "INSERT OR IGNORE INTO state VALUES('reach_pace_since',?)", (str(now),)
        )
        db.executemany(
            """INSERT OR IGNORE INTO public_reach_readings
            SELECT i.post,CASE WHEN :now<i.created+:four THEN 'repeat' ELSE 'four_hours' END,
                   :now,:count,EXISTS(SELECT 1 FROM submissions s WHERE s.mode='public'
                          AND s.post=i.post AND s.stage IN ('ready','sending','confirmed'))
            FROM public_feed_impressions i WHERE i.post=:post AND i.seen_at>=
                (SELECT CAST(value AS REAL) FROM state WHERE key='reach_pace_since')
            AND i.impressions>=0 AND i.impressions<:high
            AND i.created<i.seen_at AND i.seen_at<i.created+:four-600
            AND ((:now>=i.seen_at+600 AND :now<i.seen_at+1200 AND :now<i.created+:four)
              OR (:now>=i.created+:four AND :now<i.created+:four+600))""",
            (
                {"post": pid, "count": count, "now": now, "four": FRESH, "high": HIGH}
                for pid, count in readings
            ),
        )


def forecasts(db, start, end, now):
    since = db.execute(
        "SELECT value FROM state WHERE key='reach_pace_since'"
    ).fetchone()
    if since is None:
        return {"monitoring_since": None, "periods": {}}
    groups = defaultdict(Counter)
    cells = defaultdict(lambda: defaultdict(Counter))
    initial_signals = defaultdict(lambda: defaultdict(Counter))
    for (
        created,
        first,
        initial,
        again,
        second,
        queued,
        landmark,
        final,
        stage,
        submitted,
        early,
        week,
    ) in db.execute(
        """SELECT i.created,i.seen_at,i.impressions,r.observed,r.impressions,r.already_queued,
                  h.observed,h.impressions,s.stage,s.at,e.rating,w.rating
           FROM public_feed_impressions i
           LEFT JOIN public_reach_readings r ON r.post=i.post AND r.landmark='repeat' AND r.observed<=?
           LEFT JOIN public_reach_readings h ON h.post=i.post AND h.landmark='four_hours' AND h.observed<=?
           LEFT JOIN submissions s ON s.mode='public' AND s.post=i.post
           LEFT JOIN public_rating_receipts e ON e.note_id=s.note_id AND e.post=s.post AND e.digest=s.draft_digest AND e.age_hours=72 AND s.at+e.observed_age<=?
           LEFT JOIN public_rating_receipts w ON w.note_id=s.note_id AND w.post=s.post AND w.digest=s.draft_digest AND w.age_hours=168 AND s.at+w.observed_age<=?
           WHERE i.seen_at>=? AND i.seen_at<? AND i.seen_at<=? AND i.impressions>=0 AND i.impressions<?
           AND i.created<i.seen_at AND i.seen_at<i.created+?-600""",
        (now, now, now, now, float(since[0]), end, now, HIGH, FRESH),
    ):
        period = "before_scoring" if first < start else "scoring_window"
        c = groups[period]
        c["arrivals"] += 1
        cell = initial_signals[period][intake_signal(initial, first - created)]
        cell["arrivals"] += 1
        if landmark is None:
            cell["awaiting_four_hours" if now < created + FRESH + 600 else "missing_four_hour_reading"] += 1
        elif final < initial or (second is not None and not initial <= second <= final):
            cell["counter_decreased"] += 1
        else:
            cell["observed_high" if final >= HIGH else "observed_below"] += 1
        if again is None:
            c[
                "awaiting_repeat"
                if now < min(first + 1200, created + FRESH)
                else "missed_repeat"
            ] += 1
            continue
        if second < initial or second >= HIGH or queued:
            reason = (
                "counter_decreased"
                if second < initial
                else "already_high"
                if second >= HIGH
                else "already_queued"
            )
            c[reason] += 1
            continue
        c["forecasted"] += 1
        remaining = created + FRESH - again
        average = second * FRESH / (again - created)
        recent = second + (second - initial) * remaining / (again - first)
        name = {
            (False, False): "neither",
            (True, True): "both",
            (True, False): "average_only",
            (False, True): "recent_only",
        }[average >= HIGH, recent >= HIGH]
        cell = cells[period][name]
        cell["forecasted"] += 1
        if landmark is None:
            cell[
                "awaiting_four_hours"
                if now < created + FRESH + 600
                else "missing_four_hour_reading"
            ] += 1
        elif final < second:
            cell["followup_counter_decreased"] += 1
        else:
            cell["observed_high" if final >= HIGH else "observed_below"] += 1
        if stage == "confirmed" and submitted is not None and again <= submitted <= now:
            cell["subsequently_confirmed"] += 1
            for hours, rating in ((72, early), (168, week)):
                if rating:
                    cell[f"rated_{hours}h"] += 1
                    cell[f"crh_{hours}h"] += int(rating == "CRH")
    return {
        "monitoring_since": float(since[0]),
        "periods": {
            period: {"intake": counts, "forecasts": dict(cells[period]),
                     "first_observation_forecasts": dict(initial_signals[period])}
            for period, counts in groups.items()
        },
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="task", required=True)
    f = sub.add_parser("freeze")
    f.add_argument("--db", type=Path, default=Path(".run/competition.sqlite3"))
    f.add_argument("--plan", required=True, type=Path)
    f.add_argument("--exclude-plan", action="append", type=Path, default=[],
                   help="Exclude original post IDs in earlier frozen plans before splitting the sample")
    f.add_argument(
        "--compare-early-reach",
        action="store_true",
        help="Pair a post above or at 100,000 initial impressions with one below at a similar age",
    )
    c = sub.add_parser("measure")
    for name in ("plan", "observations", "output"):
        c.add_argument("--" + name, required=True, type=Path)
    a = cli.parse_args()
    if a.task == "freeze":
        with closing(
            sqlite3.connect(a.db.resolve().as_uri() + "?mode=ro", uri=True)
        ) as db:
            db.row_factory = sqlite3.Row
            excluded = {r["post"] for path in a.exclude_plan for r in json.loads(path.read_text())["rows"]}
            save_plan(a.plan, freeze(db, time.time(), threshold=a.compare_early_reach, excluded=excluded))
        return
    raw = a.plan.read_bytes()
    plan = json.loads(raw)
    digest = sha256(raw).hexdigest()
    if a.observations.exists():
        receipt = json.loads(a.observations.read_text())
        if receipt["plan_digest"] != digest:
            raise ValueError("Counts belong to another plan")
    else:
        if not 0 <= time.time() - plan["frozen"] <= 600:
            raise ValueError("Freeze a current cohort before fetching a new snapshot")
        if problem := check_xurl_ready():
            raise RuntimeError(problem)
        values = current_counts([r["post"] for r in plan["rows"]])
        receipt = {"plan_digest": digest, "counts": values}
        save_plan(a.observations, receipt)
    report = assess(plan, receipt["counts"])
    save_plan(a.output, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
