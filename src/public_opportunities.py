"""Measure public-note evidence on posts attempted by this writer using dated X archives."""

import argparse
import json
import sqlite3
from collections import Counter, defaultdict
from datetime import UTC, date, datetime, time
from pathlib import Path

from public_fresh_reach import FRESH, HIGH
from quality import rating_label
from rating_lag import statuses, tables
from retry_yield import read_events

HOUR = 3_600_000
STAGES = ("attempted", "drafted", "verified", "positive_precheck")


def attempt_history(events, mode):
    stages, initial = {}, {}
    for row in events:
        if row.get("event") != "draft_attempt" or row.get("mode") != mode:
            continue
        post = str(row.get("post_id") or "")
        if not post.isdecimal():
            continue
        level = int(bool(row.get("draft_hash")))
        if row.get("outcome") == "positive":
            level = 3
        elif row.get("verified"):
            level = 2
        stages[post] = max(level, stages.get(post, 0))
        if row.get("stage") == "initial":
            initial.setdefault(post, row.get("outcome") or "unknown")
    return stages, initial


def attempted_posts(events, mode):
    return attempt_history(events, mode)[0]


def coverage(
    stages,
    own,
    notes,
    history,
    snapshot,
    *,
    first_outcomes=None,
    early_high=None,
    drafted=(),
):
    cutoff = int(datetime.combine(snapshot, time.min, UTC).timestamp() * 1000)
    note_ids = {}
    matched = defaultdict(set)
    for row in notes:
        pid, nid = row["tweetId"], row["noteId"]
        if (
            pid in stages
            and nid not in own
            and row["classification"] == "MISINFORMED_OR_POTENTIALLY_MISLEADING"
        ):
            note_ids[nid] = (pid, int(row["createdAtMillis"]))
            matched[pid].add(nid)
    linked = defaultdict(set)
    current = set()
    timely = set()
    for row in history:
        nid = row["noteId"]
        if nid not in note_ids:
            continue
        pid, at = note_ids[nid]
        linked[pid].add(nid)
        if rating_label(row["currentStatus"]) == "CRH":
            current.add(pid)
        if (
            rating_label(row["firstNonNMRStatus"]) != "CRH"
            or not row["timestampMillisOfFirstNonNMRStatus"]
        ):
            continue
        post_at = (int(pid) >> 22) + 1288834974657
        first = int(row["timestampMillisOfFirstNonNMRStatus"])
        if 0 <= at - post_at < 8 * HOUR and 0 <= first - at <= 72 * HOUR:
            timely.add(pid)

    ages = Counter()
    mature = set()
    for pid in stages:
        age = cutoff - ((int(pid) >> 22) + 1288834974657)
        if age < 0:
            ages["after_snapshot_midnight"] += 1
        elif age < 48 * HOUR:
            ages["under_48h"] += 1
        elif age < 128 * HOUR:
            ages["48_to_under_128h"] += 1
        else:
            ages["at_least_128h"] += 1
            mature.add(pid)

    def summarize(group):
        group = set(group)
        with_notes = group & matched.keys()
        return {
            "attempted_posts": len(group),
            "with_public_note": len(with_notes),
            "public_notes": sum(len(matched[p]) for p in with_notes),
            "with_any_joined_status": len(group & linked.keys()),
            "with_all_matched_note_status_rows": sum(
                matched[p] == linked.get(p) for p in with_notes
            ),
            "with_current_crh": len(group & current),
            "with_timely_helpful_example": len(group & timely),
            "without_observed_timely_helpful_example": len(group - timely),
        }

    result = {
        "snapshot_date": snapshot.isoformat(),
        "endpoint": "Another writer submitted a misleading-classification note within 8 hours of the post, and its first non-NMR was CRH within 72 hours of that note.",
        "followup": "Post age at 00:00 UTC on the archive date. A complete opportunity window allows 8h for writing, 72h for rating and 48h for publication.",
        "limits": "Missing notes or ratings cannot establish whether a helpful note could have been written. Attempt stages reflect the supplied writer log. A CRH on another note does not grade this writer's draft.",
        "by_post_age": dict(ages),
        "all_attempts": summarize(stages),
        "mature_attempts": summarize(mature),
        "mature_by_highest_logged_stage": {
            stage: summarize(p for p in mature if stages[p] == i)
            for i, stage in enumerate(STAGES)
        },
    }
    if first_outcomes is not None:
        # Exclude anything that generated a later draft, including a documented public attempt
        # missing from the trace. A missing status or an absent peer Note stays unknown.
        undrafted = {p for p in stages if stages[p] == 0} - set(drafted)
        cohorts = {"all": undrafted}
        if early_high is not None:
            cohorts["under_4h_100k_at_discovery"] = undrafted & set(early_high)
        breakdown = {}
        for name, posts in cohorts.items():
            decisions = defaultdict(set)
            for pid in posts:
                decisions[first_outcomes.get(pid, "unknown")].add(pid)
            breakdown[name] = {
                outcome: {
                    "all": summarize(ids),
                    "mature": summarize(ids & mature),
                    "followup_incomplete": len(ids - mature),
                }
                for outcome, ids in sorted(decisions.items())
            }
        result["undrafted_by_first_logged_initial_outcome"] = breakdown
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--log", type=Path, default=Path(".run/competition.jsonl"))
    cli.add_argument("--db", type=Path, default=Path(".run/competition.sqlite3"))
    cli.add_argument("--mode", choices=("test", "public"), required=True)
    cli.add_argument("--snapshot", type=date.fromisoformat, required=True)
    cli.add_argument("--notes", type=Path, nargs="+", required=True)
    cli.add_argument("--status", type=Path, nargs="+", required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    stages, initial = attempt_history(read_events(args.log), args.mode)
    with sqlite3.connect(args.db.resolve().as_uri() + "?mode=ro", uri=True) as db:
        own = {
            r[0]
            for r in db.execute(
                "SELECT note_id FROM submissions WHERE mode='public' AND note_id IS NOT NULL"
            )
        }
        early_high, drafted = None, set()
        if args.mode == "public":
            early_high = {
                pid
                for (pid,) in db.execute(
                    """SELECT post FROM public_feed_impressions WHERE seen_at>=created AND seen_at-created<?
                   AND impressions>=?""",
                    (FRESH, HIGH),
                )
            }
            drafted = {
                pid
                for (pid,) in db.execute(
                    "SELECT DISTINCT post FROM public_attempts WHERE drafted=1"
                )
            }
    notes = tables(
        args.notes, {"tweetId", "noteId", "classification", "createdAtMillis"}
    )
    report = coverage(
        stages,
        own,
        notes,
        statuses(args.status),
        args.snapshot,
        first_outcomes=initial,
        early_high=early_high,
        drafted=drafted,
    )
    report.update(
        mode=args.mode, note_shards=len(args.notes), status_shards=len(args.status)
    )
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
