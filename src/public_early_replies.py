"""Test whether early direct replies select originals whose timely Notes become Helpful."""

import argparse
import json
import os
import sqlite3
import subprocess
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import UTC, date, datetime
from hashlib import sha256
from pathlib import Path
from urllib.parse import urlencode

from cnapi.xurl_util import run_xurl
from public_length_pairs import extract, post_age_ms
from public_priority_followup import read_release, state_at
from public_priority_ties import ERRORS
from public_rating_landmarks import FIELDS, first_transition
from rating_lag import enrolled_writers, tables
from research_plan import save_plan
from source_history import HOUR
from train_public_post_priority import original_inputs

DAY = 24 * HOUR


def paired(rows, limit):
    """Match within writer, six hours of selection and half an hour of original age."""
    groups = defaultdict(list)
    for row in sorted(rows, key=lambda r: (r["at"], r["post"])):
        groups[row["writer"]].append(row)
    pairs = []
    for group in groups.values():
        remaining = list(group)
        while remaining:
            a = remaining.pop(0)
            options = []
            for i, b in enumerate(remaining):
                gap = b["at"] - a["at"]
                if gap > 6 * HOUR:
                    break
                age_gap = abs((a["at"] - a["created"]) - (b["at"] - b["created"]))
                if age_gap <= HOUR // 2:
                    options.append((age_gap, gap, i))
            if options:
                pairs.append([a, remaining.pop(min(options)[2])])
    pairs.sort(
        key=lambda p: sha256(("first-hour-direct/" + p[0]["post"]).encode()).digest()
    )
    return pairs[:limit]


def opposite_pairs(rows, labels, limit):
    controls = {r["post"]: r for r in rows if labels[r["post"]] == "NMR"}
    cases = sorted(
        (r for r in rows if labels[r["post"]] == "CRH"),
        key=lambda r: sha256(("reply-contrast/" + r["post"]).encode()).digest(),
    )
    pairs = []
    for case in cases:
        options = []
        for pid, other in controls.items():
            if case["writer"] != other["writer"]:
                continue
            gap = abs(case["at"] - other["at"])
            age_gap = abs(
                (case["at"] - case["created"]) - (other["at"] - other["created"])
            )
            if gap <= 6 * HOUR and age_gap <= HOUR // 2:
                options.append((age_gap, gap, pid))
        if options:
            matched = controls.pop(min(options)[2])
            pairs.append(sorted([case, matched], key=lambda r: (r["at"], r["post"])))
            if len(pairs) == limit:
                break
    return pairs


def archive_plan(root, snapshot, limit, *, contrast_with=None):
    folder = root / snapshot.strftime("%Y/%m/%d")
    writers = enrolled_writers(sorted((folder / "userEnrollment").glob("*.zip")))
    paths = sorted((folder / "notes").glob("notes-*.zip"))
    if not writers or not paths:
        raise ValueError("Missing dated public Notes or API enrollment")
    midnight = (
        int(datetime.combine(snapshot, datetime.min.time(), UTC).timestamp()) * 1000
    )
    # The latest 48 hours are omitted by the archive. Reserve another day for ratings.
    stop = midnight - 3 * DAY
    start = stop - 3 * DAY
    middle = (start + stop) // 2
    first = {}
    for r in tables(paths, FIELDS):
        at = int(r["createdAtMillis"])
        pid = r["tweetId"]
        if (
            not start - 4 * HOUR <= at < stop
            or not pid.isascii()
            or not pid.isdecimal()
        ):
            continue
        nid = r["noteId"]
        if pid in first and first[pid][:2] <= (at, nid):
            continue
        age = post_age_ms(pid, at)
        eligible = (
            start <= at
            and HOUR <= age < 4 * HOUR
            and r["noteAuthorParticipantId"] in writers
            and r["classification"] == "MISINFORMED_OR_POTENTIALLY_MISLEADING"
        )
        row = None
        if eligible:
            length, urls = extract(r["summary"])
            if length and urls:
                row = {
                    "post": pid,
                    "created": at - age,
                    "at": at,
                    "note": nid,
                    "writer": r["noteAuthorParticipantId"],
                }
        first[pid] = (at, nid, row)
    groups = defaultdict(list)
    for at, _, row in first.values():
        if row:
            groups["earlier" if at < middle else "later"].append(row)
    plan = {
        "kind": "archive",
        "snapshot": snapshot.isoformat(),
        "middle_ms": middle,
        "eligible": {k: len(v) for k, v in groups.items()},
    }
    if contrast_with is None:
        return {**plan, "pairs": {k: paired(v, limit) for k, v in groups.items()}}
    prior = json.loads(contrast_with.read_text())
    if prior["kind"] != "archive" or prior["snapshot"] != snapshot.isoformat():
        raise ValueError(
            "Contrast requires the earlier frozen sample from the same archive"
        )
    used = {r["post"] for r in rows_in(prior)}
    remaining = {k: [r for r in v if r["post"] not in used] for k, v in groups.items()}
    rows = [r for v in remaining.values() for r in v]
    history = read_release(root, snapshot, rows)
    labels = {
        r["post"]: state_at(history.get(r["note"]), r["at"] + DAY, midnight - 2 * DAY)
        for r in rows
    }
    return {
        **plan,
        "sampling": "disjoint_CRH_NMR_at_24h",
        "excluded_posts": len(used),
        "eligible": {
            k: dict(Counter(labels[r["post"]] or "unknown" for r in v))
            for k, v in remaining.items()
        },
        "pairs": {k: opposite_pairs(v, labels, limit) for k, v in remaining.items()},
    }


def team_plan(db, limit):
    groups = defaultdict(list)
    from compete import START

    for pid, created, seen, views in db.execute(
        """SELECT post,created,seen_at,impressions FROM public_feed_impressions
           WHERE seen_at-created>=3600 AND seen_at-created<14400 AND impressions>=0"""
    ):
        period = "before_scoring" if seen < START else "scoring_window"
        groups[period].append(
            {
                "post": pid,
                "created": int(created * 1000),
                "at": int(seen * 1000),
                "writer": "team",
                "impressions": views,
            }
        )
    return {
        "kind": "team",
        "eligible": {k: len(v) for k, v in groups.items()},
        "pairs": {k: paired(v, limit) for k, v in groups.items()},
    }


def rows_in(plan):
    return [r for pairs in plan["pairs"].values() for pair in pairs for r in pair]


def reply_breadth(pid, created, now):
    # X accepts whole-second endpoints. Both exclude the one-hour landmark itself.
    end = (created + HOUR) // 1000
    start = end - 600
    if start <= now - 7 * 86400 or end > now - 11:
        return {"state": "outside_recent_search"}
    params = {
        "query": "in_reply_to_tweet_id:" + pid,
        "max_results": 10,
        "sort_order": "recency",
        "tweet.fields": "author_id,referenced_tweets,created_at,withheld",
        "start_time": datetime.fromtimestamp(start, UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "end_time": datetime.fromtimestamp(end, UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    page = run_xurl(["xurl", "/2/tweets/search/recent?" + urlencode(params)])
    rows = page.get("data", [])
    meta = page.get("meta") or {}
    if (
        page.get("errors")
        or meta.get("result_count") != len(rows)
        or len(rows) > 10
        or len({r["id"] for r in rows}) != len(rows)
    ):
        return {"state": "incomplete_response"}
    authors = set()
    for r in rows:
        if (
            not r.get("author_id")
            or r.get("withheld")
            or not start <= datetime.fromisoformat(r["created_at"]).timestamp() < end
            or not any(
                ref == {"type": "replied_to", "id": pid}
                for ref in r.get("referenced_tweets", [])
            )
        ):
            return {"state": "incomplete_response"}
        authors.add(r["author_id"])
    return {
        "state": "observed",
        "repliers_in_latest_ten": len(authors),
        "returned": len(rows),
        "more": bool(meta.get("next_token")),
    }


def trace_rows(log, digest, *, resume=False):
    previous = {}
    if log.exists():
        with log.open("rb+" if resume else "rb") as stream:
            while line := stream.readline():
                offset = stream.tell() - len(line)
                try:
                    r = json.loads(line)
                except (ValueError, UnicodeError):
                    if line.endswith(b"\n"):
                        raise
                    if resume:
                        stream.truncate(offset)
                    break
                if r["plan"] != digest:
                    raise ValueError("Search trace belongs to another selection")
                previous[r["post"]] = r
                if resume and not line.endswith(b"\n"):
                    stream.write(b"\n")
    return previous


def collect(plan, log):
    rows = rows_in(plan)
    digest = sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()
    previous = trace_rows(log, digest, resume=True)
    pending = [
        r
        for r in rows
        if previous.get(r["post"], {}).get("state")
        not in {"observed", "unavailable_original", "outside_recent_search"}
    ]
    available = original_inputs([r["post"] for r in pending])

    def measure(r):
        if r["post"] not in available:
            return {"state": "unavailable_original"}
        from compete import http_status

        for attempt in range(2):
            try:
                return reply_breadth(r["post"], r["created"], time.time())
            except (*ERRORS, subprocess.CalledProcessError) as exc:
                status = http_status(exc)
                if status in (401, 403, 429):
                    raise
                if attempt or status not in (500, 502, 503, 504):
                    return {
                        "state": "lookup_error",
                        "error": type(exc).__name__,
                        "http_status": status,
                    }
                time.sleep(1)

    # Small batches keep successful observations across interruptions and rate limits.
    with log.open("a") as dest, ThreadPoolExecutor(max_workers=2) as pool:
        for i in range(0, len(pending), 2):
            batch = pending[i : i + 2]
            for r, val in zip(batch, pool.map(measure, batch), strict=True):
                event = dict(plan=digest, post=r["post"], at=time.time(), **val)
                dest.write(json.dumps(event) + "\n")
                dest.flush()
                previous[r["post"]] = event
    return previous


def comparison(plan, observed, outcomes, endpoint="crh"):
    result = {}
    for split, pairs in plan["pairs"].items():
        c = Counter(paired_slots=0)
        lower = upper = 0
        for a, b in pairs:
            c["paired_slots"] += 1
            va, vb = (
                observed.get(r["post"], {}).get("repliers_in_latest_ten")
                for r in (a, b)
            )
            default = (
                b
                if plan["kind"] == "team" and b["impressions"] > a["impressions"]
                else a
            )
            other = a if default is b else b
            old, alternative = (outcomes.get(r["post"]) for r in (default, other))
            min_switch = int(bool(alternative)) - int(old is not False)
            max_switch = int(alternative is not False) - int(bool(old))
            if va is None or vb is None:
                c["missing_reply_measurement"] += 1
                lower += min(0, min_switch)
                upper += max(0, max_switch)
                continue
            c["comparable_signal"] += 1
            c["signal_ties"] += va == vb
            chosen = a if va > vb else b if vb > va else default
            switched = default["post"] != chosen["post"]
            c["changed_selection"] += switched
            new = outcomes.get(chosen["post"])
            if switched:
                lower += min_switch
                upper += max_switch
            if not switched:
                c["same_selection"] += 1
            elif old is None or new is None:
                c["unresolved_switch"] += 1
            if old is None or new is None:
                c["unknown_selected_outcome"] += 1
                continue
            c["both_selected_outcomes_known"] += 1
            c["baseline_" + endpoint] += int(old)
            c["reply_choice_" + endpoint] += int(new)
            c["only_baseline_" + endpoint] += bool(old and not new)
            c["only_reply_" + endpoint] += bool(new and not old)
        result[split] = {**c, "change_bounds_over_all_slots": [lower, upper]}
    return result


def team_outcomes(db, rows, now):
    outcomes = {}
    confirmed = {}
    drafted = {}
    counts = Counter()
    for r in rows:
        pid = r["post"]
        attempt = db.execute(
            "SELECT max(drafted) FROM public_attempts WHERE post=?", (pid,)
        ).fetchone()[0]
        if attempt is not None:
            drafted[pid] = bool(attempt)
        submitted = db.execute(
            """SELECT stage,note_id,draft_digest FROM submissions
                                  WHERE mode='public' AND post=?""",
            (pid,),
        ).fetchone()
        counts["posts"] += 1
        if not submitted or submitted[0] != "confirmed":
            # Reserve the full opportunity to publish within eight hours.
            if (not submitted or submitted[0] in {"expired", "rejected"}) and now >= r[
                "created"
            ] / 1000 + 8 * 3600:
                outcomes[pid] = False
                confirmed[pid] = False
            continue
        counts["confirmed"] += 1
        confirmed[pid] = True
        rating = db.execute(
            """SELECT rating FROM public_rating_receipts WHERE post=? AND note_id=?
                                AND digest=? AND age_hours=72""",
            (pid, submitted[1], submitted[2]),
        ).fetchone()
        if rating and rating[0] in {"CRH", "NMR", "CRNH"}:
            outcomes[pid] = rating[0] == "CRH"
            counts["known_72h"] += 1
    return outcomes, dict(counts), {"drafted_to_date": drafted, "confirmed": confirmed}


def tracked_team(db, directory, now):
    plan_path = directory / "replays" / "early-reply-team-v1.json"
    if not plan_path.is_file():
        return None
    try:
        plan = json.loads(plan_path.read_text())
        if plan["kind"] != "team":
            raise ValueError("Expected a frozen team intake")
        log = plan_path.with_suffix(".jsonl")
        if not log.is_file():
            return {"state": "awaiting_reply_measurements"}
        digest = sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()
        observed = trace_rows(log, digest)
        rows = rows_in(plan)
        intake = {
            pid: (int(c * 1000), int(s * 1000), v)
            for pid, c, s, v in db.execute(
                "SELECT post,created,seen_at,impressions FROM public_feed_impressions"
            )
        }
        if any(
            intake.get(r["post"]) != (r["created"], r["at"], r["impressions"])
            for r in rows
        ):
            raise ValueError("Frozen rows do not match this writer's intake")
        outcomes, counts, stages = team_outcomes(db, rows, now)
        return {
            "posts": len(rows),
            "observed_replies": sum(
                r.get("state") == "observed" for r in observed.values()
            ),
            "outcomes": counts,
            "crh_at_72h": comparison(plan, observed, outcomes),
            "confirmed": comparison(plan, observed, stages["confirmed"], "confirmed"),
        }
    except (KeyError, TypeError, ValueError, OSError, sqlite3.Error) as exc:
        return {"state": "unavailable", "error": type(exc).__name__}


def report(plan, log, root, db):
    rows = rows_in(plan)
    digest = sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()
    if not log.is_file():
        raise ValueError("Missing reply measurements")
    observed = trace_rows(log, digest)
    additional = {}
    if plan["kind"] == "archive":
        day = date.fromisoformat(plan["snapshot"])
        history = read_release(root, day, rows)
        horizon = (
            int(datetime.combine(day, datetime.min.time(), UTC).timestamp()) * 1000
            - 2 * DAY
        )
        labels = {
            r["post"]: state_at(history.get(r["note"]), r["at"] + DAY, horizon)
            for r in rows
        }
        outcomes = {k: v == "CRH" for k, v in labels.items() if v is not None}
        if plan.get("sampling") == "disjoint_CRH_NMR_at_24h":
            contrasts = {}
            for split, pairs in plan["pairs"].items():
                cell = Counter(pairs=len(pairs))
                for pair in pairs:
                    good, other = sorted(pair, key=lambda r: labels[r["post"]] != "CRH")
                    if [labels[good["post"]], labels[other["post"]]] != ["CRH", "NMR"]:
                        raise ValueError("Paired archive statuses changed")
                    a, b = (
                        observed.get(r["post"], {}).get("repliers_in_latest_ten")
                        for r in (good, other)
                    )
                    if a is None or b is None:
                        cell["missing_reply_measurement"] += 1
                    else:
                        cell[
                            "crh_higher" if a > b else "nmr_higher" if b > a else "tie"
                        ] += 1
                contrasts[split] = dict(cell)
            additional["known_opposite_status_pairs"] = contrasts
        counts = dict(Counter(labels.values()))
        if None in counts:
            counts["unknown"] = counts.pop(None)
        first_helpful = {}
        for r in rows:
            row = history.get(r["note"])
            if row is not None:
                status, hours = first_transition(row, r["at"])
                if status != "unknown":
                    first_helpful[r["post"]] = status == "CRH" and hours <= 24
        additional["first_decisive_crh_by_24h"] = comparison(
            plan, observed, first_helpful
        )
        mature = {
            k: [
                pair
                for pair in pairs
                if all(r["at"] + 3 * DAY <= horizon for r in pair)
            ]
            for k, pairs in plan["pairs"].items()
        }
        labels_72 = {
            r["post"]: state_at(history.get(r["note"]), r["at"] + 3 * DAY, horizon)
            for r in rows
        }
        additional["crh_at_72h_on_mature_pairs"] = comparison(
            {**plan, "pairs": mature},
            observed,
            {k: v == "CRH" for k, v in labels_72.items() if v is not None},
        )
    else:
        with closing(
            sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True)
        ) as conn:
            outcomes, counts, stages = team_outcomes(conn, rows, time.time())
        additional = {
            k: comparison(plan, observed, labels, k) for k, labels in stages.items()
        }
    return {
        "kind": plan["kind"],
        "sampling": plan.get("sampling", "outcome_blind"),
        "snapshot": plan.get("snapshot"),
        "eligible": plan["eligible"],
        "outcomes": counts,
        "coverage": dict(
            Counter(
                observed.get(r["post"], {}).get("state", "unmeasured") for r in rows
            )
        ),
        "truncated_reply_pages": sum(bool(r.get("more")) for r in observed.values()),
        "comparison": comparison(plan, observed, outcomes),
        "additional": additional,
        "limits": "Counts distinct authors among up to ten currently indexed direct replies in minutes 50–60. Deleted or unindexed replies are unavailable. Archive keeps the first archived Note if sourced and written by an enrolled API writer at post age 1–4h. Compare 24h reader status against the earlier published Note within writer- and age-matched pairs. Team compares against initial impressions with its 72h Note landmark. Missing observations stay unknown. Writer and audience selection limit transfer.",
    }


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("freeze", "team", "collect", "report"))
    cli.add_argument("--plan", type=Path, required=True)
    cli.add_argument("--trace", type=Path)
    cli.add_argument("--output", type=Path)
    cli.add_argument("--snapshot", type=date.fromisoformat)
    cli.add_argument(
        "--contrast-with",
        type=Path,
        help="Freeze disjoint known CRH/NMR pairs from the same archive. These pairs measure discrimination, not absolute yield.",
    )
    cli.add_argument("--root", type=Path, default=Path(".run/x-public-data"))
    cli.add_argument("--db", type=Path, default=Path(".run/competition.sqlite3"))
    cli.add_argument("--pairs-per-period", type=int, default=32)
    args = cli.parse_args()
    if args.pairs_per_period < 1 or args.action == "freeze" and not args.snapshot:
        cli.error(
            "Use a positive pair limit and provide --snapshot for archive selection"
        )
    if args.action == "freeze":
        save_plan(
            args.plan,
            archive_plan(
                args.root,
                args.snapshot,
                args.pairs_per_period,
                contrast_with=args.contrast_with,
            ),
        )
    elif args.action == "team":
        with closing(
            sqlite3.connect(args.db.resolve().as_uri() + "?mode=ro", uri=True)
        ) as conn:
            save_plan(args.plan, team_plan(conn, args.pairs_per_period))
    elif not args.trace:
        cli.error("Provide --trace for collection and reporting")
    elif args.action == "collect":
        data = collect(json.loads(args.plan.read_text()), args.trace)
        print(dict(Counter(r["state"] for r in data.values())))
    elif not args.output:
        cli.error("Provide --output for the aggregate report")
    else:
        data = report(json.loads(args.plan.read_text()), args.trace, args.root, args.db)
        args.output.write_text(json.dumps(data, indent=2) + "\n")
