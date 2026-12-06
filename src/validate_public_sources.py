"""Validate citation retrieval against later helpful notes from the original public post's excerpt."""

import argparse
import json
import os
import sqlite3
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, date, datetime, time
from hashlib import sha256
from pathlib import Path

import requests

from note_writer.reader_sources import fetch_excerpt
from public_source_index import SourceIndex, citation_urls
from quality import rating_label
from rating_lag import statuses, tables

HOUR = 3_600_000


def bounds(day):
    return int(datetime.combine(day, time.min, UTC).timestamp() * 1000)


def targets(notes, history, start, stop):
    helpful = set()
    for r in history:
        at = int(r["createdAtMillis"])
        first = r["timestampMillisOfFirstNonNMRStatus"]
        if (
            start <= at < stop + 8 * HOUR
            and rating_label(r["firstNonNMRStatus"]) == "CRH"
            and first
            and 0 <= int(first) - at <= 72 * HOUR
        ):
            helpful.add(r["noteId"])
    posts = defaultdict(set)
    for n in notes:
        if (
            n["noteId"] not in helpful
            or n["classification"] != "MISINFORMED_OR_POTENTIALLY_MISLEADING"
        ):
            continue
        pid = n["tweetId"]
        if not pid.isdecimal():
            continue
        post_at = (int(pid) >> 22) + 1288834974657
        if (
            start <= post_at < stop
            and 0 <= int(n["createdAtMillis"]) - post_at < 8 * HOUR
        ):
            links = citation_urls(n["summary"])
            if links:
                posts[pid].update(links)
    return posts


def read_post(pid):
    try:
        row = fetch_excerpt("https://x.com/i/status/" + pid)
    except (ValueError, TypeError, requests.RequestException):
        return "request_error", None
    return ("available", row["excerpt"]) if row else ("unavailable", None)


def score_posts(observations):
    metrics = {}
    for method in ("rank", "repeat"):
        count = hits = 0
        reciprocal = 0.0
        for labels, methods in observations:
            urls = methods[method]
            count += bool(urls)
            first = next((i for i, u in enumerate(urls, 1) if u in labels), None)
            if first:
                hits += 1
                reciprocal += 1 / first
        metrics[method] = {
            "posts_with_leads": count,
            "exact_hits_top3": hits,
            "mean_reciprocal_rank": round(reciprocal / len(observations), 5)
            if observations
            else None,
        }
    metrics["rank_only"] = sum(
        bool(labels.intersection(ms["rank"])) and not labels.intersection(ms["repeat"])
        for labels, ms in observations
    )
    metrics["repeat_only"] = sum(
        bool(labels.intersection(ms["repeat"])) and not labels.intersection(ms["rank"])
        for labels, ms in observations
    )
    return metrics


def main(args):
    start, split, stop = map(bounds, (args.start, args.split, args.end))
    if not start < split < stop or stop + 128 * HOUR > bounds(args.snapshot):
        raise ValueError("Require ordered dates and full follow-up before snapshot")
    rows = tables(
        args.notes,
        {"tweetId", "summary", "classification", "noteId", "createdAtMillis"},
    )
    labels = targets(rows, statuses(args.status), start, stop)
    with sqlite3.connect(args.index.resolve().as_uri() + "?mode=ro", uri=True) as db:
        index = SourceIndex(db)
        if index.as_of.date() > args.start:
            raise ValueError("Index must predate all target posts")
        pools = {"discovery": [], "holdout": []}
        for pid in sorted(
            labels, key=lambda p: sha256((args.seed + p).encode()).digest()
        ):
            pools[
                "discovery" if (int(pid) >> 22) + 1288834974657 < split else "holdout"
            ].append(pid)
        selected = {k: v[: args.posts] for k, v in pools.items()}
        requested = [p for sample in selected.values() for p in sample]
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            texts = dict(zip(requested, pool.map(read_post, requested), strict=True))
        wanted = set().union(*(labels[p] for p in requested))
        known = set()
        for (raw,) in db.execute("SELECT links FROM notes"):
            known.update(u for u in json.loads(raw) if u in wanted)
        reports = {}
        for cohort, group in selected.items():
            cases = []
            for pid in group:
                status, excerpt = texts[pid]
                if status == "available":
                    methods = {
                        m: [u for _, u in index.search([excerpt], {pid}, m)]
                        for m in ("rank", "repeat")
                    }
                    cases.append((labels[pid], methods))
            reports[cohort] = {
                "population_posts": len(pools[cohort]),
                "selected": len(group),
                "post_lookup": dict(Counter(texts[p][0] for p in group)),
                "available_with_indexed_target_url": sum(
                    bool(ls & known) for ls, _ in cases
                ),
                **score_posts(cases),
            }
        # Freeze the choice using the earlier window. Ties retain ordinary BM25 rank order.
        earlier = reports["discovery"]
        pick = (
            "repeat"
            if earlier["repeat"]["exact_hits_top3"] > earlier["rank"]["exact_hits_top3"]
            else "rank"
        )
        result = {
            "snapshot": args.snapshot.isoformat(),
            "index_as_of": index.as_of.date().isoformat(),
            "index_notes": index.count,
            "discovery_start": args.start.isoformat(),
            "holdout_start": args.split.isoformat(),
            "end_exclusive": args.end.isoformat(),
            "seed": args.seed,
            "selected_method_from_discovery": pick,
            "holdout_for_selected_method": reports["holdout"][pick],
            "population": "Distinct posts with a sourced misleading-class note written within eight hours whose first non-NMR was CRH within 72 hours. Search uses only the X embed excerpt as available at lookup.",
            "endpoint": "At least one of three retrieved URLs matches a cited URL, after removing URL fragments and trailing prose punctuation. Multiple URLs can independently support the same fact.",
            "limits": "Deleted, inaccessible or truncated posts and archive gaps affect coverage. The later snapshot reconstructs earlier availability using timestamps and a 48-hour allowance. Exact citation recall measures source retrieval, not factual support or note quality.",
            **reports,
        }
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--index", type=Path, required=True)
    for name in ("notes", "status"):
        cli.add_argument("--" + name, type=Path, nargs="+", required=True)
    for name in ("start", "split", "end", "snapshot"):
        cli.add_argument("--" + name, type=date.fromisoformat, required=True)
    cli.add_argument(
        "--posts", type=int, choices=range(1, 501), default=96, metavar="1..500"
    )
    cli.add_argument(
        "--workers", type=int, choices=range(1, 9), default=4, metavar="1..8"
    )
    cli.add_argument("--seed", default="public-url-validation-v1")
    cli.add_argument("--output", type=Path, required=True)
    os.umask(0o077)
    main(cli.parse_args())
