"""Test official X citation text on new, outcome-discordant pairs without selecting prior model rejections."""

import argparse
import os
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

import requests

from iterate import record
from note_writer.reader_sources import fetch_excerpt, status_id
from note_writer.source_records import citation_links, x_texts
from public_length_pairs import read_notes
from rating_lag import enrolled_writers, statuses, tables
from retry_yield import read_events
from source_history import periods
from validate_reader_media import parent_cases
from validate_reader_verifier import description, select
from validate_source_records import compare, donor_for, summarize


def x_only(note):
    keys = {status_id(u) for u in citation_links(note.summary)}
    return 1 <= len(keys) <= 3 and None not in keys and note.post not in keys


def run(args):
    parent, _ = parent_cases(args.parent)
    selected = next(read_events(args.parent))["selected"]
    excluded = {pid for group in selected.values() for pid in group}
    for path in args.exclude_replay:
        events = list(read_events(path))
        if (
            not events
            or events[0].get("event") != "cited_excerpt_sample"
            or events[-1].get("event") != "cited_excerpt_result"
            or events[-1].get("snapshot") != parent["snapshot"]
        ):
            raise ValueError(
                "Expected a completed cited-excerpt replay from the same release"
            )
        excluded.update(pid for group in events[0]["groups"].values() for pid in group)
    bounds = periods(date.fromisoformat(parent["snapshot"]))
    if parent["period_bounds_ms"] != bounds:
        raise ValueError("Unexpected parent periods")
    writers = enrolled_writers(args.enrollment)
    fields = {
        "tweetId",
        "noteId",
        "noteAuthorParticipantId",
        "createdAtMillis",
        "classification",
        "summary",
    }
    notes, _, _ = read_notes(
        (
            n
            for n in tables(args.notes, fields)
            if n["noteAuthorParticipantId"] in writers
        ),
        statuses(args.status),
        bounds[0],
        bounds[-1],
        include_missing=True,
    )
    options = [n for n in notes if x_only(n)]
    earlier_posts = {n.post for n in notes if n.at < bounds[1]}
    groups = {
        "earlier": select(
            [n for n in options if n.at < bounds[1]], args.per_order, excluded
        ),
        "later": select(
            [n for n in options if n.at >= bounds[2]],
            args.per_order,
            excluded | earlier_posts,
        ),
    }
    pool_notes = [n for pairs, _ in groups.values() for pair in pairs for n in pair]
    texts = {n.note: n.summary for n in pool_notes}
    owners = {n.note: n.post for n in pool_notes}
    donors = {nid: donor_for(nid, texts, owners) for nid in texts}
    args.log.parent.mkdir(parents=True, exist_ok=True)
    args.log.touch(mode=0o600, exist_ok=False)
    record(
        args.log,
        event="x_record_holdout_sample",
        selected={k: [a.post for a, b in pairs] for k, (pairs, _) in groups.items()},
        donors=donors,
        excluded_posts=len(excluded),
    )
    os.environ["NOTE_MODEL_NAME"] = parent["model"]
    ids = {status_id(u) for text in texts.values() for u in citation_links(text)}
    sources = x_texts(ids)

    def compare_pair(pair):
        pid = pair[0].post
        try:
            post = fetch_excerpt("https://x.com/i/status/" + pid, verify_status_id=True)
        except (requests.RequestException, ValueError, TypeError):
            post = None
        rows = []
        for n in pair:
            row = {
                "post_id": pid,
                "note_id": n.note,
                "grade": "first_crh" if n.helpful else "other",
            }
            if post:
                row["conditions"] = compare(
                    n.note,
                    pid,
                    n.summary,
                    texts.get(donors[n.note]),
                    description(pid, post["excerpt"]),
                    (),
                    sources,
                    {},
                )
            rows.append(row)
        return rows

    report = {
        "model": parent["model"],
        "snapshot": parent["snapshot"],
        "groups": {},
        "x_statuses_requested": len(ids),
        "x_statuses_returned": len(sources),
        "excluded_posts": len(excluded),
        "method": "Use other archive posts with one to three external X statuses as the only citations. Within each period choose closest different-author pairs sharing a status and written within one hour. Hash-sample discordant reader outcomes by publication order. Compare the current ID-matched target excerpt and exact draft with and without attributed source text, then repeat with substituted citations. Original media is not supplied in either arm.",
        "limits": "The sample conditions on different reader outcomes and X-only citations. Wrong-link controls are approximate. The later period may have few eligible pairs. Model acceptance on these historical posts does not measure CRH per submission.",
    }
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for group, (pairs, counts) in groups.items():
            cases = []
            for rows in pool.map(compare_pair, pairs):
                for row in rows:
                    record(args.log, event="x_record_holdout_case", period=group, **row)
                    cases.append(row)
            report["groups"][group] = {
                "population": counts,
                "selected_posts": len(pairs),
                **{
                    k: summarize([r for r in cases if r["grade"] == k])
                    for k in ("first_crh", "other")
                },
            }
    record(args.log, event="x_record_holdout_result", **report)
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for field in ("parent", "log"):
        cli.add_argument("--" + field, type=Path, required=True)
    for field in ("notes", "status", "enrollment"):
        cli.add_argument("--" + field, type=Path, nargs="+", required=True)
    cli.add_argument("--exclude-replay", type=Path, action="append", default=[])
    cli.add_argument("--per-order", type=int, choices=range(1, 101), default=3)
    cli.add_argument("--workers", type=int, choices=range(1, 9), default=4)
    run(cli.parse_args())
