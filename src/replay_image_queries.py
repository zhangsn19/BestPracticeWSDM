"""Compare evidence searches planned from the post text or from the same text and its attachments."""

import argparse
import os
import sqlite3
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from hashlib import sha256
from pathlib import Path

from cnapi.get_api_eligible_posts import get_public_page
from iterate import record
from note_writer.write_note import attached_images
from public_evidence_retry import OUTCOMES
from public_image_query import ARMS, STUDY, policies_for
from replay_reader_queries import compare
from retry_yield import read_events
from rsi import latest_trial, tally


def select(posts, events, completed, excluded, now, limit):
    first = {}
    for event in events:
        if (
            event.get("mode") == "public"
            and event.get("event") == "draft_attempt"
            and event.get("stage") == "initial"
        ):
            first.setdefault(event["post_id"], event.get("outcome"))
    groups = {"under_eight_hours": [], "older": []}
    for pid, item in {p.post.post_id: p for p in posts}.items():
        if (
            pid not in completed
            or pid in excluded
            or first.get(pid) not in OUTCOMES
            or not attached_images(item)
        ):
            continue
        age = now - item.post.created_at.timestamp()
        if age >= 0:
            groups["under_eight_hours" if age < 8 * 3600 else "older"].append(item)
    count = {name: len(items) for name, items in groups.items()}
    for group, items in groups.items():
        items.sort(
            key=lambda item: sha256(
                ("image-query-v1/" + item.post.post_id).encode()
            ).digest()
        )
        groups[group] = items[:limit]
    return groups, count, first


def metrics(pairs, arms=ARMS):
    return {
        "selected": len(pairs),
        **tally([(r[arms[0]]["outcome"], r[arms[1]]["outcome"]) for r in pairs]),
        "arms": {
            arm: {
                "drafted": sum(row[arm]["drafted"] for row in pairs),
                "returned_source": sum(row[arm]["returned_source"] for row in pairs),
                "verified_citing_returned_url": sum(
                    row[arm]["verified_citing_returned_url"] for row in pairs
                ),
                "outcomes": dict(Counter(row[arm]["outcome"] for row in pairs)),
            }
            for arm in arms
        },
    }


def run(args):
    with closing(
        sqlite3.connect(args.db.resolve().as_uri() + "?mode=ro", uri=True)
    ) as db:
        db.row_factory = sqlite3.Row
        trial = latest_trial(db, args.model, "public")
        if trial is None:
            raise ValueError("A public serving policy is required")
        completed = {
            p
            for (p,) in db.execute(
                """
            SELECT w.post FROM work w WHERE mode=? AND retry_at IS NULL
            AND EXISTS(SELECT 1 FROM public_attempts a WHERE a.post=w.post)
            AND NOT EXISTS(SELECT 1 FROM submissions s WHERE s.post=w.post AND s.mode='public')
        """,
                ("public/" + args.model,),
            )
        }
    previous = set()
    for path in args.exclude:
        events = list(read_events(path))
        if (
            not events
            or events[0].get("event") != STUDY + "_start"
            or events[-1].get("event") != STUDY + "_result"
        ):
            raise ValueError("Exclusions must be completed image-query traces")
        previous.update(
            p for group in events[0]["selected_posts"].values() for p in group
        )
    policies = policies_for(trial.serving_policy)
    page, _ = get_public_page(100)
    requested = set(getattr(args, "only_post", ()))
    if requested:
        page = [p for p in page if p.post.post_id in requested]
    now = time.time()
    groups, counts, first = select(
        page, read_events(args.writer_log), completed, previous, now, args.per_group
    )
    args.log.parent.mkdir(parents=True, exist_ok=True)
    args.log.touch(mode=0o600, exist_ok=False)
    record(
        args.log,
        event=STUDY + "_start",
        model=args.model,
        parent_generation=trial.generation,
        policy_ids={
            a: sha256(p.encode()).hexdigest()[:12] for a, p in policies.items()
        },
        eligible_visible=counts,
        restricted_to_posts=sorted(requested),
        selected_posts={
            name: [x.post.post_id for x in items] for name, items in groups.items()
        },
        initial_outcomes={
            x.post.post_id: first[x.post.post_id] for g in groups.values() for x in g
        },
        excluded_posts=len(previous),
    )
    report = {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = {}
        for group, items in groups.items():
            jobs[group] = [
                pool.submit(
                    compare,
                    item,
                    policies,
                    ARMS if i % 2 == 0 else ARMS[::-1],
                    args.log,
                    study=STUDY,
                )
                for i, item in enumerate(items)
            ]
        for group, futures in jobs.items():
            report[group] = {
                "eligible_visible": counts[group],
                **metrics([f.result() for f in futures]),
            }
    record(
        args.log,
        event=STUDY + "_result",
        model=args.model,
        parent_generation=trial.generation,
        groups=report,
        excluded_posts=len(previous),
        method=(
            f"Caller restricted the replay to {len(requested)} specified post(s). "
            if requested
            else ""
        )
        + "Visible, previously processed, unsubmitted arrivals whose first public assessment lacked evidence or failed verification. Both arms supply the same images to writing and verification and use the same primary-record search recipe. The image arm also supplies the labeled attachments and visual-clue instructions to query planning. Counterbalance call order within each age group.",
        limits="A repeat attempt can produce a different draft. Source return and X prechecks are proxies. Older posts at selection are outside the writer's publishing window.",
    )
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--db", type=Path, default=Path(".run/competition.sqlite3"))
    cli.add_argument("--writer-log", type=Path, default=Path(".run/competition.jsonl"))
    cli.add_argument("--log", type=Path, required=True)
    cli.add_argument("--model", required=True)
    cli.add_argument("--exclude", type=Path, action="append", default=[])
    cli.add_argument(
        "--only-post",
        action="append",
        default=[],
        help="Restrict both arms to a previously identified post. Repeat for several posts.",
    )
    cli.add_argument("--per-group", type=int, choices=range(1, 101), default=8)
    cli.add_argument("--workers", type=int, choices=range(1, 17), default=3)
    args = cli.parse_args()
    os.environ["NOTE_MODEL_NAME"] = args.model
    run(args)
