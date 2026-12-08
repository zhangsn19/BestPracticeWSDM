"""Replay two evidence-query plans on concrete formal claims with an observed evidence gap."""

import argparse
import os
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

from cnapi.get_api_eligible_posts import get_public_page
from iterate import record
from note_writer.write_note import READER_QUERY_RECIPE
from public_evidence_retry import OUTCOMES, policy_for
from public_post_priority import LEVEL, PRIORITY_RULE
from replay_image_queries import metrics
from replay_reader_queries import compare
from retry_yield import read_events
from rsi import ResearchStrategy, latest_trial

STUDY = "priority_query_replay"
ARMS = ("primary_record", "competing_explanation")
ALTERNATIVE_QUERY = (
    "Identify the author's specific factual assertion and the closest plausible reading that "
    "would change whether a correction is warranted. Plan up to two queries. Use the first "
    "to locate the contemporary record most able to substantiate the assertion. Use the second "
    "to locate a record that can distinguish the competing reading, using the relevant entity, "
    "date and the issuer's terminology. For a timing claim, distinguish the underlying event "
    "from its public announcement. Use fewer queries if one record can decide the issue."
)


def policies_for(base):
    base = ResearchStrategy.decode(policy_for(base, "targeted"))
    return {
        arm: replace(base, search_recipe=recipe).encode()
        for arm, recipe in zip(
            ARMS, (READER_QUERY_RECIPE, ALTERNATIVE_QUERY), strict=True
        )
    }


def available_gaps(db, model):
    return dict(
        db.execute(
            """SELECT p.post, CASE WHEN p.first_outcome IN (?,?) THEN p.first_outcome ELSE t.outcome END
        FROM public_post_priority p LEFT JOIN public_priority_trials t ON t.pick=p.post AND t.model=p.model
        WHERE p.model=? AND p.rule=? AND p.level>=? AND (p.first_outcome IN (?,?) OR t.outcome IN (?,?))
          AND NOT EXISTS (SELECT 1 FROM submissions s WHERE s.mode='public' AND s.post=p.post)
          AND EXISTS (SELECT 1 FROM work w WHERE w.mode='public/'||p.model AND w.post=p.post AND w.retry_at IS NULL)""",
            (
                *OUTCOMES,
                model,
                PRIORITY_RULE,
                LEVEL["specific_record"],
                *OUTCOMES,
                *OUTCOMES,
            ),
        )
    )


def select(page, gaps, excluded, at, limit):
    groups = {"under_eight_hours": [], "older": []}
    for pid, item in {p.post.post_id: p for p in page}.items():
        age = at - item.post.created_at.timestamp()
        if pid in gaps and pid not in excluded and age >= 0:
            groups["under_eight_hours" if age < 8 * 3600 else "older"].append(item)
    eligible = {group: len(items) for group, items in groups.items()}
    for group, items in groups.items():
        groups[group] = sorted(
            items,
            key=lambda p: sha256(
                ("priority-query-v1/" + p.post.post_id).encode()
            ).digest(),
        )[:limit]
    return eligible, groups


def incomplete(path, model, policy_ids, generation):
    events = list(read_events(path))
    if (
        not events
        or events[0].get("event") != STUDY + "_start"
        or events[-1].get("event") != STUDY + "_result"
    ):
        raise ValueError("Recheck requires a finished replay")
    original = events[0]
    if (original["model"], original["policy_ids"], original["generation"]) != (
        model,
        policy_ids,
        generation,
    ):
        raise ValueError("Recheck requires the original model, policies and generation")
    selected = [p for posts in original["selected_posts"].values() for p in posts]
    pairs = [e for e in events if e.get("event") == STUDY + "_pair"]
    if sorted(selected) != sorted(e["post_id"] for e in pairs) or len(
        set(selected)
    ) != len(selected):
        raise ValueError("Recheck requires exactly one recorded pair per selected post")
    return {
        e["post_id"]
        for e in pairs
        if any(e["arms"][a]["outcome"] == "error" for a in ARMS)
    }


def run(args):
    prior = set()
    for path in args.exclude:
        events = list(read_events(path))
        if not events or events[0].get("event") != STUDY + "_start":
            raise ValueError("Expected a frozen priority-query replay cohort")
        prior.update(
            pid for posts in events[0]["selected_posts"].values() for pid in posts
        )
    page, _ = get_public_page(100)
    with closing(
        sqlite3.connect(args.db.resolve().as_uri() + "?mode=ro", uri=True)
    ) as db:
        db.execute("BEGIN")
        trial = latest_trial(db, args.model, "public")
        if trial is None:
            raise ValueError("No formal serving policy")
        gaps = available_gaps(db, args.model)
    policies = policies_for(trial.serving_policy)
    ids = {k: sha256(v.encode()).hexdigest()[:12] for k, v in policies.items()}
    recheck = None
    if args.recheck:
        recheck = incomplete(args.recheck, args.model, ids, trial.generation)
        page = [p for p in page if p.post.post_id in recheck]
    eligible, groups = select(page, gaps, prior, time.time(), args.per_group)
    args.log.parent.mkdir(parents=True, exist_ok=True)
    args.log.touch(mode=0o600, exist_ok=False)
    record(
        args.log,
        event=STUDY + "_start",
        model=args.model,
        generation=trial.generation,
        policy_ids=ids,
        prior_incomplete_posts=None if recheck is None else sorted(recheck),
        eligible=eligible,
        selected_posts={
            g: [p.post.post_id for p in items] for g, items in groups.items()
        },
        initial_or_extra_gap={
            p.post.post_id: gaps[p.post.post_id]
            for items in groups.values()
            for p in items
        },
    )
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = {
            group: [
                pool.submit(
                    compare,
                    post,
                    policies,
                    ARMS if i % 2 == 0 else ARMS[::-1],
                    args.log,
                    study=STUDY,
                )
                for i, post in enumerate(items)
            ]
            for group, items in groups.items()
        }
        result = {
            g: {"eligible": eligible[g], **metrics([j.result() for j in futures], ARMS)}
            for g, futures in jobs.items()
        }
    record(
        args.log,
        event=STUDY + "_result",
        model=args.model,
        generation=trial.generation,
        groups=result,
        recheck_of=args.recheck.name if args.recheck else None,
        prior_incomplete_count=None if recheck is None else len(recheck),
        method="Same concrete original posts, targeted writing policy, source verification "
        "and X precheck. Two preliminary queries maximum per arm. Age measured at cohort selection.",
    )
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--model", required=True)
    cli.add_argument("--log", type=Path, required=True)
    cli.add_argument("--db", type=Path, default=Path(".run/competition.sqlite3"))
    selection = cli.add_mutually_exclusive_group()
    selection.add_argument("--exclude", type=Path, action="append", default=[])
    selection.add_argument(
        "--recheck",
        type=Path,
        help="Repeat both arms on still-visible posts from incomplete pairs.",
    )
    cli.add_argument("--per-group", type=int, choices=range(1, 51), default=4)
    cli.add_argument("--workers", type=int, choices=range(1, 9), default=3)
    args = cli.parse_args()
    os.environ["NOTE_MODEL_NAME"] = args.model
    run(args)
