"""Compare a single writing instruction on fresh research into previously X-scored posts."""

import argparse
import json
import os
import sqlite3
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import dotenv

import rsi
from cnapi.get_api_eligible_posts import get_eligible_page
from compete import assess
from iterate import record
from replay_feedback_revisions import TRAITS
from retry_yield import read_events, scored_versions


def compare(post, base, trait, log):
    pid = post.post.post_id
    arms = ["control", "detail"]
    if sha256(("order/" + pid).encode()).digest()[0] % 2:
        arms.reverse()
    drafts = {}
    for arm in arms:
        strategy = base
        if arm == "detail":
            strategy = replace(
                base, instruction=(base.instruction + "\n" + TRAITS[trait]).strip()
            )
        drafts[arm] = assess(post, log, strategy.encode(), mode="test")
    record(
        log,
        event="detail_research_pair",
        post_id=pid,
        outcomes={a: d.outcome for a, d in drafts.items()},
    )
    return drafts


def run(args):
    os.environ["NOTE_MODEL_NAME"] = args.model
    with sqlite3.connect(args.db.resolve().as_uri() + "?mode=ro", uri=True) as db:
        trial = rsi.latest_trial(db, args.model)
        if not trial:
            raise ValueError("No qualification experiment for this model")
        eligible = {
            pid
            for (pid,) in db.execute(
                """
            SELECT post FROM work WHERE mode=:work AND retry_at IS NULL
            EXCEPT SELECT post FROM submissions WHERE mode='test'
            EXCEPT SELECT post FROM quality_assignments WHERE generation=:gen AND mode='test'
            EXCEPT SELECT post FROM pairs WHERE generation=:gen
            EXCEPT SELECT post FROM revision_pilot WHERE model=:model
            EXCEPT SELECT post FROM author_context_trials WHERE model=:model
            EXCEPT SELECT post FROM score_retry_cases WHERE model=:model
        """,
                {
                    "work": "test/" + args.model,
                    "model": args.model,
                    "gen": trial.generation,
                },
            )
        }
    history = scored_versions(read_events(args.history))
    eligible.intersection_update(
        pid
        for pid, drafts in history.items()
        if all(score <= 0 for _, score, _ in drafts)
    )
    for previous in args.exclude:
        rows = [json.loads(line) for line in previous.read_text().splitlines()]
        tested = {
            r["post_id"] for r in rows if r.get("event") == "detail_research_pair"
        }
        result = rows[-1] if rows else {}
        if (
            result.get("event") != "design_replay_result"
            or result.get("candidate_policy") != TRAITS[args.trait]
            or result.get("model", args.model) != args.model
            or len(tested) != result.get("selected")
            or not tested
        ):
            raise ValueError(
                "Excluding posts requires a completed replay of the same instruction and model"
            )
        eligible.difference_update(tested)
    posts = {}
    cursor = None
    for _ in range(args.pages):
        page, cursor = get_eligible_page(100, cursor)
        posts.update((p.post.post_id, p) for p in page if p.post.post_id in eligible)
        if not cursor:
            break
    chosen = sorted(posts, key=lambda pid: sha256((args.seed + pid).encode()).digest())[
        : args.posts
    ]
    args.log.parent.mkdir(parents=True, exist_ok=True)
    args.log.touch(exist_ok=False)
    record(
        args.log,
        event="detail_research_started",
        available=len(posts),
        selected=len(chosen),
        seed=args.seed,
        trait=args.trait,
        model=args.model,
    )
    base = rsi.ResearchStrategy.decode(trial.serving_policy)
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        results = list(
            executor.map(
                lambda pid: compare(posts[pid], base, args.trait, args.log), chosen
            )
        )
    record(
        args.log,
        event="design_replay_result",
        dimension="checkable_evidence_detail"
        if args.trait == "evidence_detail"
        else "research_trait",
        candidate_policy=TRAITS[args.trait],
        model=args.model,
        trait=args.trait,
        parent_generation=trial.generation,
        sample="Completed unsubmitted qualification posts with a nonpositive verified draft, excluding assigned qualification, revision, score and author trials. Fresh research in both arms.",
        selected=len(chosen),
        arm_drafted={
            a: sum(d[a].generated for d in results) for a in ("control", "detail")
        },
        arm_outcomes={
            a: dict(Counter(d[a].outcome for d in results))
            for a in ("control", "detail")
        },
        **rsi.tally([(d["control"].outcome, d["detail"].outcome) for d in results]),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--db", type=Path, default=Path(".run/competition.sqlite3"))
    cli.add_argument("--history", type=Path, default=Path(".run/competition.jsonl"))
    cli.add_argument("--log", type=Path, required=True)
    cli.add_argument("--model", required=True)
    cli.add_argument("--trait", choices=sorted(TRAITS), required=True)
    cli.add_argument("--seed", default="public-evidence-detail-v1")
    cli.add_argument("--exclude", action="append", type=Path, default=[])
    cli.add_argument(
        "--posts", type=int, choices=range(1, 101), default=16, metavar="1..100"
    )
    cli.add_argument(
        "--workers", type=int, choices=range(1, 9), default=4, metavar="1..8"
    )
    cli.add_argument(
        "--pages", type=int, choices=range(1, 31), default=12, metavar="1..30"
    )
    dotenv.load_dotenv()
    os.umask(0o077)
    run(cli.parse_args())
