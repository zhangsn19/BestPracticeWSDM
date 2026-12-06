"""Compare two research models on the same test posts using a fixed verifier and X precheck."""

import argparse
import json
import math
import os
import sqlite3
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path

import dotenv

import rsi
from cnapi.get_api_eligible_posts import get_eligible_page
from compete import assess
from iterate import record


def previously_scored(directory):
    scores = {}
    for path in sorted(directory.glob("*.jsonl")):
        mode = None
        with path.open() as stream:
            for line in stream:
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                kind = row.get("event")
                if kind == "batch":
                    mode = row.get("mode")
                elif kind == "started":
                    mode = None
                elif kind == "public_feed_available":
                    mode = "public"
                elif kind in {"candidates", "qualification_status"} or (
                    mode is None and kind == "revision"
                ):
                    # The older iterate.py qualification and revision paths use the test feed.
                    mode = "test"
                elif kind == "evaluation" and mode == "test":
                    post = row["post_id"]
                    score = row.get("claim_opinion_score")
                    if isinstance(score, (int, float)) and math.isfinite(score):
                        scores[post] = max(scores.get(post, float("-inf")), score)
    return scores


def excluded_posts(paths):
    previous = set()
    for path in paths:
        with path.open() as stream:
            pairs = set()
            selected = None
            for line in stream:
                row = json.loads(line)
                if row.get("event") == "research_model_pair":
                    pairs.add(row["post_id"])
                elif (
                    row.get("event") == "design_replay_result"
                    and row.get("dimension") == "research_model"
                ):
                    selected = row["selected"]
            if len(pairs) != selected:
                raise ValueError(f"Incomplete model replay: {path}")
            previous.update(pairs)
    return previous


def arm_outcomes(pairs):
    return {
        arm: dict(Counter(pair[index] for pair in pairs))
        for index, arm in enumerate(("incumbent", "challenger"))
    }


def run(args):
    os.environ["NOTE_MODEL_NAME"] = args.verifier
    with sqlite3.connect(args.db.resolve().as_uri() + "?mode=ro", uri=True) as db:
        experiment = db.execute(
            "SELECT generation,incumbent,challenger,phase FROM experiments WHERE model=? ORDER BY generation DESC LIMIT 1",
            (args.incumbent,),
        ).fetchone()
        if not experiment:
            raise ValueError(f"No existing experiment for incumbent {args.incumbent}")
        gen, incumbent, challenger, phase = experiment
        candidates = {
            p
            for (p,) in db.execute(
                """
            SELECT post FROM work WHERE mode=? AND retry_at IS NULL
            EXCEPT SELECT post FROM submissions WHERE mode='test'
            EXCEPT SELECT post FROM pairs WHERE generation=?
            EXCEPT SELECT post FROM quality_assignments WHERE mode='test' AND generation=?""",
                ("test/" + args.incumbent, gen, gen),
            )
        }
    instruction = challenger if phase == "promoted" else incumbent
    scores = previously_scored(args.db.parent)
    posts = {}
    cursor = None
    for _ in range(args.pages):
        page, cursor = get_eligible_page(100, cursor)
        posts.update((p.post.post_id, p) for p in page if p.post.post_id in candidates)
        if not cursor or len(posts) == len(candidates):
            break
    # Restrict the scored stratum to its upper quartile before drawing the sample.
    scored = sorted(
        (p for p in posts if scores.get(p, 1) <= 0), key=lambda p: (-scores[p], p)
    )
    strata = {
        "high_nonpositive": scored[: (len(scored) + 3) // 4],
        "no_historical_score": posts.keys() - scores.keys(),
    }
    excluded = excluded_posts(args.exclude_replay)
    strata = {label: set(ids) - excluded for label, ids in strata.items()}
    chosen = [
        (label, p)
        for label, ids in strata.items()
        for p in sorted(ids, key=lambda v: sha256((args.seed + v).encode()).digest())[
            : args.per_stratum
        ]
    ]
    args.log.parent.mkdir(parents=True, exist_ok=True)
    args.log.touch(exist_ok=False)
    record(
        args.log,
        event="model_replay_started",
        generation=gen,
        eligible={k: len(v) for k, v in strata.items()},
        selected=len(chosen),
        seed=args.seed,
        excluded_prior_posts=len(excluded),
        verifier=args.verifier,
        incumbent=args.incumbent,
        challenger=args.challenger,
    )

    def pair(item):
        stratum, post = item
        models = [args.incumbent, args.challenger]
        if sha256(post.encode()).digest()[0] % 2:
            models.reverse()
        drafts = {
            model: assess(
                posts[post], args.log, instruction, mode="test", research_model=model
            )
            for model in models
        }
        outcomes = [drafts[m].outcome for m in (args.incumbent, args.challenger)]
        record(
            args.log,
            event="research_model_pair",
            post_id=post,
            stratum=stratum,
            incumbent=outcomes[0],
            challenger=outcomes[1],
            incumbent_score=drafts[args.incumbent].score,
            challenger_score=drafts[args.challenger].score,
        )
        return stratum, outcomes

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(pair, chosen))
    paired_outcomes = [outcome for _, outcome in results]
    record(
        args.log,
        event="design_replay_result",
        parent_generation=gen,
        dimension="research_model",
        candidate_policy=f"Research and compose using {args.challenger}, with the verifier fixed to {args.verifier}.",
        incumbent_model=args.incumbent,
        challenger_model=args.challenger,
        verifier=args.verifier,
        sample="Completed, unsubmitted test posts outside current paired and assigned trials; stratified on historical X score.",
        selected=len(chosen),
        by_stratum={
            k: rsi.tally([outcome for label, outcome in results if k == label])
            for k in strata
        },
        arm_outcomes=arm_outcomes(paired_outcomes),
        **rsi.tally(paired_outcomes),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=Path(".run/competition.sqlite3"))
    parser.add_argument(
        "--exclude-replay",
        type=Path,
        action="append",
        default=[],
        help="Exclude all posts in a completed prior model replay (repeatable)",
    )
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--incumbent", required=True)
    parser.add_argument("--challenger", required=True)
    parser.add_argument("--verifier", required=True)
    parser.add_argument(
        "--per-stratum", type=int, choices=range(1, 101), default=12, metavar="1..100"
    )
    parser.add_argument(
        "--workers", type=int, choices=range(1, 9), default=4, metavar="1..8"
    )
    parser.add_argument("--pages", type=int, default=12)
    parser.add_argument("--seed", default="research-model-v1/")
    args = parser.parse_args()
    if args.incumbent == args.challenger:
        parser.error("Choose two different research models")
    dotenv.load_dotenv()
    os.umask(0o077)
    run(args)
