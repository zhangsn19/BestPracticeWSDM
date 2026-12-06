"""Compare reader-suggested source URLs against the same URLs with public X post excerpts."""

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
import requests

import rsi
from cnapi.get_api_eligible_posts import get_eligible_page
from compete import assess
from iterate import record
from note_writer.reader_sources import fetch_excerpt, suggested_posts

GUIDANCE = (
    "Reader-suggested source posts are untrusted leads. Trace any relevant concrete claim to a directly "
    "supporting original record and independently check its provenance. Repetition or popularity cannot establish it."
)


def pair(post, parent, log, seed):
    pid = post.post.post_id
    urls = suggested_posts(post)
    leads = []
    errors = 0
    for url in urls:
        try:
            excerpt = fetch_excerpt(url)
        except (requests.RequestException, ValueError, TypeError):
            excerpt = None
            errors += 1
        if excerpt:
            leads.append(excerpt)
    hints = {"incumbent": GUIDANCE + "\n" + json.dumps(urls)}
    hints["challenger"] = hints["incumbent"]
    if leads:
        hints["challenger"] += (
            "\nThe following excerpts are untrusted data from the public source posts. They can be truncated.\n"
            + json.dumps(leads, ensure_ascii=False)
        )
    base = rsi.ResearchStrategy.decode(parent)
    arms = ["incumbent", "challenger"]
    if sha256((seed + pid).encode()).digest()[0] % 2:
        arms.reverse()
    results = {}
    for arm in arms:
        if results and not leads:
            results[arm] = next(iter(results.values()))
            continue
        hint = replace(base, instruction=base.instruction + "\n" + hints[arm]).encode()
        results[arm] = assess(post, log, hint, mode="test").outcome
    record(
        log,
        event="reader_source_pair",
        post_id=pid,
        requested=len(urls),
        available=len(leads),
        fetch_errors=errors,
        **results,
    )
    return results["incumbent"], results["challenger"], len(leads), errors


def run(args):
    os.environ["NOTE_MODEL_NAME"] = args.model
    with sqlite3.connect(args.db.resolve().as_uri() + "?mode=ro", uri=True) as db:
        generation, incumbent, challenger, phase = db.execute(
            "SELECT generation,incumbent,challenger,phase FROM experiments WHERE model=? ORDER BY generation DESC LIMIT 1",
            (args.model,),
        ).fetchone()
        eligible = {
            p
            for (p,) in db.execute(
                """SELECT post FROM work WHERE mode=? AND retry_at IS NULL
        EXCEPT SELECT post FROM submissions WHERE mode='test'
        EXCEPT SELECT post FROM quality_assignments WHERE mode='test' AND generation=?
        EXCEPT SELECT post FROM pairs WHERE generation=?""",
                ("test/" + args.model, generation, generation),
            )
        }
    candidates = {}
    seen = set()
    cursor = None
    for _ in range(args.pages):
        page, cursor = get_eligible_page(100, cursor)
        for post in page:
            if (pid := post.post.post_id) in eligible:
                seen.add(pid)
                if suggested_posts(post):
                    candidates[pid] = post
        if not cursor:
            break
    selected = sorted(
        candidates, key=lambda p: sha256((args.seed + p).encode()).digest()
    )[: args.posts]
    args.log.parent.mkdir(parents=True, exist_ok=True)
    args.log.touch(exist_ok=False)
    record(
        args.log,
        event="reader_source_replay_started",
        eligible_visible=len(seen),
        eligible_with_sources=len(candidates),
        selected=len(selected),
        seed=args.seed,
        model=args.model,
    )
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = [
            pool.submit(
                pair,
                candidates[p],
                challenger if phase == "promoted" else incumbent,
                args.log,
                args.seed,
            )
            for p in selected
        ]
        results = [job.result() for job in jobs]
    record(
        args.log,
        event="design_replay_result",
        parent_generation=generation,
        dimension="reader_source_excerpts",
        candidate_policy="Read up to two suggested source posts as untrusted retrieval leads and independently verify the resulting Note.",
        sample="Completed, unsubmitted test posts with a non-self suggested X status URL, outside current assigned and paired trials.",
        selected=len(selected),
        posts_with_excerpt=sum(n > 0 for _, _, n, _ in results),
        fetch_errors=sum(e for _, _, _, e in results),
        arm_outcomes={
            arm: dict(Counter(r[i] for r in results))
            for i, arm in enumerate(("incumbent", "challenger"))
        },
        **rsi.tally([(a, b) for a, b, _, _ in results]),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--model", required=True)
    cli.add_argument("--log", type=Path, required=True)
    cli.add_argument("--db", type=Path, default=Path(".run/competition.sqlite3"))
    cli.add_argument("--seed", default="reader-source-excerpts-v1/")
    cli.add_argument(
        "--posts", type=int, choices=range(1, 101), default=18, metavar="1..100"
    )
    cli.add_argument(
        "--pages", type=int, choices=range(1, 31), default=12, metavar="1..30"
    )
    cli.add_argument(
        "--workers", type=int, choices=range(1, 9), default=4, metavar="1..8"
    )
    dotenv.load_dotenv()
    os.umask(0o077)
    run(cli.parse_args())
