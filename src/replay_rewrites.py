"""Compare rewrite strategies on archived, X-rejected drafts using evaluation only."""

import argparse
import json
import math
import os
import sqlite3
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from statistics import median

import dotenv

import rsi
from cnapi.get_api_eligible_posts import get_eligible_page
from data_models import ProposedMisleadingNote
from iterate import evaluate, record
from note_writer.write_note import research_post_and_write_note


def rejected_drafts(paths):
    drafts = {}
    for path in paths:
        pending = {}
        for line in path.read_text().splitlines():
            row = json.loads(line)
            post, kind = row.get("post_id"), row["event"]
            if kind in {"decision", "revision"}:
                pending[post] = (
                    row.get("draft")
                    if row.get("outcome") in {"model_pass", "passed"}
                    else None
                )
            elif kind in {"evaluation", "evaluation_error"}:
                text = pending.pop(post, None)
                score = row.get("claim_opinion_score")
                if (
                    kind == "evaluation"
                    and text
                    and score is not None
                    and math.isfinite(score)
                    and score <= 0
                ):
                    drafts.setdefault(post, (text, score))
    return drafts


def sample(args):
    drafts = rejected_drafts(args.from_log)
    with sqlite3.connect(args.db.resolve().as_uri() + "?mode=ro", uri=True) as db:
        done = {
            post
            for (post,) in db.execute(
                "SELECT post FROM work WHERE mode=? AND retry_at IS NULL",
                ("test/" + args.model,),
            )
        }
        submitted = {
            post
            for (post,) in db.execute("SELECT post FROM submissions WHERE mode='test'")
        }
    eligible = (drafts.keys() & done) - submitted
    if not eligible:
        return []
    matches = {}
    cursor = None
    for _ in range(args.pages):
        page, cursor = get_eligible_page(50, cursor)
        matches.update({p.post.post_id: p for p in page if p.post.post_id in eligible})
        if not cursor or len(matches) == len(eligible):
            break
    ordered = sorted(
        matches, key=lambda post: sha256((args.seed + "/" + post).encode()).digest()
    )
    return [(matches[p], *drafts[p]) for p in ordered[: args.posts]]


def compare(item, log):
    post, text, original_score = item
    rejected = ProposedMisleadingNote(
        post_id=post.post.post_id, note_text=text, misleading_tags=[]
    )
    # Alternate call order by post. Reuse X's score if both arms return identical wording.
    arms = ["control", "revisit"]
    if sha256(post.post.post_id.encode()).digest()[0] % 2:
        arms.reverse()
    cache = {text: original_score}
    outcomes = {}
    for arm in arms:
        result = research_post_and_write_note(
            post, rejected=rejected, claim_first=True, revisit_sources=arm == "revisit"
        )
        score = None
        if result.note:
            if result.note.note_text not in cache:
                cache[result.note.note_text] = evaluate(log, result.note)
            score = cache[result.note.note_text]
            if score is not None and not math.isfinite(score):
                score = None
            outcome = (
                "error"
                if score is None
                else ("positive" if score > 0 else "nonpositive")
            )
        else:
            outcome = "error" if result.error else result.refusal or "error"
        outcomes[arm] = {"outcome": outcome, "score": score}
    record(
        log,
        event="rewrite_pair",
        post_id=post.post.post_id,
        original_score=original_score,
        **outcomes,
    )
    return outcomes


def summary(results):
    pairs = [(r["control"]["outcome"], r["revisit"]["outcome"]) for r in results]
    deltas = [
        r["revisit"]["score"] - r["control"]["score"]
        for r in results
        if all(r[a]["score"] is not None for a in ("control", "revisit"))
    ]
    return {
        **rsi.tally(pairs),
        "both_scored": len(deltas),
        "median_score_delta_if_both_scored": median(deltas) if deltas else None,
        "arm_outcomes": {
            a: dict(Counter(r[a]["outcome"] for r in results))
            for a in ("control", "revisit")
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-log", type=Path, action="append", required=True)
    parser.add_argument("--db", type=Path, default=Path(".run/competition.sqlite3"))
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument(
        "--posts", type=int, choices=range(1, 101), default=12, metavar="1..100"
    )
    parser.add_argument(
        "--pages", type=int, choices=range(1, 31), default=12, metavar="1..30"
    )
    parser.add_argument(
        "--workers", type=int, choices=range(1, 9), default=3, metavar="1..8"
    )
    parser.add_argument("--seed", default="revisit-v1")
    args = parser.parse_args()
    dotenv.load_dotenv()
    os.umask(0o077)
    os.environ["NOTE_MODEL_NAME"] = args.model
    items = sample(args)
    args.log.parent.mkdir(parents=True, exist_ok=True)
    record(
        args.log,
        event="rewrite_replay_started",
        model=args.model,
        seed=args.seed,
        sample=len(items),
    )
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(lambda item: compare(item, args.log), items))
    record(args.log, event="rewrite_replay_result", **summary(results))


if __name__ == "__main__":
    main()
