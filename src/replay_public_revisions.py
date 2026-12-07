"""Test whether permitting a new source helps rewrite an X-rejected formal draft."""

import argparse
import json
import math
import os
import sqlite3
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path

import dotenv

from cnapi.get_api_eligible_posts import get_public_page
from data_models import ProposedMisleadingNote
from iterate import record
from replay_rewrites import compare_arms
from retry_yield import read_events
from rsi import tally


def select(db, model, page, now, limit, excluded):
    # The best stored nonpositive score determines the frozen original; the rewriting
    # model sees only the original text, post context and its assigned source scope.
    by_post = {}
    for pid, text, score, digest in db.execute(
        """SELECT e.post,e.draft,e.score,e.digest FROM learning_examples e
           WHERE e.model=? AND e.mode='public' AND e.positive=0 AND e.score<=0
           AND NOT EXISTS(SELECT 1 FROM submissions s WHERE s.mode='public' AND s.post=e.post)
           ORDER BY e.post,e.score DESC,e.digest""",
        (model,),
    ):
        if math.isfinite(score) and sha256(text.encode()).hexdigest() == digest:
            by_post.setdefault(pid, (text, score, digest))
    visible = {item.post.post_id: item for item in page if item.post.post_id in by_post}
    groups = {"under_8h": [], "at_least_8h": []}
    for pid in sorted(
        visible, key=lambda p: sha256(("formal-revision-scope/" + p).encode()).digest()
    ):
        age = now - visible[pid].post.created_at.timestamp()
        if pid in excluded or age < 0:
            continue
        groups["under_8h" if age < 8 * 3600 else "at_least_8h"].append(pid)
    sizes = {group: len(posts) for group, posts in groups.items()}
    return sizes, {
        group: [(visible[pid], *by_post[pid]) for pid in posts[:limit]]
        for group, posts in groups.items()
    }


def summarize(pairs):
    return {
        "selected": len(pairs),
        **tally([(p["original"]["outcome"], p["expand"]["outcome"]) for p in pairs]),
        "arms": {
            arm: {
                "drafted": sum(p[arm]["drafted"] for p in pairs),
                "verified_with_new_url": sum(
                    p[arm]["verified_with_new_url"] for p in pairs
                ),
                "outcomes": dict(Counter(p[arm]["outcome"] for p in pairs)),
            }
            for arm in ("original", "expand")
        },
    }


def run(db, model, log, limit, workers, exclude):
    os.environ["NOTE_MODEL_NAME"] = model
    excluded = set()
    for path in exclude:
        start = next(
            (e for e in read_events(path) if e.get("event") == "formal_revision_start"),
            None,
        )
        if start is None:
            raise ValueError(f"Missing formal revision cohort in {path.name}")
        for ids in start["selected_posts"].values():
            excluded.update(ids)
    page, _ = get_public_page(100)
    visible, groups = select(db, model, page, time.time(), limit, excluded)
    log.parent.mkdir(exist_ok=True, parents=True)
    log.touch(mode=0o600, exist_ok=False)
    record(
        log,
        event="formal_revision_start",
        model=model,
        selected_posts={
            group: [item.post.post_id for item, *_ in rows]
            for group, rows in groups.items()
        },
        selected_digests={
            item.post.post_id: digest
            for rows in groups.values()
            for item, _, _, digest in rows
        },
    )

    def compare(item):
        post, text, score, _ = item
        original = ProposedMisleadingNote(
            post_id=post.post.post_id, note_text=text, misleading_tags=[]
        )
        results = compare_arms(
            post,
            original,
            score,
            log,
            {arm: {"revision_source_scope": arm} for arm in ("original", "expand")},
            seed="formal-revision-scope/",
        )
        record(
            log, event="formal_revision_pair", post_id=post.post.post_id, arms=results
        )
        return results

    with ThreadPoolExecutor(max_workers=workers) as pool:
        report = {
            group: summarize(list(pool.map(compare, items)))
            for group, items in groups.items()
        }
    result = {
        "model": model,
        "groups": report,
        "visible_after_exclusions": visible,
        "population": "Unsubmitted posts on the current formal feed with a stored verified, nonpositive X-scored draft. Group by post age at selection. Older posts may have additional evidence available now.",
        "endpoint": "Independent verification and positive X precheck. Both arms recheck the original claim with search. Only expand may add a different supporting URL. No replay drafts are submitted.",
    }
    record(log, event="formal_revision_result", **result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=Path(".run/competition.sqlite3"))
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument(
        "--posts-per-age-group",
        type=int,
        choices=range(1, 101),
        default=8,
        metavar="1..100",
    )
    parser.add_argument(
        "--workers", type=int, choices=range(1, 9), default=3, metavar="1..8"
    )
    parser.add_argument("--exclude", type=Path, action="append", default=[])
    args = parser.parse_args()
    dotenv.load_dotenv()
    with sqlite3.connect(args.db.resolve().as_uri() + "?mode=ro", uri=True) as db:
        print(
            json.dumps(
                run(
                    db,
                    args.model,
                    args.log,
                    args.posts_per_age_group,
                    args.workers,
                    args.exclude,
                )
            )
        )
