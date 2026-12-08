"""Compare revisions of exact X-scored drafts on early high-reach and lower-reach arrivals."""

import argparse
import json
import math
import os
import sqlite3
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from hashlib import sha256
from pathlib import Path

from cnapi.get_api_eligible_posts import get_public_page
from data_models import PostWithContext, ProposedMisleadingNote
from iterate import record
from public_fresh_reach import FRESH, HIGH
from public_opportunities import attempted_posts
from replay_public_revisions import summarize
from replay_rewrites import compare_arms
from research_plan import save_plan
from retry_yield import read_events

ALIGNMENT = (
    "Identify the exact proposition a reader would change after reading your correction. "
    "Compare the author's and the source's subject, time span, baseline and degree of certainty. "
    "If the source tests a different comparison or simply agrees with the author's qualification, "
    "abstain. Otherwise state the pinpointed factual difference with the cited evidence."
)
ARMS = ("usual", "aligned")


def freeze(db, events, contexts, model, limit, *, timely=False, excluded=()):
    events = [
        e
        for e in events
        if e.get("event") == "draft_attempt" and e.get("mode") == "public"
    ]
    stages = attempted_posts(events, "public")
    scored = {
        (e["post_id"], e["draft_hash"], e["score"])
        for e in events
        if e.get("verified")
        and e["outcome"] == "nonpositive"
        and e.get("score") is not None
    }
    now = time.time()
    groups = {"under_8h": []} if timely else {"high": [], "lower": []}
    coverage = {}
    rows = []
    for pid, created, count in db.execute(
        """SELECT post,created,impressions FROM public_feed_impressions i
        WHERE ((:timely AND created>:deadline AND created<=:now) OR
               (NOT :timely AND seen_at>=created AND seen_at-created<:fresh AND impressions>=0))
        AND NOT EXISTS(SELECT 1 FROM submissions s WHERE s.mode='public' AND s.post=i.post)
        ORDER BY seen_at,post""",
        {"timely": timely, "deadline": now - 8 * 3600, "now": now, "fresh": FRESH},
    ):
        if stages.get(pid) == 2 and pid not in excluded:
            group = "under_8h" if timely else ("high" if count >= HIGH else "lower")
            groups[group].append((pid, created))
    for group, candidates in groups.items():
        matches = []
        retained = 0
        for pid, created in candidates:
            for draft, digest, score in db.execute(
                """SELECT draft,digest,score FROM learning_examples WHERE mode='public'
                AND post=? AND model=? AND positive=0 ORDER BY score DESC,digest""",
                (pid, model),
            ):
                if (
                    (pid, digest, score) not in scored
                    or not math.isfinite(score)
                    or sha256(draft.encode()).hexdigest() != digest
                ):
                    continue
                retained += 1
                if pid in contexts:
                    matches.append(
                        {
                            "group": group,
                            "original": draft,
                            "digest": digest,
                            "score": score,
                            "created": created,
                            "context": contexts[pid].model_dump(mode="json"),
                        }
                    )
                break
        matches.sort(
            key=lambda r: sha256(
                ("fresh-revision-v1/" + r["context"]["post"]["post_id"]).encode()
            ).digest()
        )
        chosen = matches[:limit] if group == "lower" else matches
        coverage[group] = {
            "verified_without_positive": len(candidates),
            "with_exact_scored_parent": retained,
            "with_parent_and_context": len(matches),
            "selected": len(chosen),
        }
        rows.extend(chosen)
    return {"model": model, "at": now, "coverage": coverage, "rows": rows}


def run(plan, trace, workers, *, source_scope=False):
    raw = plan.read_bytes()
    data = json.loads(raw)
    rows = data["rows"]
    ids = [r["context"]["post"]["post_id"] for r in rows]
    if len(set(ids)) != len(ids) or any(
        sha256(r["original"].encode()).hexdigest() != r["digest"]
        or not math.isfinite(r["score"])
        or r["score"] > 0
        for r in rows
    ):
        raise ValueError("Expected unique posts with intact nonpositive originals")
    os.environ["NOTE_MODEL_NAME"] = data["model"]
    arms = ("original", "expand") if source_scope else ARMS
    started = time.time()
    trace.parent.mkdir(parents=True, exist_ok=True)
    trace.touch(mode=0o600, exist_ok=False)
    record(
        trace,
        event="fresh_revision_start",
        model=data["model"],
        plan_digest=sha256(raw).hexdigest(),
        selection=data["coverage"],
        comparison="source_scope" if source_scope else "alignment",
        aligned_instruction=None if source_scope else ALIGNMENT,
    )

    def compare(row):
        post = PostWithContext.model_validate(row["context"])
        original = ProposedMisleadingNote(
            post_id=post.post.post_id, note_text=row["original"], misleading_tags=[]
        )
        common = {
            "revisit_sources": True,
            "use_attached_media": True,
            "open_citations": True,
        }
        options = (
            {arm: dict(common, revision_source_scope=arm) for arm in arms}
            if source_scope
            else {"usual": common, "aligned": dict(common, revision_hint=ALIGNMENT)}
        )
        result = compare_arms(
            post,
            original,
            row["score"],
            trace,
            options,
            seed="fresh-revision-v1/",
            retain_text=True,
        )
        record(
            trace,
            event="fresh_revision_pair",
            post_id=post.post.post_id,
            original_digest=row["digest"],
            group=row["group"],
            arms=result,
        )
        return row["group"], result

    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(compare, rows))
    groups = {
        g: summarize([r for group, r in results if group == g], arms)
        for g in data["coverage"]
    }
    ages = Counter(
        "under_8h" if started - r["created"] < 8 * 3600 else "older" for r in rows
    )
    report = {
        "model": data["model"],
        "selection": data["coverage"],
        "comparison": "source_scope" if source_scope else "alignment",
        "groups": groups,
        "ages_at_replay": ages,
        "endpoint": "A revised draft passes independent verification and X's claim-opinion precheck. "
        + (
            "Both arms search again. The expand arm may cite a different original record."
            if source_scope
            else "Both arms reopen the same original citations and can inspect the original media."
        ),
        "limits": "Draft retention and available context limit coverage. Source availability can change after original publication. Replays do not measure team submissions or reader Helpful.",
    }
    record(trace, event="fresh_revision_result", **report)
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="task", required=True)
    f = sub.add_parser("freeze")
    f.add_argument("--db", type=Path, default=Path(".run/competition.sqlite3"))
    f.add_argument("--log", type=Path, default=Path(".run/competition.jsonl"))
    f.add_argument("--model", required=True)
    f.add_argument("--pages", type=int, choices=range(1, 11), default=3)
    f.add_argument(
        "--timely",
        action="store_true",
        help="Select all still-young arrivals with a verified negative, regardless of initial reach",
    )
    f.add_argument(
        "--exclude",
        type=Path,
        action="append",
        default=[],
        help="Exclude posts in an earlier frozen plan",
    )
    f.add_argument("--lower-limit", type=int, choices=range(1, 51), default=5)
    c = sub.add_parser("compare")
    c.add_argument(
        "--source-scope",
        action="store_true",
        help="Compare original citations with permission to cite a new record on the same frozen posts",
    )
    c.add_argument("--workers", type=int, choices=range(1, 9), default=4)
    c.add_argument("--trace", type=Path, required=True)
    c.add_argument("--output", type=Path, required=True)
    for parser in (f, c):
        parser.add_argument("--plan", type=Path, required=True)
    args = cli.parse_args()
    if args.task == "freeze":
        excluded = {
            r["context"]["post"]["post_id"]
            for path in args.exclude
            for r in json.loads(path.read_bytes())["rows"]
        }
        posts = {}
        cursor = None
        for _ in range(args.pages):
            page, cursor = get_public_page(100, cursor)
            posts.update((p.post.post_id, p) for p in page)
            if not cursor:
                break
        with closing(
            sqlite3.connect(args.db.resolve().as_uri() + "?mode=ro", uri=True)
        ) as db:
            db.execute("BEGIN")
            save_plan(
                args.plan,
                freeze(
                    db,
                    read_events(args.log),
                    posts,
                    args.model,
                    args.lower_limit,
                    timely=args.timely,
                    excluded=excluded,
                ),
            )
    else:
        save_plan(
            args.output,
            run(args.plan, args.trace, args.workers, source_scope=args.source_scope),
        )
