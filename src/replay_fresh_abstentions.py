"""Compare additional evidence inputs on high-reach formal arrivals with no previous draft."""

import argparse
import json
import os
import sqlite3
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

from cnapi.get_api_eligible_posts import get_public_page
from compete import assess
from data_models import PostWithContext
from iterate import record
from note_writer.write_note import attached_images, reader_suggestions
from public_fresh_reach import FRESH, HIGH
from public_priority_ties import ERRORS
from research_plan import save_plan
from retry_yield import read_events
from rsi import ResearchStrategy, latest_trial, tally

STUDY = "fresh_abstention_inputs"
EXTENSIONS = ("images", "reader_text", "both")


def freeze(db, model, pages, events, now):
    current = latest_trial(db, model, "public")
    if current is None:
        raise ValueError("No serving public policy")
    first = {}
    for e in events:
        if (
            e.get("event") == "draft_attempt"
            and e.get("mode") == "public"
            and e.get("stage") == "initial"
            and e.get("research_model") == model
        ):
            first.setdefault(e["post_id"], e)
    rows = []
    for pid, impressions in db.execute(
        """
        SELECT i.post,i.impressions FROM public_feed_impressions i
        WHERE i.seen_at<=? AND i.seen_at>=i.created AND i.seen_at-i.created<? AND i.impressions>=?
          AND (SELECT max(drafted) FROM public_attempts a WHERE a.post=i.post)=0
          AND NOT EXISTS(SELECT 1 FROM submissions s WHERE s.mode='public' AND s.post=i.post)
        ORDER BY i.seen_at,i.post""",
        (now, FRESH, HIGH),
    ):
        p = pages.get(pid)
        e = first.get(pid, {})
        rows.append(
            {
                "id": pid,
                "initial_views": impressions,
                "intake": e.get("outcome", "unknown"),
                "initial_images": e.get("attached_images"),
                "context": p.model_dump(mode="json") if p else None,
            }
        )
    return {
        "at": now,
        "model": model,
        "policy": current.serving_policy,
        "generation": current.generation,
        "rows": rows,
    }


def policies(entry, base):
    # Keep suggested source URLs in the common description for every arm. Only the request prose varies.
    has_images, has_text = bool(attached_images(entry)), bool(reader_suggestions(entry))
    options = {"repeat": (False, False)}
    if has_images:
        options["images"] = (True, False)
    if has_text:
        options["reader_text"] = (False, True)
    if has_images and has_text:
        options["both"] = (True, True)
    return {
        arm: replace(
            base,
            use_attached_media=images,
            use_request_suggestions=text,
            reader_query=False,
            image_query=False,
        ).encode()
        for arm, (images, text) in options.items()
    }


def compare(row, base, model, trace):
    post = PostWithContext.model_validate(row["context"])
    if post.post.post_id != row["id"]:
        raise ValueError("Frozen original differs from cohort post")
    inputs = policies(post, base)
    arms = {}
    for arm in sorted(
        inputs, key=lambda a: sha256(f"{STUDY}/{row['id']}/{a}".encode()).digest()
    ):
        try:
            decision = assess(
                post,
                trace,
                inputs[arm],
                mode="public",
                research_model=model,
                trace_stage=STUDY + "/" + arm,
            )
            result = {
                "outcome": decision.outcome,
                "drafted": bool(decision.note or decision.generated),
                "verified": decision.note is not None,
                "score": decision.score,
                "all_citations_opened": decision.all_citations_opened,
            }
            if decision.note and decision.outcome == "positive":
                result["note"] = decision.note.model_dump(mode="json")
        except ERRORS as exc:
            result = {
                "outcome": "error",
                "drafted": False,
                "verified": False,
                "score": None,
                "error": type(exc).__name__,
            }
        arms[arm] = result
    record(
        trace, event=STUDY + "_post", post_id=row["id"], intake=row["intake"], arms=arms
    )
    return row["intake"], arms


def counts(results):
    return {
        "attempts": len(results),
        "drafted": sum(r["drafted"] for r in results),
        "verified": sum(r["verified"] for r in results),
        "outcomes": dict(Counter(r["outcome"] for r in results)),
    }


def summary(pairs):
    grouped = defaultdict(list)
    for intake, arms in pairs:
        grouped[intake].append(arms["repeat"])
    comparisons = {}
    for arm in EXTENSIONS:
        matched = [(a["repeat"], a[arm]) for _, a in pairs if arm in a]
        comparisons[arm] = dict(
            posts=len(matched),
            repeat=counts([x for x, _ in matched]),
            treatment=counts([y for _, y in matched]),
            **tally([(x["outcome"], y["outcome"]) for x, y in matched]),
        )
    return {
        "repeat_by_intake": {k: counts(v) for k, v in grouped.items()},
        "comparisons": comparisons,
    }


def run(plan, trace, workers):
    raw = plan.read_bytes()
    frozen = json.loads(raw)
    rows = frozen["rows"]
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate post in cohort")
    selected = [
        r
        for r in rows
        if r["context"] and r["intake"] in ("NO NOTE NEEDED", "NOT ENOUGH EVIDENCE")
    ]
    at = time.time()
    coverage = Counter(
        all_no_draft=len(rows),
        visible=sum(bool(r["context"]) for r in rows),
        included=len(selected),
    )
    ages = Counter()
    for r in selected:
        p = PostWithContext.model_validate(r["context"])
        if p.post.post_id != r["id"]:
            raise ValueError("Frozen context identity mismatch")
        age = at - p.post.created_at.timestamp()
        ages["under_8h" if 0 <= age < 8 * 3600 else "outside_8h"] += 1
    os.environ["NOTE_MODEL_NAME"] = frozen["model"]
    base = ResearchStrategy.decode(frozen["policy"])
    trace.parent.mkdir(parents=True, exist_ok=True)
    trace.touch(mode=0o600, exist_ok=False)
    record(
        trace,
        event=STUDY + "_start",
        model=frozen["model"],
        plan_digest=sha256(raw).hexdigest(),
        coverage=dict(coverage),
    )
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pairs = list(
            pool.map(lambda row: compare(row, base, frozen["model"], trace), selected)
        )
    result = dict(
        model=frozen["model"],
        generation=frozen["generation"],
        coverage=coverage,
        outcomes_at_intake=dict(Counter(r["intake"] for r in rows)),
        ages_at_replay=ages,
        **summary(pairs),
        limits="Model abstentions and X draft prechecks. Replays use evidence visible at recheck time and have no reader labels. The same post can enter multiple input comparisons.",
    )
    record(trace, event=STUDY + "_result", **result)
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="task", required=True)
    f = sub.add_parser("freeze")
    f.add_argument("--plan", type=Path, required=True)
    f.add_argument("--model", required=True)
    f.add_argument("--pages", type=int, choices=range(1, 11), default=5)
    f.add_argument("--db", type=Path, default=Path(".run/competition.sqlite3"))
    f.add_argument("--log", type=Path, default=Path(".run/competition.jsonl"))
    c = sub.add_parser("compare")
    c.add_argument("--plan", type=Path, required=True)
    c.add_argument("--trace", type=Path, required=True)
    c.add_argument("--output", type=Path, required=True)
    c.add_argument("--workers", type=int, choices=range(1, 9), default=4)
    args = cli.parse_args()
    if args.task == "freeze":
        pages, cursor = {}, None
        for _ in range(args.pages):
            batch, cursor = get_public_page(100, cursor)
            pages.update((p.post.post_id, p) for p in batch)
            if not cursor:
                break
        with closing(
            sqlite3.connect(args.db.resolve().as_uri() + "?mode=ro", uri=True)
        ) as db:
            db.row_factory = sqlite3.Row
            db.execute("BEGIN")
            save_plan(
                args.plan,
                freeze(db, args.model, pages, read_events(args.log), time.time()),
            )
    else:
        save_plan(args.output, run(args.plan, args.trace, args.workers))
