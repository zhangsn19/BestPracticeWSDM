"""Find formal abstentions with a predictable event update and compare fresh searches."""

import argparse
import json
import os
import sqlite3
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

from cnapi.get_api_eligible_posts import get_public_page
from compete import assess
from data_models import PostWithContext
from iterate import record
from public_event_updates import predict
from public_fresh_reach import FRESH, HIGH
from public_game_results import fixture
from public_opportunities import attempt_history
from public_post_priority import context_input
from public_priority_ties import ERRORS
from research_plan import save_plan
from retry_yield import read_events
from rsi import ResearchStrategy, latest_trial, tally

STUDY = "open_event_research"
GUIDANCE = (
    "A blind first reading identified a potentially unresolved public event. Search the identified issuer "
    "for its original, time-stamped result. Check whether that finding actually became available after the "
    "post and before this research. Verify the specific event, date, source and what changed. Retain any "
    "qualification that was accurate when written. If the post simply describes a true earlier state and "
    "an update would add no material context, abstain. Never say a prediction was a false factual claim "
    "merely because of the result. Write only if the verified new information changes the reader's interpretation."
)


def freeze(db, log, pages, model, at, limit):
    trial = latest_trial(db, model, "public")
    if not trial:
        raise ValueError("Missing serving public policy")
    _, initial = attempt_history(read_events(log), "public")
    groups = {"still_young": [], "older_high": [], "older_other": []}
    counts = Counter()
    for pid, seen, created, reach in db.execute(
        """
        SELECT i.post,i.seen_at,i.created,i.impressions FROM public_feed_impressions i
        WHERE i.seen_at<=? AND i.seen_at>=i.created AND i.created<=?
          AND (SELECT max(a.drafted) FROM public_attempts a WHERE a.post=i.post)=0
          AND NOT EXISTS(SELECT 1 FROM submissions s WHERE s.mode='public' AND s.post=i.post)
        ORDER BY i.seen_at,i.post""",
        (at, at),
    ):
        if initial.get(pid) not in ("NO NOTE NEEDED", "NOT ENOUGH EVIDENCE"):
            continue
        high = seen - created < FRESH and reach is not None and reach >= HIGH
        bucket = (
            "still_young"
            if at - created < 8 * 3600
            else "older_high"
            if high
            else "older_other"
        )
        counts[bucket] += 1
        if p := pages.get(pid):
            groups[bucket].append(
                {
                    "post": pid,
                    "group": bucket,
                    "early_high": high,
                    "first": initial[pid],
                    "context": p.model_dump(mode="json"),
                }
            )
    rows = []
    for bucket, members in groups.items():
        members.sort(key=lambda r: sha256((STUDY + "/" + r["post"]).encode()).digest())
        rows.extend(members[:limit] if bucket == "older_other" else members)
    return {
        "model": model,
        "at": at,
        "generation": trial.generation,
        "policy": trial.serving_policy,
        "population": counts,
        "visible": {k: len(v) for k, v in groups.items()},
        "rows": rows,
    }


def forecast(plan, workers, fixture_rule=False):
    raw = plan.read_bytes()
    saved = json.loads(raw)

    def one(row):
        post = PostWithContext.model_validate(row["context"])
        if row["post"] != post.post.post_id:
            raise ValueError("Post identity mismatch")
        original = context_input(post)
        if post.quoted_post:
            original["quoted_post_text"] = post.quoted_post.text[:3000]
        classify = fixture if fixture_rule else predict
        return row["post"], classify(row["post"], original, saved["model"])

    with ThreadPoolExecutor(max_workers=workers) as pool:
        forecasts = dict(pool.map(one, saved["rows"]))
    return {
        "plan_digest": sha256(raw).hexdigest(),
        "forecasts": forecasts,
        "rule": "fixture" if fixture_rule else "open_event",
    }


def run(plan, forecasts, trace, workers):
    raw = plan.read_bytes()
    saved = json.loads(raw)
    tags = json.loads(forecasts.read_bytes())
    by_id = tags["forecasts"]
    if (
        tags["plan_digest"] != sha256(raw).hexdigest()
        or len(by_id) != len(saved["rows"])
        or set(by_id) != {r["post"] for r in saved["rows"]}
    ):
        raise ValueError("Forecasts do not match the frozen cohort")
    os.environ["NOTE_MODEL_NAME"] = saved["model"]
    base = replace(
        ResearchStrategy.decode(saved["policy"]),
        open_citations=True,
        use_attached_media=True,
    )
    trace.parent.mkdir(parents=True, exist_ok=True)
    trace.touch(mode=0o600, exist_ok=False)

    record(
        trace,
        event=STUDY + "_start",
        plan_digest=tags["plan_digest"],
        model=saved["model"],
    )

    def compare(row):
        pid = row["post"]
        post = PostWithContext.model_validate(row["context"])
        guidance = GUIDANCE
        if by_id[pid]["decision"] == "check_now":
            guidance = (
                "Independently look up the league or tournament scoring record for the exact fixture. "
                "Compare the original claim with the official play-by-play, game clock and result. "
                "If a claimed win was premature, distinguish the lead at that point from the later final. "
                "Only correct a material factual error or add context that changes interpretation. "
                "If the original is accurate or the result cannot be verified, abstain."
            )
        outputs = {}
        for arm in sorted(
            ("repeat", "update"),
            key=lambda k: sha256((STUDY + pid + k).encode()).digest(),
        ):
            policy = (
                base
                if arm == "repeat"
                else replace(
                    base,
                    instruction=base.instruction
                    + "\n"
                    + guidance
                    + "\nUnverified search lead: "
                    + by_id[pid]["record"],
                )
            )
            try:
                draft = assess(
                    post,
                    trace,
                    policy.encode(),
                    mode="public",
                    research_model=saved["model"],
                    trace_stage=STUDY + "/" + arm,
                )
                outputs[arm] = {
                    "outcome": draft.outcome,
                    "drafted": bool(draft.note or draft.generated),
                    "score": draft.score,
                    "note": draft.note.model_dump(mode="json") if draft.note else None,
                }
            except ERRORS as exc:
                outputs[arm] = {
                    "outcome": "error",
                    "drafted": False,
                    "error": type(exc).__name__,
                }
        record(
            trace, event=STUDY + "_pair", post_id=pid, group=row["group"], arms=outputs
        )
        return row["group"], outputs

    selected = [
        r
        for r in saved["rows"]
        if by_id[r["post"]]["decision"] in ("open", "check_now", "revisit")
    ]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pairs = list(pool.map(compare, selected))
    groups = {}
    for group, pop in saved["population"].items():
        rows = [r for r in saved["rows"] if r["group"] == group]
        results = [a for g, a in pairs if g == group]
        groups[group] = {
            "undrafted_posts": pop,
            "visible": saved["visible"][group],
            "classified": len(rows),
            "decisions": dict(Counter(by_id[r["post"]]["decision"] for r in rows)),
            "outcomes": {
                arm: dict(Counter(a[arm]["outcome"] for a in results))
                for arm in ("repeat", "update")
            },
            **tally(
                [(a["repeat"]["outcome"], a["update"]["outcome"]) for a in results]
            ),
        }
    report = {
        "model": saved["model"],
        "rule": tags.get("rule", "open_event"),
        "groups": groups,
        "frozen_at": saved["at"],
        "limits": "Retrospective research can use information unavailable within the post's original eight hours. Open-event classifications and draft prechecks do not establish reader Helpful.",
    }
    record(trace, event=STUDY + "_result", **report)
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="task", required=True)
    f = sub.add_parser("freeze")
    c = sub.add_parser("forecast")
    r = sub.add_parser("compare")
    f.add_argument("--model", required=True)
    f.add_argument("--older-others", type=int, choices=range(1, 101), default=24)
    f.add_argument("--pages", type=int, choices=range(1, 11), default=5)
    f.add_argument("--db", type=Path, default=Path(".run/competition.sqlite3"))
    f.add_argument("--log", type=Path, default=Path(".run/competition.jsonl"))
    r.add_argument("--forecasts", type=Path, required=True)
    r.add_argument("--trace", type=Path, required=True)
    for cmd in (c, r):
        cmd.add_argument("--plan", type=Path, required=True)
        cmd.add_argument("--workers", type=int, choices=range(1, 9), default=4)
    for cmd in (f, c, r):
        cmd.add_argument("--output", type=Path, required=True)
    c.add_argument("--fixture", action="store_true")
    args = cli.parse_args()
    if args.task == "freeze":
        pages, cursor = {}, None
        for _ in range(args.pages):
            page, cursor = get_public_page(100, cursor)
            pages.update((p.post.post_id, p) for p in page)
            if not cursor:
                break
        with closing(
            sqlite3.connect(args.db.resolve().as_uri() + "?mode=ro", uri=True)
        ) as db:
            db.execute("BEGIN")
            result = freeze(
                db, args.log, pages, args.model, time.time(), args.older_others
            )
    elif args.task == "forecast":
        result = forecast(args.plan, args.workers, args.fixture)
    else:
        result = run(args.plan, args.forecasts, args.trace, args.workers)
    save_plan(args.output, result)
