"""Compare still-image input with text-only research on unresolved formal evidence retries."""

import argparse
import json
import os
import sqlite3
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import dotenv

import public_evidence_retry
import rsi
from cnapi.get_api_eligible_posts import get_public_page
from compete import assess
from iterate import record
from note_writer.write_note import attached_images
from retry_yield import read_events


def run(db, model, log, *, limit=8, workers=2, exclude=()):
    trial = rsi.latest_trial(db, model, "public")
    if not trial:
        raise ValueError("A formal serving policy is required")
    base = rsi.ResearchStrategy.decode(trial.serving_policy)
    variants = {
        arm: replace(base, use_attached_media=enabled).encode()
        for arm, enabled in (("text", False), ("images", True))
    }
    page, _ = get_public_page(100)
    now = time.time()
    eligible = {
        pid
        for (pid,) in db.execute(
            """SELECT c.post FROM public_evidence_retry c JOIN experiments e USING(generation)
           JOIN public_feed_impressions i ON i.post=c.post
           WHERE e.model=? AND e.mode='public' AND c.outcome IN (?,?) AND i.created>?
           AND NOT EXISTS(SELECT 1 FROM submissions s WHERE s.mode='public' AND s.post=c.post)""",
            (model, *public_evidence_retry.OUTCOMES, now - 8 * 3600),
        )
    }
    previously_selected = {
        pid
        for path in exclude
        for row in read_events(path)
        if row.get("event") == "public_media_replay_start"
        for pid in row["selected_posts"]
    }
    eligible -= previously_selected
    visible = {
        item.post.post_id: item
        for item in page
        if item.post.post_id in eligible
        and item.post.created_at.timestamp() > now - 8 * 3600
        and attached_images(item)
    }
    ordered = sorted(
        visible, key=lambda pid: sha256(("public-media-v1/" + pid).encode()).digest()
    )
    chosen = ordered[:limit]
    log.parent.mkdir(parents=True, exist_ok=True)
    log.touch(mode=0o600, exist_ok=False)
    record(
        log,
        event="public_media_replay_start",
        model=model,
        generation=trial.generation,
        selected_posts=chosen,
        eligible_visible=len(visible),
    )

    def pair(index_pid):
        index, pid = index_pid
        outcomes, drafted = {}, {}
        for arm in ("images", "text") if index % 2 else ("text", "images"):
            try:
                d = assess(
                    visible[pid],
                    log,
                    variants[arm],
                    mode="public",
                    trace_stage="media_replay/" + arm,
                )
                outcomes[arm], drafted[arm] = (
                    d.outcome,
                    int(d.generated or d.note is not None),
                )
            except Exception as exc:  # noqa: BLE001 -- preserve the paired comparison after research errors
                record(
                    log,
                    event="public_media_replay_error",
                    arm=arm,
                    error=type(exc).__name__,
                )
                outcomes[arm], drafted[arm] = "error", 0
        record(
            log,
            event="public_media_replay_pair",
            post_id=pid,
            outcomes=outcomes,
            drafted=drafted,
        )
        return outcomes, drafted

    with ThreadPoolExecutor(max_workers=workers) as pool:
        pairs = list(pool.map(pair, enumerate(chosen)))
    summary = {
        "population": "Currently listed, under-eight-hour formal arrivals with an image, previously unresolved after evidence retry, with no formal submission at selection.",
        "endpoint": "Independent verification and positive X draft precheck on fresh research.",
        "model": model,
        "parent_generation": trial.generation,
        "selected": len(chosen),
        "eligible_visible": len(visible),
        "excluded_prior_selections": len(previously_selected),
        "arm_drafted": {arm: sum(d[arm] for _, d in pairs) for arm in variants},
        "arm_outcomes": {
            arm: dict(Counter(o[arm] for o, _ in pairs)) for arm in variants
        },
        **rsi.tally([(o["text"], o["images"]) for o, _ in pairs]),
    }
    record(log, event="public_media_replay_result", **summary)
    return summary


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--db", type=Path, default=Path(".run/competition.sqlite3"))
    cli.add_argument("--log", type=Path, required=True)
    cli.add_argument("--model", required=True)
    cli.add_argument("--posts", type=int, choices=range(1, 101), default=8)
    cli.add_argument("--workers", type=int, choices=range(1, 17), default=2)
    cli.add_argument("--exclude", type=Path, action="append", default=[])
    args = cli.parse_args()
    dotenv.load_dotenv()
    os.environ["NOTE_MODEL_NAME"] = args.model
    with sqlite3.connect(args.db.resolve().as_uri() + "?mode=ro", uri=True) as db:
        print(
            json.dumps(
                run(
                    db,
                    args.model,
                    args.log,
                    limit=args.posts,
                    workers=args.workers,
                    exclude=args.exclude,
                )
            )
        )
