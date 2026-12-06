"""Compare primary-source query planning with and without reader clues on the formal feed."""

import argparse
import json
import os
import sqlite3
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from urllib.parse import urldefrag

import dotenv

import public_evidence_retry
import rsi
from cnapi.get_api_eligible_posts import get_public_page
from compete import assess
from iterate import record
from note_writer.write_note import READER_QUERY_RECIPE, URL_PATTERN, reader_suggestions
from retry_yield import read_events


def compare(item, policies, order, log):
    results = {}
    for arm in order:
        try:
            draft = assess(
                item,
                log,
                policies[arm],
                mode="public",
                trace_stage="reader_query_replay/" + arm,
            )
            found = {urldefrag(u).url for u in draft.research_urls}
            cites = (
                {urldefrag(u).url for u in URL_PATTERN.findall(draft.note.note_text)}
                if draft.note
                else set()
            )
            results[arm] = {
                "outcome": draft.outcome,
                "returned_source": bool(found),
                "verified_citing_returned_url": bool(found & cites),
                "drafted": bool(draft.generated or draft.note),
            }
        except Exception as exc:  # noqa: BLE001 -- maintain the denominator after research failures
            record(
                log,
                event="reader_query_replay_error",
                arm=arm,
                error=type(exc).__name__,
            )
            results[arm] = {
                "outcome": "error",
                "returned_source": False,
                "verified_citing_returned_url": False,
                "drafted": False,
            }
    record(
        log, event="reader_query_replay_pair", post_id=item.post.post_id, arms=results
    )
    return results


def incomplete_pairs(paths, model, generation, policies):
    fingerprints = {
        arm: sha256(policy.encode()).hexdigest()[:12]
        for arm, policy in policies.items()
    }
    failed = {}
    for path in paths:
        events = list(read_events(path))
        if (
            not events
            or events[0].get("event") != "reader_query_replay_start"
            or events[-1].get("event") != "reader_query_replay_result"
            or events[-1].get("model") != model
            or events[-1].get("parent_generation") != generation
        ):
            raise ValueError(
                "Recovery requires a completed reader-query comparison of the same model and generation"
            )
        groups = {
            p: group
            for group, posts in events[0]["selected_posts"].items()
            for p in posts
        }
        recorded = events[0].get("policy_ids")
        if recorded is not None and recorded != fingerprints:
            raise ValueError("Recovery requires the same query policies")
        for e in events:
            if e.get("event") == "draft_attempt":
                arm = e["stage"].removeprefix("reader_query_replay/")
                if arm not in policies or e.get("policy_id") != fingerprints[arm]:
                    raise ValueError("Recovery requires the same query policies")
            if e.get("event") == "reader_query_replay_pair" and any(
                a["outcome"] == "error" for a in e["arms"].values()
            ):
                failed[e["post_id"]] = groups[e["post_id"]]
    return failed


def run(db, model, log, *, per_group=8, workers=3, exclude=(), retry_incomplete=()):
    trial = rsi.latest_trial(db, model, "public")
    if not trial:
        raise ValueError("A formal serving policy is required")
    base = rsi.ResearchStrategy.decode(trial.serving_policy)
    base = replace(
        base,
        search_recipe=base.search_recipe or READER_QUERY_RECIPE,
        use_request_suggestions=False,
    )
    policies = {
        k: replace(base, reader_query=v).encode()
        for k, v in (("post_only", False), ("reader_clues", True))
    }
    incomplete = incomplete_pairs(retry_incomplete, model, trial.generation, policies)
    prior = {
        pid
        for path in exclude
        for r in read_events(path)
        if r.get("event") == "reader_query_replay_start"
        for ids in r["selected_posts"].values()
        for pid in ids
    }
    page, _ = get_public_page(100)
    now = time.time()
    origins = dict(
        db.execute(
            """SELECT w.post,'baseline' FROM work w WHERE w.mode='public' AND w.retry_at IS NULL
                 AND NOT EXISTS(SELECT 1 FROM public_feed_impressions i WHERE i.post=w.post)
                 UNION ALL SELECT c.post,'after_evidence_retry' FROM public_evidence_retry c
                 JOIN experiments e USING(generation) JOIN public_feed_impressions i ON i.post=c.post
                 WHERE e.mode='public' AND e.model=? AND c.outcome IN (?,?)""",
            (model, *public_evidence_retry.OUTCOMES),
        )
    )
    submitted = {
        p for (p,) in db.execute("SELECT post FROM submissions WHERE mode='public'")
    }
    pool_by_group = defaultdict(dict)
    for item in page:
        pid = item.post.post_id
        if (
            pid in origins
            and (not retry_incomplete or incomplete.get(pid) == origins[pid])
            and pid not in submitted
            and pid not in prior
            and 0 <= now - item.post.created_at.timestamp() < 8 * 3600
            and reader_suggestions(item)
        ):
            pool_by_group[origins[pid]][pid] = item
    chosen = {}
    for group in ("baseline", "after_evidence_retry"):
        chosen[group] = sorted(
            pool_by_group[group],
            key=lambda pid: sha256(("reader-query-v1/" + pid).encode()).digest(),
        )[:per_group]
    log.parent.mkdir(parents=True, exist_ok=True)
    log.touch(mode=0o600, exist_ok=False)
    record(
        log,
        event="reader_query_replay_start",
        model=model,
        generation=trial.generation,
        selected_posts=chosen,
        policy_ids={
            arm: sha256(policy.encode()).hexdigest()[:12]
            for arm, policy in policies.items()
        },
        prior_selections_excluded=len(prior),
        incomplete_pair_recheck=bool(retry_incomplete),
    )
    report = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        jobs = {}
        for group, pids in chosen.items():
            for idx, pid in enumerate(pids):
                order = tuple(policies) if idx % 2 == 0 else tuple(reversed(policies))
                jobs[group, pid] = pool.submit(
                    compare, pool_by_group[group][pid], policies, order, log
                )
        for group, pids in chosen.items():
            pairs = [jobs[group, pid].result() for pid in pids]
            arms = {}
            for arm in policies:
                arms[arm] = {
                    k: sum(pair[arm][k] for pair in pairs)
                    for k in (
                        "drafted",
                        "returned_source",
                        "verified_citing_returned_url",
                    )
                }
                arms[arm]["outcomes"] = dict(
                    Counter(pair[arm]["outcome"] for pair in pairs)
                )
            report[group] = {
                "visible_with_clues": len(pool_by_group[group]),
                "selected": len(pids),
                "arms": arms,
                **rsi.tally(
                    [
                        (row["post_only"]["outcome"], row["reader_clues"]["outcome"])
                        for row in pairs
                    ]
                ),
            }
    record(
        log,
        event="reader_query_replay_result",
        model=model,
        parent_generation=trial.generation,
        prior_selections_excluded=len(prior),
        incomplete_pair_recheck=bool(retry_incomplete),
        prior_incomplete_by_group=dict(Counter(incomplete.values())),
        groups=report,
    )
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--model", required=True)
    cli.add_argument("--log", type=Path, required=True)
    cli.add_argument("--db", type=Path, default=Path(".run/competition.sqlite3"))
    cli.add_argument("--per-group", type=int, choices=range(1, 101), default=8)
    cli.add_argument("--workers", type=int, choices=range(1, 17), default=3)
    cli.add_argument("--exclude", type=Path, action="append", default=[])
    cli.add_argument("--retry-incomplete", type=Path, action="append", default=[])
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
                    per_group=args.per_group,
                    workers=args.workers,
                    exclude=args.exclude,
                    retry_incomplete=args.retry_incomplete,
                )
            )
        )
