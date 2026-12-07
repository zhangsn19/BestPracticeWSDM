"""Compare formal research with and without reader suggestions that link to the target post."""

import argparse
import json
import os
import sqlite3
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path

import dotenv

from cnapi.get_api_eligible_posts import get_public_page
from compete import assess
from iterate import record
from note_writer.reader_sources import status_id
from note_writer.write_note import URL_PATTERN
from retry_yield import read_events
from rsi import latest_trial, tally


def without_self_links(item):
    entries = item.suggested_source_links_with_counts
    shown = [e["url"] for e in entries if isinstance(e.get("url"), str)][:3]
    pid = item.post.post_id
    if not any(status_id(url) == pid for url in shown):
        return None
    remaining = [e for e in entries if status_id(e.get("url")) != pid]
    return item.model_copy(update={"suggested_source_links_with_counts": remaining})


def compare(cases, original_first, policy, log):
    pid = cases["as_received"].post.post_id
    order = tuple(cases) if original_first else tuple(reversed(cases))
    results = {}
    for arm in order:
        try:
            d = assess(
                cases[arm],
                log,
                policy,
                mode="public",
                trace_stage="self_link_replay/" + arm,
            )
            urls = URL_PATTERN.findall(d.note.note_text) if d.note else []
            cited = [status_id(u) == pid for u in urls]
            results[arm] = {
                "outcome": d.outcome,
                "drafted": bool(d.generated or d.note),
                "verified_citing_self": any(cited),
                "verified_citing_only_self": bool(cited) and all(cited),
            }
        except Exception as exc:  # noqa: BLE001 -- a failed research call stays in the paired denominator
            record(log, event="self_link_error", arm=arm, error=type(exc).__name__)
            results[arm] = {
                "outcome": "error",
                "drafted": False,
                "verified_citing_self": False,
                "verified_citing_only_self": False,
            }
    record(log, event="self_link_pair", post_id=pid, arms=results)
    return results


def run(db, model, log, limit, workers, prior):
    os.environ["NOTE_MODEL_NAME"] = model
    trial = latest_trial(db, model, "public")
    if not trial:
        raise ValueError("No formal writer policy found")
    excluded = set()
    for path in prior:
        cohort = next(
            (r for r in read_events(path) if r.get("event") == "self_link_start"), None
        )
        if cohort is None:
            raise ValueError(f"Missing self-link cohort in {path.name}")
        for ids in cohort["selected_posts"].values():
            excluded.update(ids)
    page, _ = get_public_page(100)
    submitted = {
        p for (p,) in db.execute("SELECT post FROM submissions WHERE mode='public'")
    }
    now = time.time()
    groups = {"under_8h": {}, "at_least_8h": {}}
    for item in page:
        pid = item.post.post_id
        age = now - item.post.created_at.timestamp()
        if pid in submitted or pid in excluded or age < 0:
            continue
        filtered = without_self_links(item)
        if filtered is not None:
            groups["under_8h" if age < 8 * 3600 else "at_least_8h"][pid] = {
                "as_received": item,
                "omit_self_link": filtered,
            }
    selected = {
        k: sorted(g, key=lambda p: sha256(("self-link/v1/" + p).encode()).digest())[
            :limit
        ]
        for k, g in groups.items()
    }
    log.parent.mkdir(parents=True, exist_ok=True)
    log.touch(mode=0o600, exist_ok=False)
    record(
        log,
        event="self_link_start",
        selected_posts=selected,
        model=model,
        generation=trial.generation,
        policy_id=sha256(trial.serving_policy.encode()).hexdigest()[:12],
    )
    summary = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for group, ids in selected.items():
            jobs = [
                pool.submit(
                    compare, groups[group][pid], i % 2 == 0, trial.serving_policy, log
                )
                for i, pid in enumerate(ids)
            ]
            pairs = [job.result() for job in jobs]
            summary[group] = {
                "available": len(groups[group]),
                "selected": len(ids),
                **tally(
                    [
                        (r["as_received"]["outcome"], r["omit_self_link"]["outcome"])
                        for r in pairs
                    ]
                ),
                "arms": {
                    arm: {
                        "outcomes": dict(Counter(p[arm]["outcome"] for p in pairs)),
                        **{
                            k: sum(p[arm][k] for p in pairs)
                            for k in (
                                "drafted",
                                "verified_citing_self",
                                "verified_citing_only_self",
                            )
                        },
                    }
                    for arm in ("as_received", "omit_self_link")
                },
            }
    result = {
        "model": model,
        "parent_generation": trial.generation,
        "groups": summary,
        "population": "Unsubmitted formal feed posts whose first three reader-suggested URLs include a direct link to the target post. Age measured at selection.",
        "endpoint": "Fresh independent verification and positive X precheck. Only the reader-supplied self-link is removed. The original post is available to both arms. Replay drafts are not submitted.",
    }
    record(log, event="self_link_result", **result)
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--db", type=Path, default=Path(".run/competition.sqlite3"))
    cli.add_argument("--model", required=True)
    cli.add_argument("--log", type=Path, required=True)
    cli.add_argument("--exclude", type=Path, action="append", default=[])
    cli.add_argument(
        "--posts-per-age-group",
        type=int,
        choices=range(1, 101),
        metavar="1..100",
        default=8,
    )
    cli.add_argument(
        "--workers", type=int, choices=range(1, 9), metavar="1..8", default=3
    )
    args = cli.parse_args()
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
