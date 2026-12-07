"""Compare formal research on matched posts with one change to the links shown."""

import argparse
import json
import os
import sqlite3
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from urllib.parse import urldefrag

import dotenv

from authored_links import formal_cases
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


def compare(cases, original_first, policy, log, *, targets=None):
    pid = cases["as_received"].post.post_id
    experiment = "self_link" if targets is None else "authored_link"
    destinations = {urldefrag(url).url for url in targets or ()}
    order = tuple(cases) if original_first else tuple(reversed(cases))
    results = {}
    for arm in order:
        try:
            d = assess(
                cases[arm],
                log,
                policy,
                mode="public",
                trace_stage=experiment + "_replay/" + arm,
            )
            urls = URL_PATTERN.findall(d.note.note_text) if d.note else []
            cited = [status_id(u) == pid for u in urls]
            results[arm] = {
                "outcome": d.outcome,
                "drafted": bool(d.generated or d.note),
                "verified_citing_self": any(cited),
                "verified_citing_only_self": bool(cited) and all(cited),
                "verified": d.note is not None,
                "verified_citing_destination": any(
                    urldefrag(u).url in destinations for u in urls
                ),
            }
        except Exception as exc:  # noqa: BLE001 -- a failed research call stays in the paired denominator
            record(log, event=experiment + "_error", arm=arm, error=type(exc).__name__)
            results[arm] = {
                "outcome": "error",
                "drafted": False,
                "verified_citing_self": False,
                "verified_citing_only_self": False,
                "verified": False,
                "verified_citing_destination": False,
            }
    record(log, event=experiment + "_pair", post_id=pid, arms=results)
    return results


def run(
    db, model, log, limit, workers, prior, *, expand_authored=False, repeat_cohort=None
):
    os.environ["NOTE_MODEL_NAME"] = model
    trial = latest_trial(db, model, "public")
    if not trial:
        raise ValueError("No formal writer policy found")
    excluded = set()
    experiment = "authored_link" if expand_authored else "self_link"
    treatment = "expanded_destinations" if expand_authored else "omit_self_link"
    policy_id = sha256(trial.serving_policy.encode()).hexdigest()[:12]
    repeated = {}
    previous_first = {}
    if repeat_cohort is not None:
        if prior:
            raise ValueError("A cohort repeat cannot exclude prior selections")
        events = list(read_events(repeat_cohort))
        if (
            not events
            or events[0].get("event") != experiment + "_start"
            or events[-1].get("event") != experiment + "_result"
            or events[0].get("policy_id") != policy_id
            or events[0].get("model") != model
            or events[0].get("generation") != trial.generation
        ):
            raise ValueError(
                "Repeat requires a finished comparison of the same treatment, model and policy"
            )
        repeated = {
            pid: group
            for group, ids in events[0]["selected_posts"].items()
            for pid in ids
        }
        previous_first = {
            e["post_id"]: next(iter(e["arms"]))
            for e in events
            if e.get("event") == experiment + "_pair"
        }
        if previous_first.keys() != repeated.keys() or any(
            a not in ("as_received", treatment) for a in previous_first.values()
        ):
            raise ValueError(
                "A cohort repeat needs a completed pair and its arm order for every selected post"
            )
    for path in prior:
        cohort = next(
            (r for r in read_events(path) if r.get("event") == experiment + "_start"),
            None,
        )
        if cohort is None:
            raise ValueError(f"Missing {experiment} cohort in {path.name}")
        for ids in cohort["selected_posts"].values():
            excluded.update(ids)
    if expand_authored:
        page, variants = formal_cases()
    else:
        page, _ = get_public_page(100)
        variants = {
            item.post.post_id: (filtered, None)
            for item in page
            if (filtered := without_self_links(item)) is not None
        }
    submitted = {
        p for (p,) in db.execute("SELECT post FROM submissions WHERE mode='public'")
    }
    now = time.time()
    groups = {"under_8h": {}, "at_least_8h": {}}
    for item in page:
        pid = item.post.post_id
        age = now - item.post.created_at.timestamp()
        if pid in submitted or pid in excluded or age < 0 or pid not in variants:
            continue
        group = "under_8h" if age < 8 * 3600 else "at_least_8h"
        if repeat_cohort is not None and repeated.get(pid) != group:
            continue
        groups[group][pid] = {
            "as_received": item,
            treatment: variants[pid][0],
        }
    seed = "authored-link/v1/" if expand_authored else "self-link/v1/"
    selected = {
        k: sorted(g, key=lambda p: sha256((seed + p).encode()).digest())[
            : None if repeat_cohort is not None else limit
        ]
        for k, g in groups.items()
    }
    log.parent.mkdir(parents=True, exist_ok=True)
    log.touch(mode=0o600, exist_ok=False)
    record(
        log,
        event=experiment + "_start",
        selected_posts=selected,
        model=model,
        generation=trial.generation,
        policy_id=policy_id,
        repeated_cohort=repeat_cohort.name if repeat_cohort is not None else None,
    )
    summary = {}
    measures = (
        ("drafted", "verified", "verified_citing_destination")
        if expand_authored
        else ("drafted", "verified_citing_self", "verified_citing_only_self")
    )
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for group, ids in selected.items():
            jobs = [
                pool.submit(
                    compare,
                    groups[group][pid],
                    previous_first[pid] != "as_received"
                    if repeat_cohort is not None
                    else i % 2 == 0,
                    trial.serving_policy,
                    log,
                    targets=variants[pid][1],
                )
                for i, pid in enumerate(ids)
            ]
            pairs = [job.result() for job in jobs]
            summary[group] = {
                "available": len(groups[group]),
                "selected": len(ids),
                **tally(
                    [
                        (r["as_received"]["outcome"], r[treatment]["outcome"])
                        for r in pairs
                    ]
                ),
                "arms": {
                    arm: {
                        "outcomes": dict(Counter(p[arm]["outcome"] for p in pairs)),
                        **{k: sum(p[arm][k] for p in pairs) for k in measures},
                    }
                    for arm in ("as_received", treatment)
                },
            }
    result = {
        "feed_posts": len({p.post.post_id for p in page}),
        "repeated_cohort": repeat_cohort.name if repeat_cohort is not None else None,
        "previously_selected_in_repeat": len(repeated),
        "model": model,
        "parent_generation": trial.generation,
        "groups": summary,
        "population": "Unsubmitted formal feed posts whose first three reader-suggested URLs include a direct link to the target post. Age measured at selection.",
        "endpoint": "Fresh independent verification and positive X precheck. Only the reader-supplied self-link is removed. The original post is available to both arms. Replay drafts are not submitted.",
    }
    if expand_authored:
        result.update(
            population="Unsubmitted formal feed posts with an X-resolved external short link in the displayed original, quote or reply. Age measured at selection.",
            endpoint="Verified draft with positive X precheck. Both arms use the same serving policy. The treatment replaces authored t.co tokens with the external URLs provided by X. Destination citation uses an exact URL match ignoring fragments.",
        )
    record(log, event=experiment + "_result", **result)
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--db", type=Path, default=Path(".run/competition.sqlite3"))
    cli.add_argument("--model", required=True)
    cli.add_argument("--log", type=Path, required=True)
    cli.add_argument("--exclude", type=Path, action="append", default=[])
    cli.add_argument(
        "--repeat-cohort",
        type=Path,
        help="Research the original selection again if still in its age group.",
    )
    cli.add_argument(
        "--expand-authored",
        action="store_true",
        help="Test X-resolved external links in author text.",
    )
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
                    expand_authored=args.expand_authored,
                    repeat_cohort=args.repeat_cohort,
                )
            )
        )
