"""Compare the deployed citation verifier and a repeated control on reader-rated Note pairs."""

import argparse
import json
import os
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, date, datetime
from hashlib import sha256
from itertools import combinations
from pathlib import Path

import requests

from iterate import record
from note_writer.reader_sources import (
    cited_statuses,
    fetch_excerpt,
    status_id,
    verification_excerpts,
)
from note_writer.write_note import URL_PATTERN, _verify_note
from public_length_pairs import read_notes
from rating_lag import enrolled_writers, statuses, tables
from retry_yield import read_events
from source_history import HOUR, periods

ARMS = ("standard", "repeat_standard", "cited_excerpts")


def select(notes, limit, exclude):
    by_post = defaultdict(list)
    planned = {}
    for note in notes:
        ids = list(cited_statuses(note.post, URL_PATTERN.findall(note.summary)))
        if ids and note.post not in exclude:
            planned[note.note] = set(ids[:3])
            by_post[note.post].append(note)
    cells = {"earlier": [], "later": []}
    closest_count = 0
    missing = 0
    for observations in by_post.values():
        options = (
            (a, b)
            for a, b in combinations(
                sorted(observations, key=lambda n: (n.at, n.note)), 2
            )
            if a.writer != b.writer
            and a.summary != b.summary
            and 0 < b.at - a.at <= HOUR
            and planned[a.note] & planned[b.note]
        )
        pair = min(
            options,
            key=lambda p: (p[1].at - p[0].at, p[0].note, p[1].note),
            default=None,
        )
        if pair:
            closest_count += 1
            a, b = pair
            if None in (a.helpful, b.helpful):
                missing += 1
            elif a.helpful != b.helpful:
                cells["earlier" if a.helpful else "later"].append(pair)
    selected = []
    for pairs in cells.values():
        pairs.sort(
            key=lambda p: sha256(("reader-verifier-v1/" + p[0].post).encode()).digest()
        )
        selected.extend(pairs[:limit])
    return selected, {
        "matched_posts": closest_count,
        "pairs_missing_status": missing,
        "discordant_before_sampling": {
            order: len(pairs) for order, pairs in cells.items()
        },
    }


def check(pair):
    pid = pair[0].post
    row = {"post_id": pid, "crh_published": "earlier" if pair[0].helpful else "later"}
    try:
        post = fetch_excerpt("https://x.com/i/status/" + pid, verify_status_id=True)
    except (requests.RequestException, ValueError, TypeError):
        return dict(row, context="error")
    if not post:
        return dict(row, context="unavailable")
    row["context"] = "available"
    texts = {n.note: n.summary for n in pair}
    evidence = {
        nid: verification_excerpts(pid, URL_PATTERN.findall(text))
        for nid, text in texts.items()
    }
    shared = set.intersection(
        *({status_id(e["source_post"]) for e in values} for values in evidence.values())
    )
    row["shared_returned"] = len(shared)
    if not shared:
        return row
    row["verdicts"] = judge_drafts(
        pair,
        description(pid, post["excerpt"]),
        ARMS,
        lambda nid, arm: {"excerpts": evidence[nid] if arm == "cited_excerpts" else ()},
        "reader-verifier-v1",
    )
    return row


def description(pid, excerpt):
    at = datetime.fromtimestamp(((int(pid) >> 22) + 1288834974657) / 1000, UTC)
    return (
        "Assess the original post as of its publication. Use the cited source records as evidence. "
        "Exclude later Community Notes and reader ratings as sources. The original post is supplied "
        "as a possibly truncated public text excerpt.\n"
        + json.dumps(
            {"post_id": pid, "posted_utc": at.isoformat(), "excerpt": excerpt},
            ensure_ascii=False,
        )
    )


def judge_drafts(pair, description, arms, inputs, seed):
    texts = {n.note: n.summary for n in pair}
    verdicts = {nid: {} for nid in texts}
    calls = sorted(
        ((nid, arm) for nid in texts for arm in arms),
        key=lambda key: sha256(("/".join(key) + "/" + seed).encode()).digest(),
    )
    for nid, arm in calls:
        try:
            verdicts[nid][arm] = _verify_note(
                description,
                texts[nid],
                **inputs(nid, arm),
            )
        except (
            requests.RequestException,
            RuntimeError,
            TypeError,
            KeyError,
            ValueError,
        ) as exc:
            verdicts[nid][arm] = type(exc).__name__
    return {"first_crh" if n.helpful else "other": verdicts[n.note] for n in pair}


def summarize_verdicts(rows, arms):
    paired = [
        r["verdicts"]
        for r in rows
        if "verdicts" in r
        and all(
            type(v) is bool for arms in r["verdicts"].values() for v in arms.values()
        )
    ]
    tally = {}
    for arm in arms:
        outcomes = Counter(
            (pair["first_crh"][arm], pair["other"][arm]) for pair in paired
        )
        tally[arm] = {
            "accepted_crh_only": outcomes[True, False],
            "accepted_other_only": outcomes[False, True],
            "accepted_both": outcomes[True, True],
            "accepted_neither": outcomes[False, False],
        }
    changes = {}
    for arm in arms[1:]:
        changes[arm] = {}
        for label in ("first_crh", "other"):
            outcomes = Counter((p[label]["standard"], p[label][arm]) for p in paired)
            changes[arm][label] = {
                "newly_accepted": outcomes[False, True],
                "newly_rejected": outcomes[True, False],
            }
    return {
        "selected": len(rows),
        "target_excerpt": dict(Counter(r["context"] for r in rows)),
        "incomplete_verifier_pairs": sum("verdicts" in r for r in rows) - len(paired),
        "complete_six_check_pairs": len(paired),
        "acceptance": tally,
        "changes_vs_standard": changes,
    }


def summarize(rows):
    return {
        **summarize_verdicts(rows, ARMS),
        "both_received_a_shared_excerpt": sum(
            bool(r.get("shared_returned")) for r in rows
        ),
    }


def run(args):
    os.environ["NOTE_MODEL_NAME"] = args.model
    bounds = periods(args.snapshot)
    writers = enrolled_writers(args.enrollment)
    fields = {
        "tweetId",
        "noteId",
        "noteAuthorParticipantId",
        "createdAtMillis",
        "classification",
        "summary",
    }
    notes, _, _ = read_notes(
        (
            n
            for n in tables(args.notes, fields)
            if n["noteAuthorParticipantId"] in writers
        ),
        statuses(args.status),
        bounds[0],
        bounds[-1],
        include_missing=True,
    )
    previous = set()
    for path in args.exclude_replay:
        prior = list(read_events(path))
        if (
            not prior
            or prior[-1].get("event") != "cited_excerpt_result"
            or prior[0].get("event") != "cited_excerpt_sample"
        ):
            raise ValueError("Expected a completed cited-excerpt replay for exclusion")
        previous.update(p for group in prior[0]["groups"].values() for p in group)
    early = [n for n in notes if n.at < bounds[1]]
    early_posts = {n.post for n in early}
    groups = {
        "earlier_period": select(early, args.per_order, previous),
        "later_period": select(
            [n for n in notes if n.at >= bounds[2]],
            args.per_order,
            previous | early_posts,
        ),
    }
    args.log.parent.mkdir(parents=True, exist_ok=True)
    args.log.touch(mode=0o600, exist_ok=False)
    record(
        args.log,
        event="reader_verifier_sample",
        selected={
            group: [a.post for a, _ in pairs] for group, (pairs, _) in groups.items()
        },
    )
    report = {
        "model": args.model,
        "snapshot": args.snapshot.isoformat(),
        "period_bounds_ms": bounds,
        "prior_sample_excluded": len(previous),
        "groups": {},
        "endpoint": "On the same post compare two API writers whose Notes share a planned external X source and were written within one hour of each other, both before post age eight hours. One reached first non-NMR CRH by 72 hours. The other did not.",
        "method": "Choose closest pair before looking at ratings. Hash-sample by which Note was earlier. Blind each verifier call to the label and competing Note. Run the production prompt twice without excerpts and once with the first three eligible X citations looked up per draft, in hash-randomized order.",
        "limits": "Discordant pairs with a readable shared X citation are selected. Target and source excerpts can omit media. Current search may surface later context, the source and model can change between calls, and a missing CRH does not establish factual error. Acceptance in this sample does not estimate CRH probability.",
    }
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for group, (pairs, pool_sizes) in groups.items():
            rows = []
            for row in pool.map(check, pairs):
                record(args.log, event="reader_verifier_pair", group=group, **row)
                rows.append(row)
            report["groups"][group] = dict(pool_sizes, **summarize(rows))
    record(args.log, event="reader_verifier_result", **report)
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for field in ("notes", "status", "enrollment"):
        cli.add_argument("--" + field, required=True, nargs="+", type=Path)
    cli.add_argument("--snapshot", required=True, type=date.fromisoformat)
    cli.add_argument("--log", required=True, type=Path)
    cli.add_argument("--model", required=True)
    cli.add_argument("--exclude-replay", type=Path, action="append", default=[])
    cli.add_argument("--per-order", type=int, choices=range(1, 101), default=4)
    cli.add_argument("--workers", type=int, choices=range(1, 9), default=4)
    run(cli.parse_args())
