"""Recheck the frozen reader-rated Note pairs with the original post's photos or video poster."""

import argparse
import json
import os
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from itertools import islice, repeat
from pathlib import Path
from urllib.parse import urlencode

import requests

from cnapi.xurl_util import run_xurl
from cnapi.sensitivity import skip_sensitive
from data_models import Media
from iterate import record
from note_writer.reader_sources import fetch_excerpt
from note_writer.write_note import labeled_images
from public_length_pairs import read_notes
from rating_lag import enrolled_writers, statuses, tables
from retry_yield import read_events
from source_history import periods
from validate_reader_verifier import ARMS as PARENT_ARMS
from validate_reader_verifier import (
    description,
    judge_drafts,
    select,
    summarize,
    summarize_verdicts,
)

ARMS = ("standard", "repeat_standard", "original_media")


def parent_cases(path):
    events = list(read_events(path))
    if (
        len(events) < 2
        or events[0].get("event") != "reader_verifier_sample"
        or events[-1].get("event") != "reader_verifier_result"
    ):
        raise ValueError("Expected a completed reader-verifier trace")
    result = events[-1]
    selected = events[0]["selected"]
    if set(selected) != {"earlier_period", "later_period"} or set(selected) != set(
        result["groups"]
    ):
        raise ValueError("Unknown or missing parent period")
    all_ids = [pid for ids in selected.values() for pid in ids]
    if len(set(all_ids)) != len(all_ids) or any(not pid.isdecimal() for pid in all_ids):
        raise ValueError("Duplicate or malformed parent post ID")
    rows = events[1:-1]
    if any(
        r.get("event") != "reader_verifier_pair" or r.get("group") not in selected
        for r in rows
    ):
        raise ValueError("Unexpected parent trace item")
    cases = {}
    for group, ids in selected.items():
        subset = [r for r in rows if r["group"] == group]
        if ids != [r["post_id"] for r in subset]:
            raise ValueError("Parent rows differ from selected post IDs")
        eligible = {}
        for r in subset:
            if "verdicts" not in r:
                continue
            arms = r["verdicts"]
            if set(arms) != {"first_crh", "other"} or any(
                set(a) != set(PARENT_ARMS) for a in arms.values()
            ):
                raise ValueError("Missing parent verifier arm")
            if all(type(v) is bool for a in arms.values() for v in a.values()):
                if not r.get("shared_returned") or r["crh_published"] not in (
                    "earlier",
                    "later",
                ):
                    raise ValueError("Invalid completed parent pair")
                eligible[r["post_id"]] = r["crh_published"]
        if any(
            result["groups"][group].get(k) != v for k, v in summarize(subset).items()
        ):
            raise ValueError("Parent aggregate disagrees with its rows")
        cases[group] = eligible
    return result, cases


def media_lookup(ids, saved):
    if saved:
        yield json.loads(saved.read_text())
        return
    pending = iter(sorted(ids))
    while batch := list(islice(pending, 100)):
        query = urlencode(
            {
                "ids": ",".join(batch),
                "tweet.fields": "attachments,withheld,possibly_sensitive",
                "expansions": "attachments.media_keys",
                "media.fields": "media_key,type,url,preview_image_url",
            }
        )
        yield run_xurl(["xurl", "/2/tweets?" + query])


def original_media(ids, pages):
    result = {}
    for response in pages:
        if not isinstance(response, dict) or not (
            response.get("data") or response.get("errors")
        ):
            raise ValueError("Expected X post lookup data or per-post errors")
        sources = {
            m["media_key"]: Media(media_type=m["type"], **m)
            for m in response.get("includes", {}).get("media", [])
        }
        for p in response.get("data", []):
            pid = p["id"]
            if pid not in ids or pid in result:
                raise ValueError("Unexpected or duplicate post in X lookup")
            if p.get("withheld"):
                result[pid] = ("withheld", ())
                continue
            if skip_sensitive(p):
                result[pid] = ("possibly_sensitive", ())
                continue
            keys = (p.get("attachments") or {}).get("media_keys", [])
            images = labeled_images(
                ("Original post", sources[k]) for k in keys if k in sources
            )
            if images:
                state = "available" if len(images) == min(4, len(set(keys))) else "partial"
            else:
                state = "no_usable_attachment" if keys else "no_attachment"
            result[pid] = state, images
    return {pid: result.get(pid, ("post_unavailable", ())) for pid in ids}


def check(pair, media):
    pid = pair[0].post
    state, images = media[pid]
    row = {
        "post_id": pid,
        "lookup": state,
        "context": "not_requested",
        "images": len(images),
    }
    if not images:
        return row
    row["media_kind"] = (
        "photos"
        if all("(photo)" in label for label, _ in images)
        else (
            "posters" if all("(photo)" not in label for label, _ in images) else "mixed"
        )
    )
    try:
        post = fetch_excerpt("https://x.com/i/status/" + pid, verify_status_id=True)
    except (requests.RequestException, ValueError, TypeError):
        return dict(row, context="error")
    if not post:
        return dict(row, context="unavailable")
    row["context"] = "available"
    row["verdicts"] = judge_drafts(
        pair,
        description(pid, post["excerpt"]),
        ARMS,
        lambda nid, arm: {"images": images if arm == "original_media" else ()},
        "reader-media-v1",
    )
    return row


def run(args):
    parent, enrolled = parent_cases(args.parent)
    if parent["model"] != args.model or parent["snapshot"] != args.snapshot.isoformat():
        raise ValueError(
            "Use the same model and archive release as the parent experiment"
        )
    bounds = periods(args.snapshot)
    if bounds != parent["period_bounds_ms"]:
        raise ValueError("Unexpected parent time periods")
    ids = {pid for group in enrolled.values() for pid in group}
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
            if n["tweetId"] in ids and n["noteAuthorParticipantId"] in writers
        ),
        statuses(args.status),
        bounds[0],
        bounds[-1],
        include_missing=True,
    )
    groups = {}
    for name, labels in enrolled.items():
        start, stop = bounds[:2] if name == "earlier_period" else bounds[2:]
        pairs, _ = select(
            [n for n in notes if n.post in labels and start <= n.at < stop],
            len(labels),
            set(),
        )
        if {a.post: "earlier" if a.helpful else "later" for a, b in pairs} != labels:
            raise ValueError(
                "Could not reconstruct the parent Note pairs with their original labels"
            )
        groups[name] = pairs
    media = original_media(ids, media_lookup(ids, args.post_lookup)) if ids else {}
    os.environ["NOTE_MODEL_NAME"] = args.model
    args.log.parent.mkdir(parents=True, exist_ok=True)
    args.log.touch(mode=0o600, exist_ok=False)
    record(
        args.log,
        event="reader_media_sample",
        selected={
            name: {a.post: [a.note, b.note] for a, b in pairs}
            for name, pairs in groups.items()
        },
    )
    report = {
        "model": args.model,
        "snapshot": parent["snapshot"],
        "parent": args.parent.name,
        "groups": {},
        "endpoint": parent["endpoint"],
        "method": "Reuse both Notes on every completed parent post. Bind original media through the post's official X attachment keys. Repeat two independent text-only checks and one check with the production attachment labels and images. Keep the current ID-matched post excerpt and draft fixed, hide outcomes, and hash-randomize call order.",
        "limits": "Only original photos and video previews can be supplied. Model calls use present-day search and remote image URLs. A recorded image input counts delivery to the model API. The archive pairs condition on different reader outcomes, and estimating CRH per submission requires prospective formal receipts.",
    }
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for name, pairs in groups.items():
            rows = []
            for row in pool.map(check, pairs, repeat(media)):
                record(args.log, event="reader_media_pair", group=name, **row)
                rows.append(row)
            report["groups"][name] = {
                "lookup": dict(Counter(r["lookup"] for r in rows)),
                "media_kind": dict(
                    Counter(r["media_kind"] for r in rows if r.get("media_kind"))
                ),
                **summarize_verdicts(rows, ARMS),
            }
    record(args.log, event="reader_media_result", **report)
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for field in ("notes", "status", "enrollment"):
        cli.add_argument("--" + field, required=True, nargs="+", type=Path)
    cli.add_argument("--snapshot", required=True, type=date.fromisoformat)
    cli.add_argument("--parent", required=True, type=Path)
    cli.add_argument("--log", required=True, type=Path)
    cli.add_argument(
        "--post-lookup",
        type=Path,
        help="Reuse a JSON response from X's post lookup for the completed parent IDs.",
    )
    cli.add_argument("--model", required=True)
    cli.add_argument("--workers", type=int, choices=range(1, 9), default=4)
    run(cli.parse_args())
