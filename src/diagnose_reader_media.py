"""Independently classify the evidence gap on rejected drafts from a completed media comparison."""

import argparse
import os
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

from iterate import record
from note_writer.llm_util import get_grok_search_json_response
from note_writer.reader_sources import fetch_excerpt
from note_writer.write_note import verification_prompt
from rating_lag import tables
from retry_yield import read_events
from validate_reader_media import ARMS, media_lookup, original_media, parent_cases
from validate_reader_verifier import description, summarize_verdicts

FINDINGS = (
    "supported",
    "target_claim_unclear",
    "no_material_correction",
    "cited_source_unavailable",
    "media_identity_or_provenance",
    "date_or_scope_mismatch",
    "other_unsupported_assertion",
    "other",
)
SCHEMA = {
    "type": "object",
    "properties": {"finding": {"type": "string", "enum": list(FINDINGS)}},
    "required": ["finding"],
    "additionalProperties": False,
}


def inspect_post(pid, drafts, images, model):
    try:
        post = fetch_excerpt("https://x.com/i/status/" + pid, verify_status_id=True)
    except (requests.RequestException, ValueError, TypeError):
        post = None
    if not post or not images:
        return {k: "input_unavailable" for k in drafts}
    results = {}
    for label, draft in drafts.items():
        prompt = verification_prompt(description(pid, post["excerpt"]), draft, images)
        prompt += (
            "\nMake your own determination. Return supported if the draft passes. Otherwise select the "
            "single most decisive remaining obstacle from the schema. Choose cited_source_unavailable "
            "when the necessary source cannot be read. Choose media_identity_or_provenance when "
            "available evidence cannot identify this particular image, clip, date or origin."
        )
        try:
            response = get_grok_search_json_response(
                prompt, SCHEMA, images=images, model_override=model
            )
            finding = response["finding"]
            if finding not in FINDINGS:
                raise ValueError("Unknown verifier diagnosis")
            results[label] = finding
        except (
            requests.RequestException,
            RuntimeError,
            ValueError,
            KeyError,
            TypeError,
        ):
            results[label] = "diagnosis_error"
    return results


def rejected_cases(parent_path, media_path):
    parent, labels = parent_cases(parent_path)
    trace = list(read_events(media_path))
    if (
        len(trace) < 2
        or trace[0].get("event") != "reader_media_sample"
        or trace[-1].get("event") != "reader_media_result"
        or trace[-1]["parent"] != parent_path.name
        or trace[-1]["snapshot"] != parent["snapshot"]
        or trace[-1]["model"] != parent["model"]
    ):
        raise ValueError("Expected the linked completed media comparison")
    chosen = trace[0]["selected"]
    if set(chosen) != set(labels) or set(trace[-1]["groups"]) != set(labels) or any(
        r.get("event") != "reader_media_pair" or r.get("group") not in labels for r in trace[1:-1]
    ):
        raise ValueError("Unexpected period or event in media comparison")
    by_post = {}
    for group, order in labels.items():
        rows = [
            r
            for r in trace[1:-1]
            if r.get("event") == "reader_media_pair" and r["group"] == group
        ]
        if (
            set(order) != set(chosen[group])
            or [r["post_id"] for r in rows] != list(chosen[group])
            or any(
                trace[-1]["groups"][group].get(k) != v
                for k, v in summarize_verdicts(rows, ARMS).items()
            )
        ):
            raise ValueError("Media comparison rows disagree with the frozen sample")
        for row in rows:
            pid = row["post_id"]
            checks = row.get("verdicts", {})
            if set(checks) != {"first_crh", "other"} or not all(
                set(a) == set(ARMS) and all(type(v) is bool for v in a.values())
                for a in checks.values()
            ):
                continue
            earlier, later = chosen[group][pid]
            ids = (earlier, later) if order[pid] == "earlier" else (later, earlier)
            rejected = {
                k: n
                for k, n in zip(("first_crh", "other"), ids, strict=True)
                if not checks[k]["original_media"]
            }
            if rejected:
                by_post[pid] = rejected
    return parent, labels, by_post


def archived_drafts(by_post, paths):
    targets = {nid: pid for pid, group in by_post.items() for nid in group.values()}
    texts = {
        r["noteId"]: r["summary"]
        for r in tables(paths, {"noteId", "tweetId", "summary"})
        if r["noteId"] in targets and r["tweetId"] == targets[r["noteId"]]
    }
    if set(texts) != set(targets):
        raise ValueError("Archived note text missing from this release")
    return texts


def run(args):
    parent, labels, by_post = rejected_cases(args.parent, args.media_run)
    texts = archived_drafts(by_post, args.notes)
    all_ids = set().union(*(g.keys() for g in labels.values()))
    media = (
        original_media(all_ids, media_lookup(all_ids, args.post_lookup))
        if by_post
        else {}
    )
    args.log.parent.mkdir(parents=True, exist_ok=True)
    args.log.touch(mode=0o600, exist_ok=False)
    os.environ["NOTE_MODEL_NAME"] = parent["model"]
    record(args.log, event="reader_media_diagnosis_sample", selected=by_post)

    def inspect(pid):
        return inspect_post(
            pid,
            {k: texts[nid] for k, nid in by_post[pid].items()},
            media[pid][1],
            parent["model"],
        )

    counts = {"first_crh": Counter(), "other": Counter()}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for pid, result in zip(by_post, pool.map(inspect, by_post), strict=True):
            for label, finding in result.items():
                counts[label][finding] += 1
            record(
                args.log, event="reader_media_diagnosis", post_id=pid, findings=result
            )
    record(
        args.log,
        event="reader_media_diagnosis_result",
        model=parent["model"],
        snapshot=parent["snapshot"],
        media_run=args.media_run.name,
        posts=len(by_post),
        groups=counts,
        method="One independent structured recheck per rejected original-media verdict from complete six-check pairs. Each model call sees the same archived draft and the currently available target excerpt and visuals, with both the selection and reader outcomes hidden.",
        limits="The reported obstacle is the new verifier's own assessment. A claimed access problem or provenance gap needs independent confirmation.",
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for field in ("parent", "media-run", "log"):
        cli.add_argument("--" + field, required=True, type=Path)
    cli.add_argument("--notes", nargs="+", required=True, type=Path)
    cli.add_argument("--post-lookup", type=Path)
    cli.add_argument("--workers", type=int, choices=range(1, 9), default=4)
    run(cli.parse_args())
