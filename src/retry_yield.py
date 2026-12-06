"""Audit second distinct X-scored test drafts across a chronological split."""

import argparse
import json
import math
from collections import defaultdict
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path

import dotenv

from check_scores import get_all_test_notes_written
from quality import triple_high


def first_versions(events):
    versions = defaultdict(dict)
    for e in events:
        if (
            e.get("event") != "draft_attempt"
            or e.get("mode") != "test"
            or not e.get("verified")
        ):
            continue
        post, digest, score = e.get("post_id"), e.get("draft_hash"), e.get("score")
        if (
            not post
            or not digest
            or not e.get("at")
            or type(score) not in (float, int)
            or not math.isfinite(score)
        ):
            continue
        at = datetime.fromisoformat(e["at"]).astimezone(UTC)
        existing = versions[post].get(digest)
        if existing is None or at < existing[0]:
            versions[post][digest] = at, score, digest
    first_two = {}
    for post, records in versions.items():
        ordered = sorted(records.values())
        if ordered[0][1] <= 0:
            first_two[post] = ordered[:2]
    return first_two


def summarize(events, receipts, cutoff):
    first_two = first_versions(events)
    labels = {}
    for note in receipts:
        info = note.get("info") or {}
        post = info.get("post_id") or note.get("post_id")
        if post and isinstance(info.get("text"), str) and info["text"]:
            labels[str(post), sha256(info["text"].encode()).hexdigest()] = triple_high(
                note
            )

    def counts(rows):
        next_scores = [(p, vs[1]) for p, vs in rows if len(vs) == 2]
        matches = [
            labels[p, digest]
            for p, (_, _, digest) in next_scores
            if (p, digest) in labels
        ]
        return {
            "initial_nonpositive_posts": len(rows),
            "with_second_distinct_scored_text": len(next_scores),
            "second_x_positive": sum(score > 0 for _, (_, score, _) in next_scores),
            "second_text_matches_official_receipt": len(matches),
            "matched_receipt_pending_or_unknown": matches.count(None),
            "second_text_confirmed_three_high": matches.count(1),
        }

    earlier = [(p, vs) for p, vs in first_two.items() if vs[0][0] < cutoff]
    # Later outcomes from these earlier posts cannot enter fitting or holdout.
    training = [(p, vs) for p, vs in earlier if len(vs) == 2 and vs[1][0] < cutoff]
    later = [(p, vs) for p, vs in first_two.items() if vs[0][0] >= cutoff]
    observed = sorted(vs[0][1] for _, vs in training)
    threshold = observed[len(observed) * 3 // 4] if observed else None
    report = {
        "cutoff_utc": cutoff.isoformat(),
        "first_score_threshold": threshold,
        "population": "First two distinct independently verified, scored test texts per post in the supplied log, when the first X score was nonpositive. Versions may come from different policies.",
        "endpoint": "Positive X score on the second text. Official outcomes require an exact text hash on the same post's receipt. Posts without a second score have no observed second outcome.",
        "threshold_rule": "Order statistic at floor(0.75*n) in sorted first scores from pairs completed before cutoff. Later posts first received a score on or after cutoff.",
        "before_cutoff_initial_nonpositive_posts": len(earlier),
        "discovery_pairs": len(training),
        "whole_population": counts(list(first_two.items())),
    }
    if threshold is not None:
        for name, rows in (("discovery", training), ("later", later)):
            report[name] = {
                "nearer": counts([(p, vs) for p, vs in rows if vs[0][1] >= threshold]),
                "lower": counts([(p, vs) for p, vs in rows if vs[0][1] < threshold]),
            }
    return report


def read_events(path):
    with path.open() as stream:
        for line in stream:
            try:
                yield json.loads(line)
            except ValueError:
                continue


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--log", type=Path, default=Path(".run/competition.jsonl"))
    cli.add_argument(
        "--cutoff", required=True, help="ISO 8601 discovery end with time zone"
    )
    cli.add_argument("--output", type=Path)
    args = cli.parse_args()
    cutoff = datetime.fromisoformat(args.cutoff)
    if cutoff.tzinfo is None:
        cli.error("--cutoff must include a time zone")
    dotenv.load_dotenv()
    result = summarize(
        read_events(args.log), get_all_test_notes_written(), cutoff.astimezone(UTC)
    )
    result["checked_at_utc"] = datetime.now(UTC).isoformat()
    output = json.dumps(result, indent=2) + "\n"
    if args.output:
        args.output.write_text(output)
    else:
        print(output, end="")
