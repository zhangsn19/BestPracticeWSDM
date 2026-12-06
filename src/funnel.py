"""Report front-to-back denominators from this writer's historical and current event formats."""

import argparse
import json
import sqlite3
from collections import Counter
from hashlib import sha256
from pathlib import Path


def summarize(directory):
    researched, drafted, verified, evaluated, positive, local = (
        set() for _ in range(6)
    )
    fingerprints, repeats = set(), set()
    counts = Counter()
    for path in sorted(directory.glob("*.jsonl")):
        model = ""
        for line in path.read_text().splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                # A concurrent writer can have an incomplete trailing line.
                continue
            kind, post = row.get("event"), row.get("post_id")
            if kind == "started":
                model = row.get("model", "")
            if not post:
                continue
            event_id = (row.get("at"), kind, post)
            if event_id in repeats:
                continue
            repeats.add(event_id)
            if model.startswith("fullfact-local"):
                if kind == "decision":
                    local.add(post)
                continue
            if kind not in {
                "decision",
                "revision",
                "evaluation",
                "evaluation_error",
                "draft_attempt",
            }:
                continue
            researched.add(post)
            if kind == "evaluation":
                counts["x_scores"] += 1
                evaluated.add(post)
                if row["claim_opinion_score"] > 0:
                    counts["positive_x_scores"] += 1
                    positive.add(post)
            if (
                kind in {"evaluation", "evaluation_error"}
                or row.get("outcome") in {"model_pass", "passed"}
                or row.get("verified")
            ):
                verified.add(post)
            digest = row.get("draft_hash")
            if row.get("draft"):
                digest = sha256(row["draft"].encode()).hexdigest()
            if digest:
                fingerprints.add((post, digest))
            if digest or any(
                str(row.get(k, "")).startswith("DRAFT FAILED")
                for k in ("incumbent", "challenger", "outcome")
            ):
                drafted.add(post)
            if kind == "draft_attempt":
                counts["instrumented_model_attempts"] += 1
    drafted.update(verified)
    report = {
        "network_unique_candidate_posts": len(researched),
        "network_posts_with_generated_draft_lower_bound": len(drafted),
        "distinct_generated_texts_with_fingerprint_lower_bound": len(fingerprints),
        "network_posts_with_verified_draft_lower_bound": len(verified),
        "network_posts_with_x_score": len(evaluated),
        "x_score_calls_with_result": counts["x_scores"],
        "positive_x_score_calls": counts["positive_x_scores"],
        "posts_with_any_positive_x_score": len(positive),
        "network_attempt_events_since_instrumentation": counts[
            "instrumented_model_attempts"
        ],
        "local_match_unique_posts": len(local),
        "unique_posts_across_network_and_local": len(local | researched),
    }
    path = directory / "competition.sqlite3"
    if not path.exists():
        return report
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as db:
        submitted = {
            p
            for (p,) in db.execute(
                "SELECT post FROM submissions WHERE mode='test' AND stage='confirmed'"
            )
        }
        report["test_confirmed_posts"] = len(submitted)
        if db.execute(
            "SELECT 1 FROM sqlite_master WHERE name='official_quality'"
        ).fetchone():
            outcomes = dict(
                db.execute("SELECT post,value FROM official_quality WHERE mode='test'")
            )
            good = {p for p in submitted if outcomes.get(p) == 1}
            report.update(
                test_all_three_evaluated=len(submitted & outcomes.keys()),
                test_triple_high=len(good),
                triple_high_among_network_candidates=len(good & researched),
                triple_high_among_posts_with_known_drafts=len(good & drafted),
            )
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--directory", type=Path, default=Path(".run"))
    print(json.dumps(summarize(p.parse_args().directory), indent=2))
