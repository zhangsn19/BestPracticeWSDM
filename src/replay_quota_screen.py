"""Count documented quota screening decisions offline, without displaying any drafts."""

import argparse
import json
import math
from collections import Counter
from datetime import datetime
from pathlib import Path


ARM = "public_quota_research"


def timestamp(value):
    instant = datetime.fromisoformat(value)
    if instant.utcoffset() is None:
        raise ValueError("A time zone is required")
    return instant


def read_rows(lines, since):
    for number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError
            if since is None or timestamp(row["at"]) >= since:
                yield row
        except (KeyError, TypeError, ValueError):
            raise ValueError(f"Invalid JSON or timestamp at line {number}") from None


def blocked_review(attempts, reviews, result, decision):
    """Old decisions lack a digest. Require one unambiguous score match in this study."""
    score = decision.get("score")
    if (
        result.get("outcome") != "nonpositive"
        or decision.get("outcome") != "nonpositive"
        or "verified" not in decision or decision["verified"] is not None
        or type(score) not in (int, float) or not math.isfinite(score) or score > 0
    ):
        return None
    matches = [
        a for a in attempts
        if a.get("score") == score and type(a.get("score")) in (int, float)
        and all(r.get("draft_hash", a.get("draft_hash")) == a.get("draft_hash")
                for r in (result, decision))
    ]
    if len(matches) != 1 or matches[0].get("outcome") != "nonpositive":
        return None
    digest = matches[0].get("draft_hash")
    exact = [r for r in reviews if r.get("draft_hash") == digest]
    if not digest or len(exact) != 1:
        return None
    review = exact[0]
    if (review.get("score", score) == score and review.get("evidence") and review.get("supported") is True
            and review.get("all_citations_checked") is True):
        return review
    return None


def replay(lines, *, since=None, floor=-0.5):
    if not math.isfinite(floor) or floor > 0:
        raise ValueError("The floor must be finite and no greater than zero")
    active = {}
    blocked, potential, rewritten_posts = set(), set(), set()
    rewrites = Counter()
    for row in read_rows(lines, since):
        event, post = row.get("event"), row.get("post_id")
        if event == "public_quota_batch":
            active.clear()
        if not post:
            continue
        # A post can recur across batches or repairs, and workers log in parallel.
        if event == "draft_attempt" and row.get("stage") == ARM:
            active[post] = {"attempts": [], "reviews": []}
        if post not in active:
            continue
        cycle = active[post]
        if event == "public_quota_decision":
            active.pop(post)
            review = blocked_review(cycle["attempts"], cycle["reviews"], cycle.get("result", {}), row)
            if review:
                key = post, review["draft_hash"]
                blocked.add(key)
                if row["score"] >= floor and review.get("relation") in ("direct_evidence", "complete_record"):
                    potential.add(key)
        elif event == "draft_attempt":
            if ("result" in cycle or row.get("mode") != "public"
                    or not str(row.get("stage")).startswith(ARM)):
                active.pop(post)
            else:
                cycle["attempts"].append(row)
        elif event == "public_quota_second_draft" and "rewrite" not in cycle:
            attempts = cycle["attempts"]
            if (len(attempts) == 2 and row.get("outcome")
                    and row.get("first") == attempts[0].get("outcome") == "nonpositive"
                    and row.get("outcome") == attempts[1].get("outcome") and "result" not in cycle):
                rewrites[row["outcome"]] += 1
                rewritten_posts.add(post)
                cycle["rewrite"] = True
        elif (event == "public_quota_material_review" and "result" not in cycle
              and any(a.get("draft_hash") == row.get("draft_hash") for a in cycle["attempts"])):
            cycle["reviews"].append(row)
        elif event == "public_quota_research_result":
            if "result" in cycle:
                active.pop(post)
            else:
                cycle["result"] = row

    def counts(keys):
        return {"drafts": len(keys), "posts": len({p for p, _ in keys})}

    total = rewrites.total()
    return {
        "since": since.isoformat() if since is not None else None,
        "floor": floor,
        "material_verified_nonpositive_blocked": counts(blocked),
        "potential_extra_checks": counts(potential),
        "nonpositive_rewrites": {
            "attempts": total, "posts": len(rewritten_posts),
            "positive": rewrites["positive"], "still_nonpositive": rewrites["nonpositive"],
            "other": total - rewrites["positive"] - rewrites["nonpositive"],
            "positive_rate": rewrites["positive"] / total if total else None,
        },
        "scope": "Screening counts only. The logs cannot establish final approval or CRH.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--since", type=timestamp, help="Inclusive ISO 8601 timestamp with time zone")
    parser.add_argument("--floor", type=float, default=-0.5, help="Inclusive lower score bound")
    args = parser.parse_args()
    try:
        with args.log.open(encoding="utf-8-sig") as lines:
            print(json.dumps(replay(lines, since=args.since, floor=args.floor), indent=2))
    except ValueError as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
