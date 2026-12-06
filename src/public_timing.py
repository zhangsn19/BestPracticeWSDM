"""Compare earlier and later API notes on the same post with balanced writer order."""

import argparse
import json
from collections import Counter, defaultdict
from datetime import date
from hashlib import sha256
from pathlib import Path
from statistics import median

from public_draft_ranker import select_pairs
from public_length_pairs import read_notes
from rating_lag import enrolled_writers, statuses, tables
from source_history import HOUR, periods


def counts(pairs):
    early = sum(a.helpful for a, _ in pairs)
    late = sum(b.helpful for _, b in pairs)
    return {
        "posts": len(pairs),
        "earlier_crh": early,
        "later_crh": late,
        "only_earlier_crh": sum(a.helpful and not b.helpful for a, b in pairs),
        "only_later_crh": sum(b.helpful and not a.helpful for a, b in pairs),
        "median_gap_seconds": median((b.at - a.at) / 1000 for a, b in pairs)
        if pairs
        else None,
    }


def balance(pairs):
    # Select paired posts without looking at their outcome. Each author writes first
    # as often as the other, even when a single author is usually much quicker.
    by_writers = defaultdict(lambda: defaultdict(list))
    for pair in pairs:
        a, b = pair
        by_writers[tuple(sorted((a.writer, b.writer)))][a.writer].append(pair)
    balanced = []
    directions = Counter()
    for (a, b), groups in by_writers.items():
        n = min(len(groups[a]), len(groups[b]))
        if not n:
            continue
        selected = []
        for writer in (a, b):
            selected.extend(
                sorted(
                    groups[writer],
                    key=lambda p: sha256(("timing-v1/" + p[0].post).encode()).digest(),
                )[:n]
            )
        advantage = sum(int(x.helpful) - int(y.helpful) for x, y in selected)
        directions[
            "earlier" if advantage > 0 else "later" if advantage < 0 else "tie"
        ] += 1
        balanced.extend(selected)
    return {
        "eligible": counts(pairs),
        "balanced": counts(balanced),
        "author_pair_directions": dict(directions),
    }


def cohort(rows):
    pairs = select_pairs(rows, different_text=False, minimum_gap_ms=1)
    return {
        "eligible_api_notes": len(rows),
        "overall": balance(pairs),
        "identical_urls": balance([(a, b) for a, b in pairs if a.sources == b.sources]),
        "by_posting_gap": {
            label: balance([(a, b) for a, b in pairs if low <= b.at - a.at < high])
            for label, low, high in (
                ("under_1_min", 1, 60_000),
                ("1_to_under_10_min", 60_000, 600_000),
                ("10_to_60_min", 600_000, HOUR + 1),
            )
        },
    }


def study(rows, bounds):
    a, b, c, d = bounds
    early = [r for r in rows if a <= r.at < b]
    seen = {r.post for r in early}
    late = [r for r in rows if c <= r.at < d and r.post not in seen]
    return {
        "period_bounds_ms": bounds,
        "earlier_period": cohort(early),
        "later_period": cohort(late),
        "endpoint": "First non-NMR status is CRH within 72 hours of each note's creation.",
        "method": "For each post choose the closest pair of distinct apiEarnedIn writers with a positive time gap up to one hour. Both notes cite a URL and were written before post age eight hours. Include identical wording. Within each writer pair balance which author wrote first across posts, separately in each period, timing band and identical-URL subset. A later-period post cannot also occur in the earlier period.",
        "limits": "The export does not reveal when a writer received the post or how long it spent researching. Different notes may address different claims or compete for attention. Timing associations do not identify the effect of faster research.",
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--snapshot", type=date.fromisoformat, required=True)
    for name in ("notes", "status", "enrollment"):
        cli.add_argument("--" + name, type=Path, nargs="+", required=True)
    args = cli.parse_args()
    bounds = periods(args.snapshot)
    writers = enrolled_writers(args.enrollment)
    raw = tables(
        args.notes,
        {
            "noteId",
            "tweetId",
            "summary",
            "classification",
            "createdAtMillis",
            "noteAuthorParticipantId",
        },
    )
    rows, missing, invalid = read_notes(
        (r for r in raw if r["noteAuthorParticipantId"] in writers),
        statuses(args.status),
        bounds[0],
        bounds[-1],
    )
    report = study(rows, bounds)
    report.update(
        snapshot=args.snapshot.isoformat(),
        api_timely_notes_without_status=missing,
        invalid_first_crh_time_all_writers=invalid,
    )
    print(json.dumps(report, indent=2))
