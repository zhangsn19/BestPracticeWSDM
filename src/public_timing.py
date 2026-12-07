"""Compare earlier and later API notes on the same post with balanced writer order."""

import argparse
import json
from collections import Counter, defaultdict
from datetime import date
from hashlib import sha256
from itertools import product
from pathlib import Path
from statistics import median

from public_draft_ranker import select_pairs
from public_length_pairs import post_age_ms, read_notes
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


def boundary_cohort(rows):
    upper_bounds = {
        "under_4h": 4 * HOUR,
        "4_to_under_8h": 8 * HOUR,
        "8_to_under_12h": 12 * HOUR,
        "12_to_under_24h": 24 * HOUR,
    }
    bands = {
        key: {"eligible_notes": 0, "with_status": 0, "first_crh_by_72h": 0}
        for key in upper_bounds
    }
    near = defaultdict(lambda: ([], []))
    for note in rows:
        age = post_age_ms(note.post, note.at)
        if not 0 <= age < 24 * HOUR:
            continue
        band = next(key for key, limit in upper_bounds.items() if age < limit)
        bands[band]["eligible_notes"] += 1
        bands[band]["with_status"] += note.helpful is not None
        bands[band]["first_crh_by_72h"] += note.helpful is True
        if 7 * HOUR <= age < 9 * HOUR:
            near[note.post][int(age >= 8 * HOUR)].append(note)
    matched = []
    for before, after in near.values():
        candidates = (
            (a, b)
            for a, b in product(before, after)
            if a.writer != b.writer and b.at - a.at <= HOUR
        )
        pair = min(
            candidates,
            key=lambda pair: (pair[1].at - pair[0].at, pair[0].note, pair[1].note),
            default=None,
        )
        if pair:
            matched.append(pair)
    for data in bands.values():
        n, known, crh = (
            data["eligible_notes"],
            data["with_status"],
            data["first_crh_by_72h"],
        )
        missing = n - known
        data["missing_status"] = missing
        data["crh_fraction_among_observed"] = crh / known if known else None
        data["fraction_bounds_with_missing"] = (
            [crh / n, (crh + missing) / n] if n else None
        )
    complete = [
        (a, b) for a, b in matched if a.helpful is not None and b.helpful is not None
    ]
    return {
        "by_post_age_at_writing": bands,
        "same_post_across_eight_hours": {
            "selected_posts": len(matched),
            "missing_either_status": len(matched) - len(complete),
            **balance(complete),
        },
    }


def study(rows, bounds, *, boundary=False):
    a, b, c, d = bounds
    early = [r for r in rows if a <= r.at < b]
    seen = {r.post for r in early}
    late = [r for r in rows if c <= r.at < d and r.post not in seen]
    if boundary:
        return {
            "period_bounds_ms": bounds,
            "earlier_period": boundary_cohort(early),
            "later_period": boundary_cohort(late),
            "endpoint": "First non-NMR status is CRH within 72 hours after each note was created.",
            "method": "Count URL-citing, misleading-note proposals by apiEarnedIn writers while the post was under 24 hours old. Periods have disjoint posts. For the same-post comparison, select the closest pair of different writers on opposite sides of eight hours within one hour of each other. The balanced subset also matches each pair of writers on how often each wrote first.",
            "limits": "The age-band fraction uses available status history. Bounds assign every missing status to failure or success. Same-post pairs are selected before checking whether both statuses are available. The feed arrival time, rating exposure and whether a later note could have been written earlier are unknown. The historical rates do not estimate this writer's additional CRH from extending its deadline.",
        }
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
    cli.add_argument(
        "--eight-hour-boundary",
        action="store_true",
        help="Compare the 8-hour publishing guideline with notes written up to post age 24 hours.",
    )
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
        max_post_age_ms=(24 if args.eight_hour_boundary else 8) * HOUR,
        include_missing=args.eight_hour_boundary,
    )
    report = study(rows, bounds, boundary=args.eight_hour_boundary)
    report.update(
        snapshot=args.snapshot.isoformat(),
        invalid_first_crh_time_all_writers=invalid,
    )
    report[
        "api_under_24h_notes_without_status"
        if args.eight_hour_boundary
        else "api_timely_notes_without_status"
    ] = missing
    print(json.dumps(report, indent=2))
