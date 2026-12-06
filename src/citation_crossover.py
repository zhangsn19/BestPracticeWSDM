"""Compare citation host count across same-post notes, balancing the two authors across posts."""

import argparse
import json
from collections import Counter, defaultdict
from datetime import date
from hashlib import sha256
from pathlib import Path
from urllib.parse import urlsplit

from public_draft_ranker import prose, select_pairs
from public_length_pairs import read_notes
from rating_lag import enrolled_writers, statuses, tables
from source_history import HOUR, periods


def host_count(note):
    return len(
        {
            (urlsplit(u).hostname or "").lower().removeprefix("www.").rstrip(".")
            for u in note.sources
        }
    )


def counts(pairs):
    more = sum(m.helpful for m, f in pairs)
    fewer = sum(f.helpful for m, f in pairs)
    return {
        "posts": len(pairs),
        "more_hosts_crh": more,
        "fewer_hosts_crh": fewer,
        "only_more_hosts_crh": sum(m.helpful and not f.helpful for m, f in pairs),
        "only_fewer_hosts_crh": sum(f.helpful and not m.helpful for m, f in pairs),
    }


def compare(pairs):
    groups = defaultdict(lambda: defaultdict(list))
    all_pairs = []
    for a, b in pairs:
        na, nb = host_count(a), host_count(b)
        if na == nb:
            continue
        more, fewer = (a, b) if na > nb else (b, a)
        groups[tuple(sorted((a.writer, b.writer)))][more.writer].append((more, fewer))
        all_pairs.append((more, fewer))
    balanced = []
    authors, blocks = Counter(), Counter()

    def order(pair):
        return sha256(("citation-crossover-v1/" + pair[0].post).encode()).digest()

    for (a, b), by_author in groups.items():
        left, right = sorted(by_author[a], key=order), sorted(by_author[b], key=order)
        if not left or not right:
            continue
        group_delta = 0
        for x, y in zip(left, right):
            balanced.extend((x, y))
            delta = sum(int(m.helpful) - int(f.helpful) for m, f in (x, y))
            group_delta += delta
            blocks["more" if delta > 0 else "fewer" if delta < 0 else "tie"] += 1
        authors[
            "more" if group_delta > 0 else "fewer" if group_delta < 0 else "tie"
        ] += 1
    return {
        "all_unequal_host_pairs": counts(all_pairs),
        "balanced": counts(balanced),
        "balanced_blocks": dict(blocks),
        "balanced_author_pairs": dict(authors),
        "balanced_more_hosts_written_later": counts(
            [(m, f) for m, f in balanced if m.at > f.at]
        ),
        "balanced_more_hosts_written_earlier": counts(
            [(m, f) for m, f in balanced if m.at < f.at]
        ),
    }


def cohort(rows):
    pairs = select_pairs(rows)
    shared = [(a, b) for a, b in pairs if set(a.sources) & set(b.sources)]
    return {
        "eligible_api_notes": len(rows),
        "same_post_pairs": len(pairs),
        "all": compare(pairs),
        "shared_url": compare(shared),
    }


def study(rows, bounds):
    train_start, train_end, later_start, later_end = bounds
    early_end = train_start - 72 * HOUR
    early_start = early_end - 28 * 24 * HOUR
    history = [r for r in rows if train_start <= r.at < train_end]
    prior = [r for r in rows if early_start <= r.at < early_end]
    seen = {r.post for r in [*history, *prior]}
    texts = {prose(r).casefold() for r in [*history, *prior]}
    later = [
        r
        for r in rows
        if later_start <= r.at < later_end
        and r.post not in seen
        and prose(r).casefold() not in texts
    ]
    return {
        "earlier_bounds_ms": [early_start, early_end],
        "later_bounds_ms": [later_start, later_end],
        "earlier": cohort(prior),
        "later": cohort(later),
        "endpoint": "First non-NMR status is CRH within 72 hours after the note.",
        "method": "Use one closest-in-time pair of different API writers within an hour per post, both within eight hours of the post. In each author pair, hash-order posts and match those on which each author in turn used more distinct hostnames. Repeat the matching from scratch in the shared-URL subset. Later notes exclude posts and normalized prose from earlier and training windows.",
        "limits": "Exploratory follow-up to the structural ranker. Both members of each matched block contribute one observation on each side for each author. Sources, claims, exposure, publication order and wording can differ. Distinct hostnames do not establish independent reporting. Archived contributions come from other authors.",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=date.fromisoformat, required=True)
    for arg in ("notes", "enrollment", "status"):
        parser.add_argument("--" + arg, type=Path, nargs="+", required=True)
    args = parser.parse_args()
    bounds = periods(args.snapshot)
    writers = enrolled_writers(args.enrollment)
    rows, missing, invalid = read_notes(
        tables(
            args.notes,
            {
                "noteId",
                "tweetId",
                "summary",
                "classification",
                "createdAtMillis",
                "noteAuthorParticipantId",
            },
        ),
        statuses(args.status),
        bounds[0] - 31 * 24 * HOUR,
        bounds[-1],
    )
    report = study([n for n in rows if n.writer in writers], bounds)
    report.update(
        snapshot=args.snapshot.isoformat(),
        all_writer_eligible_without_status=missing,
        invalid_first_crh_time=invalid,
    )
    print(json.dumps(report, indent=2))
