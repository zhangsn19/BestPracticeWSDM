"""Describe citations of the target post in the same dated public data used for the writer's other source studies."""

import argparse
import json
from collections import Counter, defaultdict
from datetime import date
from itertools import product
from pathlib import Path

from note_writer.reader_sources import status_id
from public_length_pairs import read_notes
from rating_lag import enrolled_writers, statuses, tables
from source_history import HOUR, periods


def summarize(rows):
    counts = {
        k: Counter(eligible=0, with_status=0, first_crh_by_72h=0)
        for k in ("only_target", "target_and_other", "other_only")
    }
    per_post = defaultdict(lambda: defaultdict(list))
    for n in rows:
        matches = [status_id(url) == n.post for url in n.sources]
        cls = (
            "only_target"
            if all(matches)
            else "target_and_other"
            if any(matches)
            else "other_only"
        )
        counts[cls].update(
            eligible=1,
            with_status=n.helpful is not None,
            first_crh_by_72h=n.helpful is True,
        )
        per_post[n.post][cls].append(n)
    paired = []
    for groups in per_post.values():
        pairs = (
            (a, b)
            for a, b in product(groups["only_target"], groups["other_only"])
            if a.writer != b.writer and abs(a.at - b.at) <= HOUR
        )
        closest = min(
            pairs,
            key=lambda pair: (abs(pair[0].at - pair[1].at), pair[0].note, pair[1].note),
            default=None,
        )
        if closest:
            paired.append(closest)
    observed = [
        (a, b) for a, b in paired if a.helpful is not None and b.helpful is not None
    ]
    return {
        "population": "URL-citing misleading-note proposals by writers marked apiEarnedIn, written when the original post was under eight hours old. A target citation is a direct HTTPS X/Twitter status URL naming the original post, as recognized by the writer. Shorteners and links to individual media are not resolved.",
        "endpoint": "First non-NMR status is CRH within 72 hours of each Note being written. Missing status is shown separately.",
        "limits": "The archive contains authors’ final citations, not reader-suggested links or rejected drafts. These associations do not measure the effect of removing a reader suggestion.",
        "counts": counts,
        "closest_same_post_within_hour": {
            "selected": len(paired),
            "both_status_available": len(observed),
            "target_only_crh": sum(a.helpful for a, b in observed),
            "other_only_crh": sum(b.helpful for a, b in observed),
            "target_was_only_crh": sum(
                a.helpful and not b.helpful for a, b in observed
            ),
            "other_was_only_crh": sum(b.helpful and not a.helpful for a, b in observed),
        },
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--snapshot", type=date.fromisoformat, required=True)
    for field in ("notes", "status", "enrollment"):
        cli.add_argument("--" + field, type=Path, nargs="+", required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    start, stop = periods(args.snapshot)[-2:]
    raw = tables(
        args.notes,
        {
            "noteId",
            "tweetId",
            "noteAuthorParticipantId",
            "createdAtMillis",
            "summary",
            "classification",
        },
    )
    writers = enrolled_writers(args.enrollment)
    rows, missing, invalid = read_notes(
        (n for n in raw if n["noteAuthorParticipantId"] in writers),
        statuses(args.status),
        start,
        stop,
        include_missing=True,
    )
    result = summarize(rows)
    result.update(
        snapshot=args.snapshot.isoformat(),
        period_start_end_exclusive_ms=[start, stop],
        notes_missing_status=missing,
        excluded_invalid_first_crh_timestamps_all_writers=invalid,
    )
    args.output.write_text(json.dumps(result, indent=2) + "\n")
