"""Compare published ballots from readers who rated two different Notes on the same post."""

import argparse
import json
from collections import Counter, defaultdict
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from tempfile import NamedTemporaryFile

from public_rating_snapshot import VOTE_LEVELS, matching_rows, merge_vote, read_ratings
from source_history import HOUR


def read_post_notes(path, posts):
    fields = (
        "noteId",
        "tweetId",
        "noteAuthorParticipantId",
        "createdAtMillis",
        "classification",
    )
    return [
        (nid.decode(), (pid.decode(), author, int(at), kind))
        for nid, pid, author, at, kind in matching_rows(
            path, posts, fields, match_column="tweetId"
        )
    ]


def team_pairs(receipts, records, team_ids):
    """Freeze the matches using the original and the writers before inspecting any ballots."""
    by_post = defaultdict(list)
    for nid, (post, author, _, kind) in records.items():
        if (
            author
            and kind == b"MISINFORMED_OR_POTENTIALLY_MISLEADING"
            and nid not in team_ids
        ):
            by_post[post].append(nid)
    pairs = []
    matched = set()
    for nid, post in receipts.items():
        if nid not in records:
            continue
        pid, author, _, _ = records[nid]
        if pid != post or not author:
            raise ValueError(
                "Archived team Note disagrees with its receipt or has no author"
            )
        matched.add(nid)
        pairs.extend(
            (nid, other) for other in by_post[pid] if author != records[other][1]
        )
    return matched, sorted(pairs)


def compare(left, right):
    shared = left.keys() & right.keys()
    return {
        "left_raters": len(left),
        "right_raters": len(right),
        "shared_raters": len(shared),
        "levels_left_only": dict(Counter(left[k] for k in left.keys() - shared)),
        "levels_right_only": dict(Counter(right[k] for k in right.keys() - shared)),
        "paired_levels_left_then_right": dict(
            Counter(f"{left[k]}/{right[k]}" for k in shared)
        ),
    }


def sum_pair_counts(rows, window_name="through_release"):
    totals = Counter()
    levels = {
        key: Counter()
        for key in (
            "levels_left_only",
            "levels_right_only",
            "paired_levels_left_then_right",
        )
    }
    for row in rows:
        if row["coverage"] == "counted":
            window = row["windows"][window_name]
            totals.update(
                {k: window[k] for k in ("left_raters", "right_raters", "shared_raters")}
            )
            for key, counts in levels.items():
                counts.update(window[key])
    return {**totals, **levels}


def pair_windows(day, created, ballots, left, right):
    conservative_cutoff = int(
        (datetime.combine(day, time.min, UTC) - timedelta(hours=48)).timestamp() * 1000
    )
    windows = {}
    for age in (1, 4, None):
        views = [
            {
                r: level.decode() if level in VOTE_LEVELS else "UNKNOWN"
                for r, (at, level, _) in ballots[nid].items()
                if age is None or at - created[nid] <= age * HOUR
            }
            for nid in (left, right)
        ]
        window = compare(*views)
        if age is not None:
            window["both_age_windows_before_conservative_cutoff"] = (
                max(created[left], created[right]) + age * HOUR <= conservative_cutoff
            )
        windows["through_release" if age is None else f"by_{age}h"] = window
    return windows


def study(directory, day, pairs, shard_count):
    # Preserve left/right order. Count repeated input pairs once.
    pairs = list(dict.fromkeys(tuple(p) for p in pairs))
    ids = {nid for pair in pairs for nid in pair}
    if not pairs or any(len(p) != 2 or p[0] == p[1] for p in pairs):
        raise ValueError("Provide at least one pair of distinct Note IDs")
    if len({frozenset(p) for p in pairs}) != len(pairs):
        raise ValueError("A pair was supplied in both directions")
    if any(not nid.isascii() or not nid.isdecimal() for nid in ids):
        raise ValueError("Expected numeric Note IDs")
    root = directory / day.strftime("%Y/%m/%d")
    shards = sorted((root / "noteRatings").glob("ratings-*.zip"))
    if shard_count < 1 or [p.name for p in shards] != [
        f"ratings-{i:05}.zip" for i in range(shard_count)
    ]:
        raise ValueError(
            "Cached ratings shards must match the complete published inventory for this day"
        )

    notes = {}
    for path in sorted((root / "notes").glob("notes-*.zip")):
        for nid, post, author, at in matching_rows(
            path,
            ids,
            ("noteId", "tweetId", "noteAuthorParticipantId", "createdAtMillis"),
        ):
            key, record = nid.decode(), (post, author, int(at))
            if (
                not post.isdigit()
                or not author
                or notes.setdefault(key, record) != record
            ):
                raise ValueError("Incomplete or conflicting Note record")
    valid = []
    rows = []
    for a, b in pairs:
        if a not in notes or b not in notes:
            rows.append({"left": a, "right": b, "coverage": "missing_note_record"})
        elif notes[a][0] != notes[b][0] or notes[a][1] == notes[b][1]:
            raise ValueError(
                "Each pair must be different writers on the same original post"
            )
        else:
            valid.append((a, b))

    target_ids = {nid for pair in valid for nid in pair}
    ballots = {nid: {} for nid in target_ids}
    if valid:
        for path in shards:
            for (nid, rater), (at, level, reasons) in read_ratings(
                path, target_ids
            ).items():
                if at < notes[nid][2]:
                    raise ValueError("A ballot predates its Note")
                merge_vote(ballots[nid], rater, at, level, reasons)

    created = {nid: note[2] for nid, note in notes.items()}
    for a, b in valid:
        windows = pair_windows(day, created, ballots, a, b)
        rows.append({"left": a, "right": b, "coverage": "counted", "windows": windows})
    return {
        "snapshot": day.isoformat(),
        "published_rating_shards": shard_count,
        "requested_pairs": len(pairs),
        "verified_pairs": len(valid),
        "distinct_verified_originals": len({notes[a][0] for a, _ in valid}),
        "through_release_across_pairs": sum_pair_counts(rows),
        "pairs": rows,
        "limits": "Descriptive counts on the supplied same-post pairs. A person or Note can occur in several pairs. "
        "Each release retains published ballots, including edits and omitting deletions. Fixed-age counts "
        "use the timestamp of the retained ballot. Unobserved votes leave exposure unknown. Shared "
        "readers are self-selected. These counts alone cannot determine the effect of wording on CRH.",
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--snapshot", type=date.fromisoformat, required=True)
    cli.add_argument("--archive-root", type=Path, default=Path(".run/x-public-data"))
    cli.add_argument("--published-rating-shards", type=int, required=True)
    cli.add_argument(
        "--pair",
        nargs=2,
        action="append",
        required=True,
        metavar=("LEFT_NOTE", "RIGHT_NOTE"),
    )
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    report = study(
        args.archive_root, args.snapshot, args.pair, args.published_rating_shards
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", dir=args.output.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(report, stream, indent=2)
            stream.write("\n")
            stream.close()
            temporary.replace(args.output)
        finally:
            temporary.unlink(missing_ok=True)
