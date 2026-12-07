"""Compare early reader reasons with subsequent Helpful status in an ordered X ratings sample."""

import argparse
import csv
import io
import json
import struct
import zlib
from collections import Counter
from datetime import UTC, date, datetime
from hashlib import file_digest
from itertools import groupby
from pathlib import Path

from public_length_pairs import extract
from quality import rating_label
from rating_lag import enrolled_writers, statuses, tables

HOUR = 3_600_000


def first_votes(prefix, *, rating_times=None):
    """Read complete interior note groups in a prefix of a deflated, ordered ratings shard."""
    data = prefix.read_bytes()
    signature, _, flags, method, _, _, _, _, _, name_len, extra_len = (
        struct.unpack_from("<4s5H3I2H", data)
    )
    if signature != b"PK\x03\x04" or method != 8 or flags & 1:
        raise ValueError(
            "Expected a ZIP prefix beginning with an unencrypted deflated TSV"
        )
    raw = zlib.decompressobj(-15).decompress(data[30 + name_len + extra_len :])
    text = raw[: raw.rindex(b"\n") + 1].decode("utf-8-sig")
    rows = csv.DictReader(io.StringIO(text), delimiter="\t", quoting=csv.QUOTE_NONE)
    votes = {}
    previous = None
    rows_read = 0
    for note_id, group in groupby(rows, key=lambda r: int(r["noteId"])):
        if previous is not None and note_id <= previous:
            raise ValueError(
                "Unordered note IDs prevent identifying complete interior groups"
            )
        earliest = None
        raters = {}
        for row in group:
            rows_read += 1
            at = int(row["createdAtMillis"])
            if rating_times is not None:
                rater = row["raterParticipantId"]
                raters[rater] = min(at, raters.get(rater, at))
            if earliest is None or at < earliest[0]:
                tags = [
                    k
                    for k, v in row.items()
                    if k
                    and k.startswith(("notHelpful", "helpful"))
                    and k not in {"notHelpful", "helpful", "helpfulnessLevel"}
                    and v == "1"
                ]
                earliest = at, row["helpfulnessLevel"], tags
            elif at == earliest[0]:
                earliest = at, "ambiguous", []
        if previous is not None:
            votes[str(note_id)] = earliest
            if rating_times is not None:
                rating_times[str(note_id)] = (
                    tuple(raters.values()) if all(raters) else None
                )
        previous = note_id
    votes.pop(str(previous), None)
    if rating_times is not None:
        rating_times.pop(str(previous), None)
    return votes, rows_read


def record_eight_hour_outcome(group, times, created, status_at, good, summary):
    if status_at is not None and status_at <= created + 8 * HOUR:
        group["already_decisive_by_8h"] += 1
        return
    if times is None or any(at < created for at in times):
        group["missing_or_invalid_ratings"] += 1
        return
    count = sum(at <= created + 8 * HOUR for at in times)
    band = "0" if count == 0 else "1_to_4" if count < 5 else "5_plus"
    prose_length, urls = extract(summary or "")
    if not urls and not prose_length:
        citations = "unknown"
    else:
        citations = str(len(urls)) if len(urls) < 2 else "2_plus"
    group["eligible_notes"] += 1
    cell = group["by_eight_hour_raters"].setdefault(band, {})
    for key in ("all", citations):
        cell.setdefault(key, Counter()).update(notes=1, first_crh_by_72h=good)


def summarize(
    votes, notes, history, api_writers, snapshot, cutoff, *, rating_times=None
):
    eligible = {
        row["noteId"]: row.get("summary")
        for row in notes
        if row["noteId"] in votes
        and row["noteAuthorParticipantId"] in api_writers
        and row["classification"] == "MISINFORMED_OR_POTENTIALLY_MISLEADING"
    }
    followup = (
        datetime.combine(snapshot, datetime.min.time(), UTC).timestamp() * 1000
        - 120 * HOUR
    )
    cohorts = {
        k: {"counts": Counter(), "first_vote": {}, "reasons": {}}
        for k in ("earlier", "later")
    }
    exposure = {
        period: {
            "eligible_notes": 0,
            "already_decisive_by_8h": 0,
            "missing_or_invalid_ratings": 0,
            "by_eight_hour_raters": {},
        }
        for period in cohorts
    }
    matched = set()
    for row in history:
        note_id = row["noteId"]
        if note_id not in eligible or note_id in matched:
            continue
        matched.add(note_id)
        created = int(row["createdAtMillis"])
        if created > followup:
            continue
        day = datetime.fromtimestamp(created / 1000, UTC).date()
        period = "earlier" if day < cutoff else "later"
        cohort = cohorts[period]
        counts = cohort["counts"]
        counts["mature_rated_notes"] += 1
        first_status = rating_label(row["firstNonNMRStatus"])
        stamp = row["timestampMillisOfFirstNonNMRStatus"]
        status_at = int(stamp) if stamp else None
        if (
            (row["firstNonNMRStatus"] and first_status is None)
            or (first_status in {"CRH", "CRNH"} and status_at is None)
            or (status_at is not None and status_at < created)
        ):
            counts["invalid_status_time"] += 1
            continue
        good = int(
            first_status == "CRH"
            and status_at is not None
            and status_at <= created + 72 * HOUR
        )
        if rating_times is not None:
            record_eight_hour_outcome(
                exposure[period],
                rating_times.get(note_id),
                created,
                status_at,
                good,
                eligible[note_id],
            )
        vote_at, level, tags = votes[note_id]
        if not 0 <= vote_at - created < 6 * HOUR:
            counts["first_vote_outside_6h"] += 1
            continue
        if status_at is not None and vote_at >= status_at:
            counts["first_vote_after_status_or_tied"] += 1
            continue
        if level not in {"HELPFUL", "NOT_HELPFUL", "SOMEWHAT_HELPFUL"}:
            counts["unknown_or_tied_first_vote"] += 1
            continue
        counts["included_first_votes"] += 1
        cohort["first_vote"].setdefault(level, Counter()).update(
            notes=1, first_crh_by_72h=good
        )
        for tag in tags:
            cohort["reasons"].setdefault(level, {}).setdefault(tag, Counter()).update(
                notes=1, first_crh_by_72h=good
            )
    report = {
        "rated_notes_with_complete_interior_groups": len(votes),
        "eligible_api_writer_notes": len(eligible),
        "eligible_with_status_history": len(matched),
        "split_at_utc": cutoff.isoformat(),
        "cohorts": cohorts,
        "population": "Rated misleading-note proposals by authors marked apiEarnedIn in the snapshot. First available vote before six hours and before the first decisive status. Slice boundaries excluded.",
        "endpoint": "First non-NMR status is CRH by 72 hours after note creation.",
        "limits": "Consecutive rated notes in one shard slice. An individual vote can mark multiple reasons and can itself contribute to status. Reason frequencies use the number of first votes at that helpfulness level. Comparisons are descriptive.",
    }

    if rating_times is not None:
        report["ratings_at_eight_hours"] = {
            "cohorts": exposure,
            "population": "Mature API-writer notes in interior groups of this rated-note slice, still without a first decisive status at eight hours. Each rater is counted once using the earliest recorded timestamp.",
            "endpoint": "First decisive status is CRH after eight hours and by 72 hours. Cells contain notes and successes, overall and by distinct cited URL count.",
            "limits": "All included notes eventually received a rating in this snapshot. Zero at eight hours means no rating yet observed for that note by that age. Visibility and subject matter can affect both votes and status. Vote counts measure participation and do not estimate Note Factor.",
        }
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ratings-prefix", required=True, type=Path)
    parser.add_argument("--ratings-shard", required=True, type=int)
    parser.add_argument("--notes", type=Path, nargs="+", required=True)
    parser.add_argument("--status", type=Path, nargs="+", required=True)
    parser.add_argument("--enrollment", type=Path, nargs="+", required=True)
    parser.add_argument("--snapshot", type=date.fromisoformat, required=True)
    parser.add_argument("--split", type=date.fromisoformat, required=True)
    args = parser.parse_args()
    rating_times = {}
    votes, rows = first_votes(args.ratings_prefix, rating_times=rating_times)
    report = summarize(
        votes,
        tables(
            args.notes,
            {"noteId", "noteAuthorParticipantId", "classification", "summary"},
        ),
        statuses(args.status),
        enrolled_writers(args.enrollment),
        args.snapshot,
        args.split,
        rating_times=rating_times,
    )
    with args.ratings_prefix.open("rb") as source:
        digest = file_digest(source, "sha256").hexdigest()
    report.update(
        snapshot_date=args.snapshot.isoformat(),
        rating_rows_read=rows,
        ratings_prefix_bytes=args.ratings_prefix.stat().st_size,
        prefix_sha256=digest,
        ratings_archive=f"https://ton.twimg.com/birdwatch-public-data/{args.snapshot:%Y/%m/%d}/noteRatings/ratings-{args.ratings_shard:05}.zip",
    )
    print(json.dumps(report, indent=2))
