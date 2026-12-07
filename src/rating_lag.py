"""Measure the delay to first non-NMR Helpful in dated X public status-history archives."""

import argparse
import csv
import json
from collections import Counter
from datetime import UTC, date, datetime, timedelta
from io import TextIOWrapper
from pathlib import Path
from statistics import median
from zipfile import ZipFile

from public_status_archive import THRESHOLD, threshold_record
from quality import rating_label

PENDING_AGES = (4, 8, 12, 24, 48)
OBSERVED_AGES = sorted({*PENDING_AGES, 72, 84, 168, 336})


def tables(archives, required):
    for path in archives:
        with ZipFile(path) as archive:
            entries = [n for n in archive.namelist() if n.endswith(".tsv")]
            if len(entries) != 1:
                raise ValueError(f"Expected a single TSV in {path.name}")
            with (
                archive.open(entries[0]) as stream,
                TextIOWrapper(stream, encoding="utf-8-sig") as text,
            ):
                rows = csv.DictReader(text, delimiter="\t")
                if not required.issubset(rows.fieldnames or []):
                    raise ValueError(f"Missing required columns in {path.name}")
                yield from rows


def statuses(archives, require_author=False):
    required = {
        "noteId",
        "createdAtMillis",
        "currentStatus",
        "firstNonNMRStatus",
        "timestampMillisOfFirstNonNMRStatus",
    }
    if require_author:
        required.add("noteAuthorParticipantId")
    return tables(archives, required)


def enrolled_writers(archives):
    return {
        row["participantId"]
        for row in tables(archives, {"participantId", "enrollmentState"})
        if row["participantId"] and row["enrollmentState"] == "apiEarnedIn"
    }


def threshold_landmarks(week, lags, row, created, first, first_delay, current):
    """Use only retained crossing times and histories still undecided at each landmark."""
    if THRESHOLD not in row:
        return
    state, crossed = threshold_record(row[THRESHOLD], created)
    week["threshold_field_present"] += 1
    if first_delay is None and (
        row["firstNonNMRStatus"]
        or row["timestampMillisOfFirstNonNMRStatus"]
        or current != "NMR"
    ):
        return
    hour = 3_600_000
    delay = crossed - created if crossed is not None else None
    if (
        first == "CRH"
        and first_delay is not None
        and delay is not None
        and delay <= min(24 * hour, first_delay)
        and first_delay <= 72 * hour
    ):
        lags.append((first_delay - delay) / 60_000)
    for age in (8, 24):
        if first_delay is not None and first_delay <= age * hour:
            continue
        if delay is not None and delay <= age * hour:
            signal = "recorded_crossing_by_landmark"
        elif delay is not None or state == "no_recorded_crossing":
            signal = "no_recorded_crossing_by_landmark"
        else:
            signal = "crossing_time_unknown"
        key = ("threshold", age, signal)
        week[key, "notes"] += 1
        if first_delay is not None and first_delay <= 72 * hour:
            week[key, first] += 1


def observations(rows, snapshot, api_writers=None):
    # The public export omits the latest 48 hours. Keep at least 14 additional
    # days of follow-up for every note, including the last note in the cohort.
    cutoff = snapshot - timedelta(days=16)
    end = cutoff - timedelta(days=cutoff.weekday())
    start = end - timedelta(weeks=4)
    start_ms = int(datetime.combine(start, datetime.min.time(), UTC).timestamp()) * 1000
    hour_ms = 3_600_000
    week_ms = 7 * 24 * hour_ms
    end_ms = start_ms + 4 * week_ms
    weeks = [Counter() for _ in range(4)]
    lag_minutes = [[] for _ in weeks]
    seen = set()
    cohort_authors = set()
    for row in rows:
        created = int(row["createdAtMillis"])
        if not start_ms <= created < end_ms or row["noteId"] in seen:
            continue
        if api_writers is not None:
            author = row["noteAuthorParticipantId"]
            if author not in api_writers:
                continue
            cohort_authors.add(author)
        seen.add(row["noteId"])
        index = (created - start_ms) // week_ms
        week = weeks[index]
        week["notes"] += 1
        current = rating_label(row["currentStatus"])
        week["current_crh"] += current == "CRH"
        first = rating_label(row["firstNonNMRStatus"])
        stamp = row["timestampMillisOfFirstNonNMRStatus"]
        try:
            delay = int(stamp) - created
        except (TypeError, ValueError):
            delay = -1
        threshold_landmarks(
            week,
            lag_minutes[index],
            row,
            created,
            first,
            delay if first in ("CRH", "CRNH") and delay >= 0 else None,
            current,
        )
        if first not in ("CRH", "CRNH"):
            if row["firstNonNMRStatus"] or stamp or current != "NMR":
                week["unusable_first_status_history"] += 1
            continue
        week["first_non_nmr_crh"] += first == "CRH"
        if delay < 0:
            week["missing_first_crh_time"] += first == "CRH"
            week["unusable_first_status_history"] += 1
            continue
        for hours in OBSERVED_AGES:
            week[first, hours] += delay <= hours * hour_ms

    def result(counts, minutes):
        report = {
            key: counts[key]
            for key in (
                "notes",
                "current_crh",
                "first_non_nmr_crh",
                "missing_first_crh_time",
            )
        }
        report["first_non_nmr_crh_by_hour"] = {
            str(h): counts["CRH", h] for h in (24, 72, 84, 168, 336)
        }
        denominator = counts["CRH", 336]
        report["share_of_14d_first_crh_seen_by_72h"] = (
            counts["CRH", 72] / denominator if denominator else None
        )
        report["unusable_first_status_history"] = counts[
            "unusable_first_status_history"
        ]
        usable = counts["notes"] - counts["unusable_first_status_history"]
        report["pending_at_age_hours"] = {
            str(h): {
                "awaiting_first_decisive_status": usable
                - counts["CRH", h]
                - counts["CRNH", h],
                "first_crh_by_72h": counts["CRH", 72] - counts["CRH", h],
                "first_crnh_by_72h": counts["CRNH", 72] - counts["CRNH", h],
            }
            for h in PENDING_AGES
        }
        if counts["threshold_field_present"]:
            report["pcrh_threshold"] = {
                "notes_with_archive_field": counts["threshold_field_present"],
                "pending_at_age_hours": {
                    str(age): {
                        signal: {
                            "notes": counts[("threshold", age, signal), "notes"],
                            "first_crh_by_72h": counts[
                                ("threshold", age, signal), "CRH"
                            ],
                            "first_crnh_by_72h": counts[
                                ("threshold", age, signal), "CRNH"
                            ],
                        }
                        for signal in (
                            "recorded_crossing_by_landmark",
                            "no_recorded_crossing_by_landmark",
                            "crossing_time_unknown",
                        )
                    }
                    for age in (8, 24)
                },
                "crossed_by_24h_then_first_crh_by_72h": {
                    "notes": len(minutes),
                    "median_minutes_from_crossing": median(minutes)
                    if minutes
                    else None,
                },
            }
        return report

    report = {
        "snapshot_date": snapshot.isoformat(),
        "cohort_start_utc": start.isoformat(),
        "cohort_end_exclusive_utc": end.isoformat(),
        "endpoint": "First non-NMR status at the indicated note age. Pending cohorts have usable history and no recorded first CRH or CRNH by that age. Follow-up counts first CRH and first CRNH through 72 hours, regardless of subsequent changes.",
        "population": "Public X status-history notes, all writers together.",
        "overall": result(
            sum(weeks, Counter()), [v for week in lag_minutes for v in week]
        ),
        "weeks": [
            dict(
                start_utc=(start + timedelta(weeks=i)).isoformat(),
                **result(w, lag_minutes[i]),
            )
            for i, w in enumerate(weeks)
        ],
    }
    if "pcrh_threshold" in report["overall"]:
        report["threshold_scope"] = (
            "Retrospective first threshold crossing among Notes still awaiting first non-NMR at each landmark. "
            "A negative retained timestamp supplies the original crossing time. Cleared or invalid times remain unknown. "
            "Clearing can depend on later locking. Rates conditional on a retained time need not transfer to live Notes. "
            "The lag median includes only recorded crossings by 24 hours followed by first non-NMR CRH by 72 hours."
        )
    if api_writers is not None:
        report.update(
            population="Notes by accounts marked apiEarnedIn in the dated enrollment snapshot. Membership is measured at snapshot time.",
            enrolled_accounts=len(api_writers),
            cohort_authors=len(cohort_authors),
        )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=date.fromisoformat, required=True)
    parser.add_argument(
        "--enrollment",
        type=Path,
        action="append",
        help="Restrict authors to apiEarnedIn accounts in same-date enrollment archives; repeat for each shard.",
    )
    parser.add_argument("archives", type=Path, nargs="+")
    args = parser.parse_args()
    writers = enrolled_writers(args.enrollment) if args.enrollment else None
    rows = statuses(args.archives, require_author=writers is not None)
    print(json.dumps(observations(rows, args.snapshot, writers), indent=2))
