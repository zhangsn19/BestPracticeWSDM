"""Measure the delay to first non-NMR Helpful in dated X public status-history archives."""

import argparse
import csv
import json
from collections import Counter
from datetime import UTC, date, datetime, timedelta
from io import TextIOWrapper
from pathlib import Path
from zipfile import ZipFile

from quality import rating_label


def statuses(archives):
    for path in archives:
        with ZipFile(path) as archive:
            tables = [n for n in archive.namelist() if n.endswith(".tsv")]
            if len(tables) != 1:
                raise ValueError(f"Expected a single status table in {path.name}")
            with (
                archive.open(tables[0]) as stream,
                TextIOWrapper(stream, encoding="utf-8-sig") as text,
            ):
                rows = csv.DictReader(text, delimiter="\t")
                required = {
                    "noteId",
                    "createdAtMillis",
                    "currentStatus",
                    "firstNonNMRStatus",
                    "timestampMillisOfFirstNonNMRStatus",
                }
                if not required.issubset(rows.fieldnames or []):
                    raise ValueError(f"Missing status-history columns in {path.name}")
                yield from rows


def observations(rows, snapshot):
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
    seen = set()
    for row in rows:
        created = int(row["createdAtMillis"])
        if not start_ms <= created < end_ms or row["noteId"] in seen:
            continue
        seen.add(row["noteId"])
        week = weeks[(created - start_ms) // week_ms]
        week["notes"] += 1
        week["current_crh"] += rating_label(row["currentStatus"]) == "CRH"
        if rating_label(row["firstNonNMRStatus"]) != "CRH":
            continue
        week["first_non_nmr_crh"] += 1
        stamp = row["timestampMillisOfFirstNonNMRStatus"]
        delay = int(stamp) - created if stamp else -1
        if delay < 0:
            week["missing_first_crh_time"] += 1
            continue
        for hours in (24, 72, 84, 168, 336):
            week[f"within_{hours}h"] += delay <= hours * hour_ms

    def result(counts):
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
            str(h): counts[f"within_{h}h"] for h in (24, 72, 84, 168, 336)
        }
        denominator = counts["within_336h"]
        report["share_of_14d_first_crh_seen_by_72h"] = (
            counts["within_72h"] / denominator if denominator else None
        )
        return report

    return {
        "snapshot_date": snapshot.isoformat(),
        "cohort_start_utc": start.isoformat(),
        "cohort_end_exclusive_utc": end.isoformat(),
        "endpoint": "First non-NMR status is CRH within the indicated age. Later CRH following an initial CRNH is outside this endpoint.",
        "population": "Public X status-history notes, all writers together.",
        "overall": result(sum(weeks, Counter())),
        "weeks": [
            dict(start_utc=(start + timedelta(weeks=i)).isoformat(), **result(w))
            for i, w in enumerate(weeks)
        ],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=date.fromisoformat, required=True)
    parser.add_argument("archives", type=Path, nargs="+")
    args = parser.parse_args()
    print(json.dumps(observations(statuses(args.archives), args.snapshot), indent=2))
