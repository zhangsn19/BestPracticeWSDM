"""Measure first decisive statuses in the next four hours on comparable archived API Notes."""

import argparse
import json
from collections import Counter
from datetime import UTC, date, datetime, timedelta
from math import ceil
from pathlib import Path
from tempfile import NamedTemporaryFile

from public_length_pairs import extract, post_age_ms
from quality import rating_label, snowflake_timestamp
from rating_lag import enrolled_writers, statuses, tables
from source_history import HOUR

FOLLOW_HOURS = 168
FIELDS = {
    "noteId",
    "tweetId",
    "noteAuthorParticipantId",
    "createdAtMillis",
    "classification",
    "summary",
}


def post_age_band(age):
    if 0 <= age < HOUR:
        return "under_1h"
    if HOUR <= age < 4 * HOUR:
        return "1_to_under_4h"
    if 4 * HOUR <= age < 8 * HOUR:
        return "4_to_under_8h"
    return None


def link_band(count):
    return "one_url" if count == 1 else "multiple_urls"


def first_transition(row, created):
    status = rating_label(row["firstNonNMRStatus"])
    at = row["timestampMillisOfFirstNonNMRStatus"]
    if status in ("CRH", "CRNH") and at.isdecimal() and int(at) >= created:
        return status, min(FOLLOW_HOURS + 1, ceil((int(at) - created) / HOUR))
    if (
        not row["firstNonNMRStatus"]
        and not at
        and rating_label(row["currentStatus"]) == "NMR"
    ):
        return "no_recorded_transition", None
    return "unknown", None


def archived_transitions(history, creation_times):
    transitions = {}
    for r in history:
        nid = r["noteId"]
        if nid in creation_times:
            created = creation_times[nid]
            value = (
                first_transition(r, created)
                if int(r["createdAtMillis"]) == created
                else ("unknown", None)
            )
            if nid in transitions and transitions[nid] != value:
                value = "unknown", None
            transitions[nid] = value
    return transitions


def build(snapshot, notes, history, writers):
    # Four complete Monday-to-Monday weeks with seven days of follow-up plus the 48h release lag.
    latest = snapshot - timedelta(days=10)
    end = latest - timedelta(days=latest.weekday())
    start = end - timedelta(weeks=4)
    start_ms = int(datetime.combine(start, datetime.min.time(), UTC).timestamp()) * 1000
    end_ms = start_ms + 28 * 24 * HOUR
    selected = {}
    for r in notes:
        at = int(r["createdAtMillis"])
        if (
            not start_ms <= at < end_ms
            or r["noteAuthorParticipantId"] not in writers
            or r["classification"] != "MISINFORMED_OR_POTENTIALLY_MISLEADING"
            or not r["tweetId"].isascii()
            or not r["tweetId"].isdecimal()
        ):
            continue
        band = post_age_band(post_age_ms(r["tweetId"], at))
        if band is None:
            continue
        length, urls = extract(r["summary"])
        if length and urls:
            case = (at, band, link_band(len(urls)), (at - start_ms) // (7 * 24 * HOUR))
            nid = r["noteId"]
            if nid in selected and selected[nid] != case:
                raise ValueError("Conflicting note rows")
            selected[nid] = case
    transitions = archived_transitions(
        history, {nid: case[0] for nid, case in selected.items()}
    )
    groups = {}
    for nid, (_, band, urls, week) in selected.items():
        key = f"{week}/{band}/{urls}"
        group = groups.setdefault(
            key,
            {
                "notes": 0,
                "unknown": 0,
                "first_by_hour": {"CRH": Counter(), "CRNH": Counter()},
            },
        )
        group["notes"] += 1
        outcome, hour = transitions.get(nid, ("unknown", None))
        if outcome == "unknown":
            group["unknown"] += 1
        elif hour is not None:
            group["first_by_hour"][outcome][str(hour)] += 1
    return {
        "schema": 1,
        "snapshot_date": snapshot.isoformat(),
        "starts_utc": start.isoformat(),
        "ends_exclusive_utc": end.isoformat(),
        "enrolled_writers": len(writers),
        "selected_notes": len(selected),
        "groups": groups,
        "method": "Four complete weeks of archived potentially misleading Notes from accounts marked apiEarnedIn at the release, with citations and an original post less than eight hours old at writing. Match post age at writing and one versus multiple distinct URLs. Compare the first archived CRH or CRNH at whole-hour landmarks. Missing or inconsistent histories are unknown. Multiple Notes may share a post or writer.",
    }


def counts_at(groups, hour):
    total = unknown = crossed = crh = crnh = by72 = 0
    for group in groups:
        total += group["notes"]
        unknown += group["unknown"]
        for label, durations in group["first_by_hour"].items():
            for value, n in durations.items():
                h = int(value)
                if h <= hour:
                    crossed += n
                elif h <= hour + 4:
                    if label == "CRH":
                        crh += n
                    else:
                        crnh += n
                if label == "CRH" and hour < h <= 72:
                    by72 += n
    return {
        "notes": total,
        "history_unknown": unknown,
        "pending_at_landmark": total - unknown - crossed,
        "first_crh_next_4h": crh,
        "first_crnh_next_4h": crnh,
        "first_crh_by_72h": by72 if hour < 72 else None,
    }


def add_reference(report, reference):
    if reference.get("schema") != 1:
        raise ValueError("Unsupported rating landmark reference")
    checked = datetime.fromisoformat(report["checked_at"])
    previous = report.get("writer_status_history", {}).get("histories_with_non_nmr", {})
    end = date.fromisoformat(reference["ends_exclusive_utc"])
    for row in report["notes"]:
        pid, urls = row.get("post_id"), row.get("cited_urls")
        created = datetime.fromisoformat(row["created_utc"])
        hour = int((checked - created).total_seconds() // 3600)
        if (
            row["status"] != "NMR"
            or row["note_id"] in previous
            or not urls
            or not pid
            or not pid.isascii()
            or not pid.isdecimal()
            or created.date() < end
            or not 0 <= hour <= FOLLOW_HOURS - 4
        ):
            continue
        age = post_age_ms(pid, round(created.timestamp() * 1000))
        band = post_age_band(age)
        if band is None:
            continue
        links = link_band(len(urls))
        weeks = [reference["groups"].get(f"{i}/{band}/{links}") for i in range(4)]
        row["historical_landmark"] = {
            "note_age_hours_floor": hour,
            "post_age_at_writing": band,
            "source_count": links,
            "all_weeks": counts_at([w for w in weeks if w], hour),
            "weekly": [counts_at([w] if w else [], hour) for w in weeks],
        }
    report["historical_reference"] = {
        k: reference[k]
        for k in ("snapshot_date", "starts_utc", "ends_exclusive_utc", "method")
    }
    report["historical_reference"]["scope"] = (
        "Historical Notes still awaiting their first decisive status at the last whole hour. The live API supplies current status; polling can miss earlier changes. The four-hour window starts at the historical landmark. Counts describe the reference cohort."
    )


def note_timing(nid):
    created = datetime.fromtimestamp(snowflake_timestamp(nid), UTC)
    publish = created + timedelta(hours=48)
    return {
        "created_utc": created.isoformat(timespec="milliseconds"),
        "archive_earliest_utc": {
            "note": publish.isoformat(timespec="milliseconds"),
            "ratings_through_first_8h": (publish + timedelta(hours=8)).isoformat(
                timespec="milliseconds"
            ),
            "ratings_through_first_24h": (publish + timedelta(hours=24)).isoformat(
                timespec="milliseconds"
            ),
            "ratings_through_first_72h": (publish + timedelta(hours=72)).isoformat(
                timespec="milliseconds"
            ),
        },
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--snapshot", type=date.fromisoformat, required=True)
    for name in ("notes", "status", "enrollment"):
        cli.add_argument("--" + name, type=Path, nargs="+", required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    ref = build(
        args.snapshot,
        tables(args.notes, FIELDS),
        statuses(args.status),
        enrolled_writers(args.enrollment),
    )
    with NamedTemporaryFile(mode="w", dir=args.output.parent, delete=False) as tmp:
        temporary = Path(tmp.name)
        try:
            json.dump(ref, tmp, indent=2)
            tmp.write("\n")
            tmp.close()
            temporary.replace(args.output)
        finally:
            temporary.unlink(missing_ok=True)
