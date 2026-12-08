"""Revisit frozen research choices at 72 hours, seven days and the dated X release."""

import argparse
import json
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path

from public_quote_priority import quote_choices, score
from public_reader_context import contrast
from quality import rating_label
from rating_lag import tables
from source_history import HOUR
from validate_slot_priority import ranked_choices

FIELDS = (
    "noteId",
    "createdAtMillis",
    "currentStatus",
    "timestampMillisOfCurrentStatus",
    "firstNonNMRStatus",
    "timestampMillisOfFirstNonNMRStatus",
    "timestampMillisOfMostRecentStatusChange",
)
ENDPOINTS = ("first_crh_by_72h", "status_at_72h", "status_at_168h", "release_status")


def read_release(directory, day, cohort):
    paths = sorted(
        (directory / day.strftime("%Y/%m/%d") / "noteStatusHistory").glob(
            "noteStatusHistory-*.zip"
        )
    )
    if not paths:
        raise ValueError(f"No status history archives for {day}")
    notes = {r["note"]: r["at"] for r in cohort}
    records = {}
    for row in tables(paths, set(FIELDS)):
        nid = row["noteId"]
        if nid not in notes:
            continue
        record = {k: row[k] for k in FIELDS}
        if (
            record["createdAtMillis"] != str(notes[nid])
            or nid in records
            and record != records[nid]
        ):
            record = None
        records[nid] = record
    return records


def millis(value):
    return int(value) if value and value.isascii() and value.isdecimal() else None


def state_at(row, target, horizon):
    if row is None or target > horizon:
        return None
    created = int(row["createdAtMillis"])
    current = rating_label(row["currentStatus"])
    rescored = millis(row["timestampMillisOfCurrentStatus"])
    if not current or target < created or rescored is None or rescored < created:
        return None
    first = rating_label(row["firstNonNMRStatus"])
    first_at = millis(row["timestampMillisOfFirstNonNMRStatus"])
    changed = millis(row["timestampMillisOfMostRecentStatusChange"])
    if changed is not None and not created <= changed <= rescored:
        return None
    if not row["firstNonNMRStatus"] and not row["timestampMillisOfFirstNonNMRStatus"]:
        return "NMR" if current == "NMR" else None
    if (
        first not in ("CRH", "CRNH")
        or first_at is None
        or not created <= first_at <= rescored
    ):
        return None
    if changed is not None and (
        changed < first_at or (changed == first_at and current != first)
    ):
        return None
    if target < first_at:
        return "NMR"
    if target == first_at:
        return first
    if target >= rescored or changed is not None and target >= changed:
        return current
    return None


def assessments(rows, records, horizon):
    values = {}
    for r in rows:
        row = records.get(r["note"])
        observed = rating_label(row["currentStatus"]) if row else None
        labels = {"first_crh_by_72h": r["crh"], "release_status": observed}
        for hours in (72, 168):
            labels[f"status_at_{hours}h"] = state_at(
                row, r["at"] + hours * HOUR, horizon
            )
        values[r["post"]] = labels
    return values


def is_helpful(value):
    if value is None or type(value) is bool:
        return value
    return value == "CRH"


def group_report(rows, values, select, control, treatment):
    order = sorted(rows, key=lambda r: int(r["post"]))
    comparisons = {name: Counter() for name in ENDPOINTS}
    common = {name: Counter() for name in ENDPOINTS}
    selected_changes = defaultdict(Counter)
    switch_followup = defaultdict(Counter)
    early_late = {k: Counter() for k in ("first_crh_by_72h", "release_status")}
    n_early_late = 0
    n_common = 0
    for a, b in zip(order[::2], order[1::2]):
        picks = select(a, b)
        policies = {name: values[r["post"]] for name, r in picks.items()}
        baseline, ranked = picks[control], picks[treatment]
        known = all(p[e] is not None for p in policies.values() for e in ENDPOINTS)
        n_common += int(known)
        if all(p[e] is not None for p in policies.values() for e in early_late):
            n_early_late += 1
            for e, counts in early_late.items():
                counts.update(
                    {name: int(is_helpful(p[e])) for name, p in policies.items()}
                )
        for endpoint in ENDPOINTS:
            base, rank = (
                is_helpful(policies[name][endpoint]) for name in (control, treatment)
            )
            contrast(comparisons[endpoint], base, rank, same=ranked is baseline)
            if known:
                common[endpoint].update(
                    {name: int(is_helpful(p[endpoint])) for name, p in policies.items()}
                )
        for name, p in policies.items():
            if p["first_crh_by_72h"] is True:
                selected_changes[name][p["release_status"] or "unknown"] += 1
        if (
            ranked is not baseline
            and baseline["crh"] is not None
            and ranked["crh"] is not None
            and baseline["crh"] != ranked["crh"]
        ):
            group = "early_treatment_gain" if ranked["crh"] else "early_treatment_loss"
            later = [policies[name]["release_status"] for name in (control, treatment)]
            if None in later:
                label = "unknown"
            else:
                flags = tuple(v == "CRH" for v in later)
                label = {
                    (False, False): "neither",
                    (True, True): "both",
                    (True, False): "control_only",
                    (False, True): "treatment_only",
                }[flags]
            switch_followup[group][label] += 1
    return {
        "posts": len(rows),
        "pairs": len(order) // 2,
        "unpaired": len(order) % 2,
        "treatment_vs_control": comparisons,
        "same_pairs_early_and_release": n_early_late,
        "crh_on_early_and_release_pairs": early_late,
        "same_pairs_all_endpoints": n_common,
        "crh_on_same_pairs": common,
        "release_status_of_early_crh": selected_changes,
        "release_outcomes_on_early_discordances": switch_followup,
    }


def earlier_receipt_check(earlier, later, horizon):
    counts = Counter()
    for nid, r in earlier.items():
        if not r:
            continue
        current = rating_label(r["currentStatus"])
        at = millis(r["timestampMillisOfCurrentStatus"])
        got = state_at(later.get(nid), at, horizon) if at is not None else None
        if got is None or current is None:
            counts["unknown"] += 1
        else:
            counts["matched" if got == current else "mismatch"] += 1
    return counts


def run(plan, rows, select, control, treatment, root, days):
    if len({r["post"] for r in rows}) != len(rows) or len(
        {r["note"] for r in rows}
    ) != len(rows):
        raise ValueError("Expected unique posts and Notes in the frozen cohort")
    result = {}
    previous = None
    for day in sorted(set(days)):
        if day < date.fromisoformat(plan["snapshot"]):
            raise ValueError("Follow-up release predates the frozen cohort")
        horizon = (
            int(datetime.combine(day - timedelta(days=2), time.min, UTC).timestamp())
            * 1000
        )
        records = read_release(root, day, rows)
        values = assessments(rows, records, horizon)
        groups = {
            period: group_report(
                [r for r in rows if (r["at"] >= plan["middle"]) == (period == "later")],
                values,
                select,
                control,
                treatment,
            )
            for period in ("earlier", "later")
        }
        result[day.isoformat()] = {
            "unique_status_rows": len(records),
            "valid_identity_rows": sum(r is not None for r in records.values()),
            "groups": groups,
        }
        if previous is not None:
            result[day.isoformat()]["reconstruction_at_previous_score_time"] = (
                earlier_receipt_check(previous, records, horizon)
            )
        previous = records
    return {
        "cohort_snapshot": plan["snapshot"],
        "offset": plan["offset"],
        "control": control,
        "treatment": treatment,
        "posts": len(rows),
        "releases": result,
        "method": "Preserve original post pairs and scores. Compare the frozen treatment and control at each endpoint, and all available policies on the identical pairs known at every endpoint. For age landmarks use records only through 00:00 UTC two days before each release. Before the first decisive change the Note is NMR. After the last change its status equals the published value. Omitted intermediate transitions can leave the status unknown.",
        "limits": "Other API writers had already written a sourced Note. First CRH refers to the first decisive status being CRH by 72 hours. Release status is a later point observation with different Note ages. Two observations of CRH do not prove continuous CRH. Seven days after each Note differs from the contest-wide stabilization week.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    strategy = parser.add_mutually_exclusive_group(required=True)
    strategy.add_argument("--fit", type=Path, help="Frozen claim-type slot fit.")
    strategy.add_argument(
        "--quote-cache",
        type=Path,
        help="Existing cached quote judgments; the cohort must include Note IDs.",
    )
    parser.add_argument("--model", help="Model used to create the quote grades.")
    for key in ("cohort", "archive-root", "output"):
        parser.add_argument("--" + key, required=True, type=Path)
    parser.add_argument(
        "--release", required=True, action="append", type=date.fromisoformat
    )
    args = parser.parse_args()
    plan = json.loads(args.cohort.read_text())
    if args.fit:
        fit = json.loads(args.fit.read_text())
        if plan["fit"] != fit["reader_fit"]:
            parser.error("Reader weights differ from the cohort")
        rows = plan["rows"]

        def select(a, b):
            reader, slot = ranked_choices(a, b, a["tag"], b["tag"], fit["scores"])
            return {"fifo": a, "reader": reader, "two_stage": slot}

        report = run(
            plan, rows, select, "fifo", "reader", args.archive_root, args.release
        )
        report["fit"] = plan["fit"]
    else:
        if not args.model or not all(r.get("note") for r in plan["quotes"]):
            parser.error("Supply the model and a frozen quote cohort with Note IDs")
        rows = [dict(r, crh=r["label"]) for r in plan["quotes"]]
        with closing(
            sqlite3.connect(args.quote_cache.resolve().as_uri() + "?mode=ro", uri=True)
        ) as db:
            grades = score(
                {r["post"]: r["original"] for r in rows},
                args.model,
                db,
                cached_only=True,
            )
        if not any(v is not None for v in grades["original"].values()):
            parser.error("No saved grades for this cohort and model")
        report = run(
            plan,
            rows,
            lambda a, b: quote_choices(a, b, grades)[0],
            "original",
            "with_quote",
            args.archive_root,
            args.release,
        )
        report["model"] = args.model
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
