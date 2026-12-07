"""Interpret X's published threshold timestamps separately from its final Note statuses."""

import csv
import math
from datetime import UTC, datetime

from quality import rating_label

THRESHOLD = "timestampMillisAbovePcrhThreshold"


def threshold_record(raw, created):
    if raw is None:
        return "field_unavailable", None
    if raw == "":
        return "no_recorded_crossing", None
    try:
        value = int(raw)
    except (ValueError, TypeError):
        return "invalid_timestamp", None
    if value == -1:
        return "cleared", None
    stamp = abs(value)
    if not stamp or not created <= stamp < 253402300800000:
        return "invalid_timestamp", None
    return ("above_at_snapshot" if value > 0 else "previously_above"), stamp


def utc_string(stamp):
    return datetime.fromtimestamp(stamp / 1000, UTC).isoformat(timespec="milliseconds")


def read_status(row):
    created = int(row["createdAtMillis"])
    state, crossed = threshold_record(row.get(THRESHOLD), created)
    first = rating_label(row["firstNonNMRStatus"])
    raw = row["timestampMillisOfFirstNonNMRStatus"]
    first_at = int(raw) if raw.isdigit() else None
    known = first in ("CRH", "CRNH")
    current = rating_label(row["currentStatus"])
    never = not row["firstNonNMRStatus"] and not raw and current == "NMR"
    ever = None
    if known or current in ("CRH", "CRNH"):
        ever = True
    elif never:
        ever = False
    return {
        "current_status": current,
        "ever_non_nmr": ever,
        "first_non_nmr": first if known else None,
        "first_non_nmr_at_utc": utc_string(first_at)
        if known and first_at is not None and created <= first_at < 253402300800000
        else None,
        "pcrh_threshold": state,
        "first_pcrh_crossing_utc": utc_string(crossed) if crossed is not None else None,
    }


def reconstructed_scores(path, note_ids):
    """Read model-specific values from the dated open-source scorer's local TSV."""
    result = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.DictReader(stream, delimiter="\t", quoting=csv.QUOTE_NONE)
        fields = rows.fieldnames or []
        suffix = "NoteFactor1"
        models = {
            key.removesuffix(suffix): key
            for key in fields
            if key.endswith(suffix)
            and key.removesuffix(suffix) + "NoteIntercept" in fields
        }
        if "noteId" not in fields or not models or len(fields) != len(set(fields)):
            raise ValueError(
                "Expected headed scorer output with paired Note factor and intercept columns"
            )
        for row in rows:
            nid = row["noteId"]
            if nid not in note_ids:
                continue
            if nid in result:
                raise ValueError("Duplicate score row for requested Note ID")
            scores = {}
            for model, factor in models.items():
                values = {}
                for label, key in (
                    ("factor", factor),
                    ("intercept", model + "NoteIntercept"),
                ):
                    raw = row[key]
                    if raw is None:
                        raise ValueError("Incomplete scoring output row")
                    if raw.strip().lower() in ("", "nan", "na", "<na>"):
                        continue
                    value = float(raw)
                    if not math.isfinite(value):
                        raise ValueError("Nonfinite reconstructed score")
                    values[label] = value
                if values:
                    scores[model] = values
            result[nid] = scores
    return result
