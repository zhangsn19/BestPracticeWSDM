"""Look up the receipt-matched writer in the X release used by the organizer."""

from collections import Counter
from datetime import UTC, datetime

from public_rating_snapshot import ARCHIVE_ERRORS, fetch_archive, matching_rows
from quality import rating_label


def shards(root, day, table, fetch_missing):
    release = root / day.strftime("%Y/%m/%d")
    directory = release / table
    first = directory / f"{table}-00000.zip"
    if fetch_missing and not first.is_file():
        fetch_archive(release, day, first.relative_to(release).as_posix())
    return sorted(directory.glob(table + "-" + "[0-9]" * 5 + ".zip"))


def enrollment_record(root, day, writer, fetch_missing):
    result = {
        "release_date": day.isoformat(), "scanned_shards": [],
        "match": "no_cached_shards", "enrollment_state": None, "last_state_change_utc": None,
    }
    try:
        paths = shards(root, day, "userEnrollment", fetch_missing)
        if not paths:
            return result
        rows = []
        for path in paths:
            rows.extend(matching_rows(
                path, {writer}, ("enrollmentState",), optional=("timestampOfLastStateChange",),
                id_column="participantId",
            ))
            result["scanned_shards"].append(path.name)
    except ARCHIVE_ERRORS as exc:
        result.update(match="archive_error", error=type(exc).__name__)
        return result
    if len(rows) != 1:
        result["match"] = "ambiguous" if rows else "absent_from_scanned_shards"
        return result
    state, stamp = rows[0]
    result.update(match="matched", enrollment_state=state.decode("ascii") or None)
    if stamp and stamp.isdigit() and 0 < int(stamp) < 253402300800000:
        result["last_state_change_utc"] = datetime.fromtimestamp(int(stamp) / 1000, UTC).isoformat()
    return result


def reconcile(note_ids, root, day, *, board_day=None, fetch_missing=False):
    ids = set(note_ids)
    paths = shards(root, day, "noteStatusHistory", fetch_missing and bool(ids))
    result = {
        "identity_release_date": day.isoformat(), "authenticated_notes": len(ids),
        "status_shards": [p.name for p in paths], "matched_note_ids": [],
        "archive_statuses_on_matched_notes": {}, "writer_match": "no_cached_status_shards",
        "enrollment": None, "organizer_release_enrollment": None,
    }
    if not paths or not ids:
        if not ids:
            result["writer_match"] = "no_authenticated_notes"
        return result

    records = {}
    fields = ("noteId", "noteAuthorParticipantId", "currentStatus")
    for path in paths:
        for nid, writer, status in matching_rows(path, ids, fields):
            if nid in records:
                raise ValueError("Duplicate receipt-matched Note ID in status shards")
            records[nid] = (writer, status)
    result["matched_note_ids"] = sorted((nid.decode("ascii") for nid in records), key=int)
    result["archive_statuses_on_matched_notes"] = dict(Counter(
        rating_label(status.decode("ascii")) or "unknown" for _, status in records.values()
    ))
    writers = {writer for writer, _ in records.values()}
    if len(writers) != 1 or b"" in writers:
        result["writer_match"] = "ambiguous_or_missing_author" if writers else "no_matching_notes"
        return result
    writer = writers.pop().decode("ascii")
    result["writer_match"] = "matched"
    result["enrollment"] = enrollment_record(root, day, writer, fetch_missing)
    if board_day is not None:
        result["organizer_release_enrollment"] = (
            result["enrollment"] if day == board_day else enrollment_record(root, board_day, writer, fetch_missing)
        )
    return result
