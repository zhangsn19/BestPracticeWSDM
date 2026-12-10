"""Count distinct published raters for selected Note IDs in one dated X snapshot."""

import csv
import json
import re
import zlib
from collections import Counter, defaultdict
from datetime import UTC, datetime, timedelta
from functools import partial
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile, ZipFile

import requests

from public_status_archive import THRESHOLD, read_status, reconstructed_scores
from quality import snowflake_timestamp

VOTE_LEVELS = {b"HELPFUL", b"SOMEWHAT_HELPFUL", b"NOT_HELPFUL"}


ARCHIVE_NAME = re.compile(
    r"(?:noteRatings/ratings|notes/notes|noteStatusHistory/noteStatusHistory)-[0-9]{5}\.zip"
)
ARCHIVE_ERRORS = (
    BadZipFile,
    EOFError,
    OSError,
    ValueError,
    IndexError,
    RuntimeError,
    zlib.error,
)


def fetch_archive(directory, day, name):
    """Cache a dated X archive atomically. Target Note IDs never leave the local scan."""
    if not ARCHIVE_NAME.fullmatch(name) and not re.fullmatch(r"userEnrollment/userEnrollment-[0-9]{5}\.zip", name):
        raise ValueError("Expected an official relative Community Notes archive name")
    path = directory / name
    path.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://ton.twimg.com/birdwatch-public-data/{day:%Y/%m/%d}/{name}"
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        with temporary.open("wb") as stream, requests.Session() as session:
            total = None
            validator = None
            while total is None or stream.tell() < total:
                start = stream.tell()
                end = start + 8 * 1024**2 - 1
                if total is not None:
                    end = min(end, total - 1)
                headers = {
                    "Range": f"bytes={start}-{end}",
                    "Accept-Encoding": "identity",
                }
                if validator:
                    headers["If-Range"] = validator
                with session.get(
                    url, headers=headers, timeout=(10, 45), stream=True
                ) as response:
                    response.raise_for_status()
                    if response.status_code == 206:
                        match = re.fullmatch(
                            r"bytes (\d+)-(\d+)/(\d+)",
                            response.headers.get("Content-Range", ""),
                        )
                        if not match:
                            raise ValueError("Invalid archive byte range")
                        first, last, size = map(int, match.groups())
                        if (
                            first != start
                            or not first <= last <= end
                            or last >= size
                            or total not in (None, size)
                        ):
                            raise ValueError("Inconsistent archive byte range")
                        total, expected = size, last + 1
                        current = response.headers.get("ETag")
                        if not current or current.startswith("W/"):
                            current = response.headers.get("Last-Modified")
                        if start and (not validator or current != validator):
                            raise ValueError(
                                "Archive identity could not be verified across ranges"
                            )
                        validator = current
                    elif response.status_code == 200 and start == 0:
                        length = response.headers.get("Content-Length")
                        expected = int(length) if length else None
                    else:
                        raise ValueError(
                            "Archive changed or range request was not satisfied"
                        )
                    for block in response.iter_content(2**20):
                        stream.write(block)
                    if expected is not None and stream.tell() != expected:
                        raise ValueError("Incomplete archive response")
                    if response.status_code == 200:
                        break
        with ZipFile(temporary) as archive:
            if (
                archive.namelist() != [path.stem + ".tsv"]
                or archive.testzip() is not None
            ):
                raise ValueError("Invalid official ZIP member or CRC")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def matching_rows(path, ids, fields, optional=(), *, include_reasons=False, id_column="noteId", match_column=None):
    """Match complete IDs in the selected column. Read the entire member to verify its CRC."""
    with ZipFile(path) as archive:
        members = [m for m in archive.infolist() if not m.is_dir()]
        if len(members) != 1 or members[0].filename != path.stem + ".tsv":
            raise ValueError("Unexpected TSV member")
        with archive.open(members[0]) as stream:
            header = stream.readline().decode("utf-8-sig").rstrip("\r\n").split("\t")
            if header[0] != id_column:
                raise ValueError(f"Expected {id_column} in column zero")
            index = header.index(match_column) if match_column else 0
            prefix = rb"(?:[^\t\n]*\t){" + str(index).encode() + rb"}" if index else b""
            pattern = re.compile(
                rb"^" + prefix + rb"(?:" + b"|".join(re.escape(n.encode("ascii")) for n in ids) + rb")(?=\t|\r?$)[^\n]*",
                re.MULTILINE,
            )
            indices = [header.index(name) for name in fields]
            indices.extend(
                header.index(name) if name in header else None for name in optional
            )
            reason_columns = [
                (i, name) for i, name in enumerate(header)
                if include_reasons and name.startswith(("helpful", "notHelpful"))
                and name not in {"helpful", "notHelpful", "helpfulnessLevel"}
            ]
            last = max([i for i in indices if i is not None] + [i for i, _ in reason_columns])

            def values(line):
                row = line.rstrip(b"\r").split(b"\t", last + 1)
                result = tuple(row[i] if i is not None else None for i in indices)
                if not include_reasons:
                    return result
                if not reason_columns:
                    return (*result, None)
                return (*result, tuple(sorted(name for i, name in reason_columns if row[i] == b"1")))

            tail = b""
            while block := stream.read(2**20):
                data = tail + block
                stop = data.rfind(b"\n") + 1
                for match in pattern.finditer(data, 0, stop):
                    yield values(match[0])
                tail = data[stop:]
            if pattern.fullmatch(tail):
                yield values(tail)


def merge_vote(votes, key, at, level, reasons):
    previous = votes.get(key)
    if previous is None or at > previous[0]:
        votes[key] = at, level, reasons
    elif at == previous[0]:
        if level != previous[1]:
            votes[key] = at, b"UNKNOWN", None
        elif reasons != previous[2]:
            votes[key] = at, level, None


def read_ratings(path, eligible, *, first_seen=None):
    votes = {}
    earliest = {}
    for nid, person, stamp, level, reasons in matching_rows(
        path,
        eligible,
        ("noteId", "raterParticipantId", "createdAtMillis", "helpfulnessLevel"),
        include_reasons=True,
    ):
        if not person or not stamp.isdigit():
            raise ValueError("Invalid target rating")
        key, at = (nid.decode("ascii"), person), int(stamp)
        merge_vote(votes, key, at, level, reasons)
        if first_seen is not None:
            earliest[key] = min(at, earliest.get(key, at))
    if first_seen is not None:
        for key, at in earliest.items():
            first_seen[key] = min(at, first_seen.get(key, at))
    return votes


def read_shards(directory, day, subdir, fetch, errors, reader, ids):
    paths = {
        p
        for p in (directory / subdir).glob("*.zip")
        if ARCHIVE_NAME.fullmatch(f"{subdir}/{p.name}")
    }
    paths.update(directory / name for name in fetch if name.startswith(subdir + "/"))
    for path in sorted(paths):
        name = path.relative_to(directory).as_posix()
        try:
            try:
                data = reader(path, ids)
            except ARCHIVE_ERRORS:
                if name not in fetch:
                    raise
                fetch_archive(directory, day, name)
                data = reader(path, ids)
        except ARCHIVE_ERRORS as exc:
            if isinstance(exc, requests.HTTPError) and exc.response is not None:
                errors[name] = f"HTTP {exc.response.status_code}"
            else:
                errors[name] = type(exc).__name__
            continue
        yield path, data


def read_notes(path, ids):
    return {nid.decode("ascii") for (nid,) in matching_rows(path, ids, ("noteId",))}


def read_status_history(path, ids):
    fields = (
        "noteId",
        "createdAtMillis",
        "currentStatus",
        "firstNonNMRStatus",
        "timestampMillisOfFirstNonNMRStatus",
    )
    statuses = {}
    for values in matching_rows(path, ids, fields, optional=(THRESHOLD,)):
        row = dict(
            zip(
                (*fields, THRESHOLD),
                (v.decode("ascii") if v is not None else None for v in values),
                strict=True,
            )
        )
        value = read_status(row)
        pid = row["noteId"]
        if pid in statuses and statuses[pid] != value:
            raise ValueError("Conflicting status history for a Note ID")
        statuses[pid] = value
    return statuses


def scan_snapshot(note_ids, root, day, published_shards=None, *, fetch=(), receipt_posts=None):
    """A zero needs a complete ratings inventory and evidence the note is in this release."""
    ids = set(note_ids)
    if any(not n.isascii() or not n.isdecimal() for n in ids):
        raise ValueError("Expected numeric Note IDs")
    if published_shards is not None and published_shards < 1:
        raise ValueError("The published ratings shard count must be positive")
    fetch = set(fetch)
    if any(not ARCHIVE_NAME.fullmatch(name) for name in fetch):
        raise ValueError(
            "Expected official relative ratings, notes or status-history ZIP names"
        )
    directory = root / day.strftime("%Y/%m/%d")
    # The UTC release date bounds publication time. X withholds the last 48 hours.
    latest_cutoff = datetime.combine(day, datetime.min.time(), UTC) - timedelta(days=1)
    eligible = {n for n in ids if snowflake_timestamp(n) < latest_cutoff.timestamp()}
    votes = {}
    first_seen = {}
    scanned = set()
    errors = {}
    present = set()
    status_records = {}
    status_shards = []
    peer_records = {}
    peer_shards = []
    peer_errors = {}
    matched_team = set()
    pairs = []
    if receipt_posts is not None and eligible:
        from public_paired_readers import read_post_notes, team_pairs

        known_posts = {
            nid: pid for nid, pid in receipt_posts.items()
            if nid in eligible and pid and pid.isascii() and pid.isdecimal()
        }
        if known_posts:
            for path, records in read_shards(
                directory, day, "notes", fetch, peer_errors, read_post_notes, set(known_posts.values())
            ):
                peer_shards.append(path.name)
                for nid, item in records:
                    if peer_records.setdefault(nid, item) != item:
                        peer_errors[path.name] = "Conflicting Note records"
            if not peer_errors:
                try:
                    matched_team, pairs = team_pairs(known_posts, peer_records, ids)
                except ValueError as exc:
                    peer_errors["receipt_match"] = str(exc)
            present.update(matched_team)
    targets = eligible | {right for _, right in pairs}
    if eligible:
        for path, local in read_shards(
            directory,
            day,
            "noteStatusHistory",
            fetch,
            errors,
            read_status_history,
            targets,
        ):
            status_shards.append(path.name)
            for nid, value in local.items():
                if nid in status_records and status_records[nid] != value:
                    status_records[nid] = None
                    errors["noteStatusHistory/" + path.name] = (
                        "Conflicting status history"
                    )
                else:
                    status_records[nid] = value
        for path, local in read_shards(
            directory, day, "noteRatings", fetch, errors, partial(read_ratings, first_seen=first_seen), targets
        ):
            scanned.add(int(path.stem.split("-")[-1]))
            for key, (at, level, reasons) in local.items():
                merge_vote(votes, key, at, level, reasons)
    complete = (
        published_shards is not None
        and len(scanned) == published_shards
        and max(scanned, default=-1) == published_shards - 1
        and not any(name.startswith("noteRatings/") for name in errors)
    )
    levels = defaultdict(Counter)
    reasons_by_note = defaultdict(Counter)
    reason_ballots = Counter()
    for (nid, _), (_, level, reasons) in votes.items():
        if nid not in ids:
            continue
        levels[nid][level.decode("ascii") if level in VOTE_LEVELS else "UNKNOWN"] += 1
        if reasons is not None:
            reason_ballots[nid] += 1
            reasons_by_note[nid].update(reasons)
    # Only a note with no published rating needs a separate membership check for a zero.
    unproven = eligible - levels.keys() - present
    if complete and unproven:
        for _, found in read_shards(
            directory, day, "notes", fetch, errors, read_notes, unproven
        ):
            present.update(found)
            unproven -= found
            if not unproven:
                break
    # The scorer writes this file locally. Official download shards do not carry these columns.
    score_path = directory / "scored_notes.tsv"
    local_scores = {}
    score_available = score_path.is_file()
    if eligible and score_available:
        try:
            local_scores = reconstructed_scores(score_path, eligible)
        except (OSError, ValueError, csv.Error) as exc:
            errors[score_path.name] = type(exc).__name__
    born_ms = {nid: round(snowflake_timestamp(nid) * 1000) for nid in ids}
    first_day = Counter()
    invalid_times = set()
    for (nid, _), observed_ms in first_seen.items():
        if nid in born_ms:
            age = observed_ms - born_ms[nid]
            if age < 0:
                invalid_times.add(nid)
            elif age <= 86_400_000:
                first_day[nid] += 1
    conservative_cutoff = (datetime.combine(day, datetime.min.time(), UTC) - timedelta(days=2)).timestamp()
    results = {}
    for nid in sorted(ids, key=int):
        counts = levels.get(nid, {})
        observed = sum(counts.values())
        if nid not in eligible:
            status = "newer_than_snapshot"
        elif complete and (counts or nid in present):
            status = "counted"
        elif counts:
            status = "partial"
        elif complete:
            status = "note_membership_unverified"
        else:
            status = "ratings_inventory_incomplete"
        results[nid] = {
            "status": status,
            "published_raters": observed if status == "counted" else None,
            "published_raters_by_24h": (first_day[nid] if status == "counted" and nid not in invalid_times
                                       and born_ms[nid] / 1000 + 86400 <= conservative_cutoff else None),
            "observed_at_least": observed if counts else None,
            "helpfulness_levels_observed": dict(counts),
            "observed_ballots_with_reason_fields": reason_ballots[nid],
            "reader_reason_counts_observed": dict(reasons_by_note[nid]),
            "published_status_history": status_records.get(nid),
            "reconstructed_note_scores_by_model": local_scores.get(nid),
        }
    report = {
        "snapshot_date_utc": day.isoformat(),
        "latest_possible_data_cutoff_exclusive": latest_cutoff.isoformat(),
        "published_ratings_shards": published_shards,
        "scanned_ratings_shards": sorted(scanned),
        "scanned_status_shards": status_shards,
        "local_scorer_output": {
            "file": score_path.name if score_available else None,
            "matched_note_ids": len(local_scores),
            "scope": "Estimates from the local open-source scorer output stored under this input release date. Production scores and contest tie-breaks are measured by X.",
        },
        "archive_errors": errors,
        "notes": results,
        "scope": "Distinct published participants in this snapshot, counted once per note. Deleted ratings may be absent. No Note Factor is published in these ratings.",
    }
    if receipt_posts is not None:
        from public_paired_readers import pair_windows

        pair_rows = []
        if complete and pairs:
            created = {nid: item[2] for nid, item in peer_records.items()}
            paired_ids = {nid for pair in pairs for nid in pair}
            ballots = defaultdict(dict)
            for (nid, rater), ballot in votes.items():
                if nid in paired_ids:
                    if ballot[0] < created[nid]:
                        peer_errors["rating_time"] = "Published ballot predates a matched Note"
                        break
                    ballots[nid][rater] = ballot
            if not peer_errors:
                for left, right in pairs:
                    pair_rows.append({
                        "left": left, "right": right, "coverage": "counted",
                        "archived_statuses": [(status_records.get(nid) or {}).get("current_status") or "unknown" for nid in (left, right)],
                        "windows": pair_windows(day, created, ballots, left, right),
                    })
        report["same_post_readers"] = {
            "matched_team_notes": sorted(matched_team),
            "team_notes_with_original_id": sum(bool(receipt_posts.get(n)) for n in ids),
            "matched_pairs": len(pairs), "pairs": pair_rows, "scanned_note_shards": peer_shards,
            "ratings_complete": complete, "discovery_errors": peer_errors,
            "scope": "Left is the team's Note. Right is another writer's corrective Note on the same original. "
                     "Discovery covers supplied Notes shards. Missing Notes or votes leave exposure unknown. "
                     "Pairs can share a Note or reader. Fixed-age counts use timestamps of retained ballots.",
        }
    return report


def save_reader_feedback(directory, snapshot, start, end):
    """Publish one dated aggregate for RSI after all official ratings shards were read."""
    count = snapshot["published_ratings_shards"]
    if not count or snapshot["scanned_ratings_shards"] != list(range(count)) or snapshot["archive_errors"]:
        return None
    periods = {}
    note_periods = {}
    for nid, row in snapshot["notes"].items():
        created = snowflake_timestamp(nid)
        if created >= end:
            continue
        period = "before_scoring" if created < start else "scoring_window"
        note_periods[nid] = period
        group = periods.setdefault(period, {
            "submitted_notes": 0, "counted_notes": 0, "notes_with_votes": 0,
            "note_rater_pairs": 0, "ballots_with_reason_fields": 0,
            "levels": Counter(), "reasons": Counter(),
        })
        group["submitted_notes"] += 1
        if row["published_raters"] is None:
            continue
        group["counted_notes"] += 1
        group["notes_with_votes"] += row["published_raters"] > 0
        group["note_rater_pairs"] += row["published_raters"]
        group["ballots_with_reason_fields"] += row["observed_ballots_with_reason_fields"]
        group["levels"].update(row["helpfulness_levels_observed"])
        group["reasons"].update(row["reader_reason_counts_observed"])
    if not any(group["counted_notes"] for group in periods.values()):
        return None
    day = snapshot["snapshot_date_utc"]
    report = {
        "snapshot_date_utc": day, "periods": periods,
        "published_raters_by_24h": {nid: row["published_raters_by_24h"] for nid, row in snapshot["notes"].items()
                                    if row.get("published_raters_by_24h") is not None},
        "scope": "Published votes on this writer's Notes in one cumulative release. Votes may have multiple reasons. Note ages differ. Use recurring reasons to design a trial and compare official CRH at matched ages.",
    }
    peer = snapshot.get("same_post_readers")
    if peer and peer["scanned_note_shards"] and not peer["discovery_errors"] and peer["ratings_complete"]:
        from public_paired_readers import sum_pair_counts

        groups = {}
        for period in periods:
            pairs = [row for row in peer["pairs"] if note_periods.get(row["left"]) == period]
            mature = [p for p in pairs if p["windows"]["by_4h"]["both_age_windows_before_conservative_cutoff"]]
            groups[period] = {
                "team_notes_in_supplied_archive": sum(note_periods.get(nid) == period for nid in peer["matched_team_notes"]),
                "team_notes_with_peer": len({p["left"] for p in pairs}),
                "pairs": len(pairs),
                "archived_status_pairs_team_then_peer": dict(Counter("/".join(p["archived_statuses"]) for p in pairs)),
                "through_release_across_pairs": sum_pair_counts(pairs),
                "by_4h_on_mature_pairs": {"pairs": len(mature), **sum_pair_counts(mature, "by_4h")},
            }
        report["same_post_readers"] = {
            "periods": groups, "scanned_note_shards": peer["scanned_note_shards"], "scope": peer["scope"],
        }
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"team-reader-feedback-{day}.json"
    with NamedTemporaryFile(mode="w", dir=directory, delete=False) as stream:
        temporary_path = Path(stream.name)
        try:
            json.dump(report, stream)
            stream.close()
            temporary_path.replace(path)
        finally:
            temporary_path.unlink(missing_ok=True)
    return path
