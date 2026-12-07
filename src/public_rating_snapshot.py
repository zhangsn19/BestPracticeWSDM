"""Count distinct published raters for selected Note IDs in one dated X snapshot."""

import re
import zlib
from collections import Counter, defaultdict
from datetime import UTC, datetime, timedelta
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile, ZipFile

import requests

from quality import snowflake_timestamp

VOTE_LEVELS = {b"HELPFUL", b"SOMEWHAT_HELPFUL", b"NOT_HELPFUL"}


ARCHIVE_NAME = re.compile(r"(?:noteRatings/ratings|notes/notes)-[0-9]{5}\.zip")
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
    if not ARCHIVE_NAME.fullmatch(name):
        raise ValueError("Expected an official relative ratings or notes ZIP name")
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


def matching_rows(path, ids, fields):
    """Match IDs only in column zero. Consume the entire member so ZIP verifies its CRC."""
    pattern = re.compile(
        rb"^(?:" + b"|".join(n.encode("ascii") for n in ids) + rb")\t[^\n]*",
        re.MULTILINE,
    )
    with ZipFile(path) as archive:
        members = [m for m in archive.infolist() if not m.is_dir()]
        if len(members) != 1 or members[0].filename != path.stem + ".tsv":
            raise ValueError("Unexpected TSV member")
        with archive.open(members[0]) as stream:
            header = stream.readline().decode("utf-8-sig").rstrip("\r\n").split("\t")
            if header[0] != "noteId":
                raise ValueError("Expected noteId in column zero")
            indices = [header.index(name) for name in fields]
            last = max(indices)
            tail = b""
            while block := stream.read(2**20):
                data = tail + block
                stop = data.rfind(b"\n") + 1
                for match in pattern.finditer(data, 0, stop):
                    row = match[0].rstrip(b"\r").split(b"\t", last + 1)
                    yield tuple(row[i] for i in indices)
                tail = data[stop:]
            if pattern.fullmatch(tail):
                row = tail.rstrip(b"\r").split(b"\t", last + 1)
                yield tuple(row[i] for i in indices)


def merge_vote(votes, key, at, level):
    previous = votes.get(key)
    if previous is None or at > previous[0]:
        votes[key] = at, level
    elif at == previous[0] and level != previous[1]:
        votes[key] = at, b"UNKNOWN"


def read_ratings(path, eligible):
    votes = {}
    for nid, person, stamp, level in matching_rows(
        path,
        eligible,
        ("noteId", "raterParticipantId", "createdAtMillis", "helpfulnessLevel"),
    ):
        if not person or not stamp.isdigit():
            raise ValueError("Invalid target rating")
        merge_vote(votes, (nid.decode("ascii"), person), int(stamp), level)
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


def scan_snapshot(note_ids, root, day, published_shards=None, *, fetch=()):
    """A zero needs a complete ratings inventory and evidence the note is in this release."""
    ids = set(note_ids)
    if any(not n.isascii() or not n.isdecimal() for n in ids):
        raise ValueError("Expected numeric Note IDs")
    if published_shards is not None and published_shards < 1:
        raise ValueError("The published ratings shard count must be positive")
    fetch = set(fetch)
    if any(not ARCHIVE_NAME.fullmatch(name) for name in fetch):
        raise ValueError("Expected official relative ratings or notes ZIP names")
    directory = root / day.strftime("%Y/%m/%d")
    # The UTC release date bounds publication time. X withholds the last 48 hours.
    latest_cutoff = datetime.combine(day, datetime.min.time(), UTC) - timedelta(days=1)
    eligible = {n for n in ids if snowflake_timestamp(n) < latest_cutoff.timestamp()}
    votes = {}
    scanned = set()
    errors = {}
    present = set()
    if eligible:
        for path, local in read_shards(
            directory, day, "noteRatings", fetch, errors, read_ratings, eligible
        ):
            scanned.add(int(path.stem.split("-")[-1]))
            for key, (at, level) in local.items():
                merge_vote(votes, key, at, level)
    complete = (
        published_shards is not None
        and len(scanned) == published_shards
        and max(scanned, default=-1) == published_shards - 1
        and not any(name.startswith("noteRatings/") for name in errors)
    )
    levels = defaultdict(Counter)
    for (nid, _), (_, level) in votes.items():
        levels[nid][level.decode("ascii") if level in VOTE_LEVELS else "UNKNOWN"] += 1
    # Only a note with no published rating needs a separate membership check for a zero.
    unproven = eligible - levels.keys()
    if complete and unproven:
        for _, found in read_shards(
            directory, day, "notes", fetch, errors, read_notes, unproven
        ):
            present.update(found)
            unproven -= found
            if not unproven:
                break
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
            "observed_at_least": observed if counts else None,
            "helpfulness_levels_observed": dict(counts),
        }
    return {
        "snapshot_date_utc": day.isoformat(),
        "latest_possible_data_cutoff_exclusive": latest_cutoff.isoformat(),
        "published_ratings_shards": published_shards,
        "scanned_ratings_shards": sorted(scanned),
        "archive_errors": errors,
        "notes": results,
        "scope": "Distinct published participants in this snapshot, counted once per note. Deleted ratings may be absent. No Note Factor is published in these ratings.",
    }
