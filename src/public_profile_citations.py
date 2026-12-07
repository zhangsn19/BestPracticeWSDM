"""Compare X profile links and specific post citations in an archived API-writer cohort."""

import argparse
import json
import re
import subprocess
from collections import Counter, defaultdict
from datetime import UTC, date, datetime
from itertools import product
from pathlib import Path
from urllib.parse import urlsplit

import requests

from note_writer.reader_sources import status_id
from note_writer.source_records import x_texts
from public_length_pairs import read_notes
from public_rating_landmarks import FIELDS, archived_transitions
from rating_lag import enrolled_writers, statuses, tables
from source_history import HOUR, periods

X_HOSTS = {"x.com", "www.x.com", "twitter.com", "www.twitter.com"}
# X routes with the same path shape as a username.
ROUTES = {
    "about",
    "account",
    "compose",
    "download",
    "explore",
    "followers",
    "following",
    "hashtag",
    "help",
    "home",
    "i",
    "intent",
    "jobs",
    "login",
    "logout",
    "messages",
    "notifications",
    "privacy",
    "search",
    "settings",
    "share",
    "signup",
    "tos",
    "verified",
}


def citation_kind(url, target):
    """Recognize explicit destinations. A path handle by itself is not verified ownership."""
    try:
        parsed = urlsplit(url)
    except ValueError:
        return "other", None
    if parsed.scheme != "https" or parsed.netloc.lower() not in X_HOSTS:
        return "other", None
    sid = status_id(url)
    if sid:
        return ("target_post" if sid == target else "external_post"), sid
    handle = re.fullmatch(r"/([A-Za-z0-9_]{1,15})/?", parsed.path)
    if handle and handle[1].lower() not in ROUTES:
        return "profile", handle[1].lower()
    return "other", None


def citation_set(links, target):
    profiles, external = set(), {}
    for url in links:
        kind, value = citation_kind(url, target)
        if kind == "profile":
            profiles.add(value)
        if kind == "external_post":
            handle = urlsplit(url).path.split("/")[1].lower()
            external.setdefault(value, set()).add(handle)
    return profiles, external


def audit_cited_profiles(rows):
    """Join each explicit profile citation to authors of external status IDs cited by that Note."""
    selected = []
    for row in rows:
        profiles, external = citation_set(row["cited_urls"] or (), row["post_id"])
        if profiles:
            selected.append((row["note_id"], profiles, external))
    ids = {sid for _, _, external in selected for sid in external}
    lookup_error = None
    try:
        records = x_texts(ids, include_profile=True) if ids else {}
    except (
        requests.RequestException,
        subprocess.SubprocessError,
        OSError,
        RuntimeError,
        KeyError,
        TypeError,
        ValueError,
    ) as exc:
        lookup_error = type(exc).__name__
        records = {}
    observations = []
    for nid, profiles, external in selected:
        for handle in sorted(profiles):
            by_author = [
                r
                for sid in sorted(external)
                if (r := records.get(sid))
                and r.get("author_id")
                and (r.get("author") or "").lower() == handle
            ]
            result = {
                "note_id": nid,
                "profile_handle": handle,
                "external_status_ids_cited": len(external),
                "external_statuses_returned": sum(s in records for s in external),
                "matched_statuses": len(by_author),
            }
            if by_author:
                values = {
                    (r["author_id"], r.get("profile_description")) for r in by_author
                }
                if len(values) != 1:
                    result["status"] = "conflicting_profile_data"
                else:
                    author_id, bio = values.pop()
                    result["author_id"] = author_id
                    result["status"] = (
                        "description_returned"
                        if isinstance(bio, str)
                        else "description_unavailable"
                    )
                    if isinstance(bio, str):
                        result["current_description"] = bio
            elif not external:
                result["status"] = "no_external_status_citation"
            elif lookup_error:
                result["status"] = "lookup_failed"
            else:
                result["status"] = "no_returned_author_match"
            observations.append(result)
    return {
        "checked_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "profiles": observations,
        "lookup_error": lookup_error,
        "scope": "Current author metadata from X for external posts cited by the same Note. A bio records how the account describes itself at lookup time. Earlier wording and independent factual claims require separate evidence.",
    }


def summary(pairs, outcomes):
    counts = Counter()
    for a, b in pairs:
        x, y = outcomes.get(a.note), outcomes.get(b.note)
        if x is None or y is None:
            counts["unknown"] += 1
        elif x and y:
            counts["both"] += 1
        elif x:
            counts["profile_only_win"] += 1
        elif y:
            counts["no_profile_only_win"] += 1
        else:
            counts["neither"] += 1
    return {
        "selected_posts": len(pairs),
        **{
            k: counts[k]
            for k in (
                "unknown",
                "both",
                "profile_only_win",
                "no_profile_only_win",
                "neither",
            )
        },
    }


def compare(rows, outcomes):
    groups = defaultdict(Counter)
    by_post = defaultdict(list)
    for note in rows:
        profiles, external = citation_set(note.sources, note.post)
        if not (profiles or external):
            continue
        category = (
            "profile_and_external_post"
            if profiles and external
            else "profile_without_external_post"
            if profiles
            else "external_post_without_profile"
        )
        outcome = outcomes.get(note.note)
        groups[category].update(
            notes=1, history_unknown=outcome is None, first_crh_by_72h=outcome is True
        )
        by_post[note.post].append((note, profiles, external))
    methods = (
        "any_external_post",
        "same_permalink_plus_its_profile",
        "profile_vs_same_handle_post",
    )
    selected = {m: [] for m in methods}
    for notes in by_post.values():
        closest = {}
        for (a, handles, refs), (b, _, other_refs) in product(
            (v for v in notes if v[1]), (v for v in notes if not v[1] and v[2])
        ):
            gap = abs(a.at - b.at)
            if a.writer == b.writer or gap > HOUR:
                continue
            key = gap, a.note, b.note
            matches = ["any_external_post"]
            if len(b.sources) == 1 and len(handles) == 1:
                (handle,) = handles
                sid, owners = next(iter(other_refs.items()))
                if handle in owners:
                    if len(a.sources) == 1:
                        matches.append("profile_vs_same_handle_post")
                    if len(a.sources) == 2 and handle in refs.get(sid, ()):
                        matches.append("same_permalink_plus_its_profile")
            for m in matches:
                if m not in closest or key < closest[m][0]:
                    closest[m] = key, (a, b)
        for m, (_, pair) in closest.items():
            selected[m].append(pair)
    return {
        "all_eligible_notes": len(rows),
        "x_link_groups": dict(groups),
        "paired": {
            m: {
                "all": summary(pairs, outcomes),
                "profile_note_earlier": summary(
                    [(a, b) for a, b in pairs if a.at < b.at], outcomes
                ),
                "profile_note_later": summary(
                    [(a, b) for a, b in pairs if a.at > b.at], outcomes
                ),
            }
            for m, pairs in selected.items()
        },
    }


def build(snapshot, notes, history, writers):
    start, earlier_end, later_start, end = periods(snapshot)
    rows, _, _ = read_notes(
        (r for r in notes if r["noteAuthorParticipantId"] in writers),
        (),
        start,
        end,
        include_missing=True,
    )
    transitions = archived_transitions(history, {n.note: n.at for n in rows})
    outcomes = {
        nid: label == "CRH" and hour <= 72
        for nid, (label, hour) in transitions.items()
        if label != "unknown"
    }
    earlier = [n for n in rows if n.at < earlier_end]
    earlier_posts = {n.post for n in earlier}
    later = [n for n in rows if n.at >= later_start and n.post not in earlier_posts]
    return {
        "snapshot": snapshot.isoformat(),
        "utc_period_boundaries": [
            datetime.fromtimestamp(t / 1000, UTC).date().isoformat()
            for t in (start, earlier_end, later_start, end)
        ],
        "discovery": compare(earlier, outcomes),
        "holdout": compare(later, outcomes),
        "method": "Potentially misleading proposals with explicit citations from accounts marked apiEarnedIn, written within eight hours of the target. Compare each Note's first decisive status through age 72 hours. Missing or inconsistent history is unknown. Different authors on the same target, nearest publication times within an hour per comparison, selected before inspecting outcomes. Later period excludes targets seen in discovery. The strict comparisons match the handle in explicit URLs, without verifying historical account ownership. The broader comparison may differ in all other sources. Topics, writers and exposure can differ.",
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--snapshot", type=date.fromisoformat, required=True)
    for name in ("notes", "status", "enrollment"):
        cli.add_argument("--" + name, type=Path, nargs="+", required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    report = build(
        args.snapshot,
        tables(args.notes, FIELDS),
        statuses(args.status),
        enrolled_writers(args.enrollment),
    )
    args.output.write_text(json.dumps(report, indent=2) + "\n")
