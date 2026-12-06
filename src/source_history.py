"""Validate historical citation-host scores on later notes about the same posts."""

import argparse
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from itertools import combinations
from pathlib import Path
from urllib.parse import urlsplit

from quality import rate, rating_label
from rating_lag import enrolled_writers, statuses, tables

HOUR = 3_600_000
URL = re.compile(r"https?://[^\s<>]+", re.IGNORECASE)
SHORTENERS = {"t.co", "bit.ly", "ow.ly", "tinyurl.com", "buff.ly", "lnkd.in", "goo.gl"}
PLATFORMS = {
    "x.com",
    "twitter.com",
    "youtube.com",
    "youtu.be",
    "facebook.com",
    "instagram.com",
    "tiktok.com",
    "reddit.com",
}


@dataclass(frozen=True)
class Note:
    note: str
    post: str
    writer: str
    at: int
    host: str
    helpful: int


def citation_host(text):
    hosts = set()
    for raw in URL.findall(text):
        try:
            host = (
                (urlsplit(raw).hostname or "").lower().removeprefix("www.").rstrip(".")
            )
        except ValueError:
            return None
        if "." not in host or host in SHORTENERS:
            return None
        hosts.add(host)
    return next(iter(hosts)) if len(hosts) == 1 else None


def periods(snapshot):
    # Allow the export delay and the complete 72-hour outcome window.
    cutoff = snapshot - timedelta(days=5)
    end = cutoff - timedelta(days=cutoff.weekday())
    validation = end - timedelta(weeks=4)
    history_end = validation - timedelta(days=3)
    history = history_end - timedelta(weeks=8)
    return [
        int(datetime.combine(d, datetime.min.time(), UTC).timestamp()) * 1000
        for d in (history, history_end, validation, end)
    ]


def read_cohort(note_paths, status_paths, enrollment_paths, bounds):
    writers = enrolled_writers(enrollment_paths)
    start, stop, validation, end = bounds
    candidates = {}
    joined = Counter()
    for row in statuses(status_paths, require_author=True):
        at = int(row["createdAtMillis"])
        if (
            not (start <= at < stop or validation <= at < end)
            or row["noteAuthorParticipantId"] not in writers
        ):
            continue
        helpful = rating_label(row["firstNonNMRStatus"]) == "CRH"
        stamp = row["timestampMillisOfFirstNonNMRStatus"]
        if helpful and (not stamp or int(stamp) < at):
            joined["missing_transition_time"] += 1
            continue
        candidates[row["noteId"]] = (
            row["noteAuthorParticipantId"],
            at,
            int(helpful and int(stamp) - at <= 72 * HOUR),
        )
    joined["dated_api_writer_statuses"] = len(candidates)
    rows = []
    for entry in tables(note_paths, {"noteId", "tweetId", "classification", "summary"}):
        label = candidates.pop(entry["noteId"], None)
        if label is None:
            continue
        joined["joined_notes"] += 1
        if entry["classification"] != "MISINFORMED_OR_POTENTIALLY_MISLEADING":
            continue
        joined["misleading_notes"] += 1
        host = citation_host(entry["summary"])
        if host and entry["tweetId"]:
            writer, at, good = label
            rows.append(Note(entry["noteId"], entry["tweetId"], writer, at, host, good))
    joined["unmatched_statuses"] = len(candidates)
    return rows, joined


def fit(history):
    writers = defaultdict(list)
    hosts = defaultdict(list)
    for row in history:
        writers[row.writer].append(row.helpful)
        hosts[row.host].append(row)
    if not history:
        return {}
    base = sum(n.helpful for n in history) / len(history)
    writer_rate = {
        w: (sum(labels) + 20 * base) / (len(labels) + 20)
        for w, labels in writers.items()
    }
    result = {}
    for host, notes in hosts.items():
        authors = {n.writer for n in notes}
        if len(notes) >= 30 and len(authors) >= 3:
            score = sum(n.helpful - writer_rate[n.writer] for n in notes) / (
                len(notes) + 40
            )
            result[host] = {
                "score": score,
                "history_notes": len(notes),
                "history_authors": len(authors),
            }
    return result


def same_post_pairs(later, scores):
    grouped = defaultdict(list)
    for row in later:
        if row.host in scores:
            grouped[row.post].append(row)
    pairs = []
    for notes in grouped.values():
        # Choose one pair without using ratings. Break ties by ID for reproducibility.
        best = None
        for a, b in combinations(notes, 2):
            if a.writer == b.writer or abs(a.at - b.at) > HOUR:
                continue
            delta = scores[a.host]["score"] - scores[b.host]["score"]
            if not delta:
                continue
            hi, lo = (a, b) if delta > 0 else (b, a)
            key = (abs(delta), -abs(a.at - b.at), hi.note, lo.note)
            if best is None or key > best[0]:
                best = (key, hi, lo)
        if best:
            pairs.append(best[1:])
    return pairs


def report_pairs(pairs):
    wins = sum(hi.helpful and not lo.helpful for hi, lo in pairs)
    losses = sum(lo.helpful and not hi.helpful for hi, lo in pairs)
    discordant = rate([1] * wins + [0] * losses)
    return {
        "posts": len(pairs),
        "higher_ranked_helpful": sum(hi.helpful for hi, _ in pairs),
        "lower_ranked_helpful": sum(lo.helpful for _, lo in pairs),
        "higher_only": wins,
        "lower_only": losses,
        "share_higher_among_discordant": discordant["rate"],
        "discordant_wilson95": discordant["wilson95"],
    }


def within_writer_week(later, scores, start):
    # Compare later notes of the same writer, week and similar post age. Different
    # claim difficulty and audience remain potential confounders.
    groups = defaultdict(lambda: [[], []])
    for row in later:
        if row.host not in scores or not row.post.isdecimal():
            continue
        post_created = (int(row.post) >> 22) + 1288834974657
        age = (row.at - post_created) / HOUR
        if age < 0:
            continue
        age_group = sum(age >= cutoff for cutoff in (1, 4, 8, 24, 72))
        week = (row.at - start) // (168 * HOUR)
        high = scores[row.host]["score"] > 0
        groups[row.writer, week, age_group][int(high)].append(row.helpful)
    strata = [values for values in groups.values() if min(map(len, values)) >= 3]
    counts = [sum(len(s[g]) for s in strata) for g in (0, 1)]
    weights = [min(len(a), len(b)) for a, b in strata]
    total = sum(weights)
    rates = [
        sum(w * sum(s[g]) / len(s[g]) for w, s in zip(weights, strata, strict=True))
        / total
        if total
        else None
        for g in (0, 1)
    ]
    return {
        "strata": len(strata),
        "lower_group_notes": counts[0],
        "higher_group_notes": counts[1],
        "weighted_lower_72h_rate": rates[0],
        "weighted_higher_72h_rate": rates[1],
        "weighted_difference": rates[1] - rates[0] if total else None,
    }


def report(rows, counts, bounds, snapshot):
    start, stop, validation, end = bounds
    history = [n for n in rows if start <= n.at < stop]
    prior_posts = {n.post for n in history}
    later = [n for n in rows if validation <= n.at < end and n.post not in prior_posts]
    scores = fit(history)

    def without_platform(host):
        return not any(host == p or host.endswith("." + p) for p in PLATFORMS)

    def week_report(notes):
        pairs = same_post_pairs(notes, scores)
        return {
            **report_pairs(pairs),
            "higher_ranked_posted_first": report_pairs(
                [(a, b) for a, b in pairs if a.at < b.at]
            ),
            "higher_ranked_posted_later": report_pairs(
                [(a, b) for a, b in pairs if a.at > b.at]
            ),
        }

    returning = {n.host for n in later if n.host in scores}
    return {
        "snapshot": str(snapshot),
        "population": "Accounts marked apiEarnedIn in the snapshot. Misleading-class notes with one explicit citation hostname; recognized shorteners excluded.",
        "endpoint": "First non-NMR status CRH within 72 hours of note creation.",
        "utc_windows": dict(
            zip(
                (
                    "history_start",
                    "history_end_exclusive",
                    "validation_start",
                    "validation_end_exclusive",
                ),
                (
                    datetime.fromtimestamp(t / 1000, UTC).date().isoformat()
                    for t in bounds
                ),
                strict=True,
            )
        ),
        "model": "Host mean 72-hour outcome adjusted for the historical writer baseline (20 pseudocounts toward the population mean). Require 30 notes and three writers per host. Shrink host residuals toward zero with 40 pseudocounts.",
        "joined": dict(counts),
        "history_notes": len(history),
        "validation_notes": len(later),
        "scored_validation_notes": sum(n.host in scores for n in later),
        "scored_hosts": len(scores),
        "scored_hosts_seen_later": len(returning),
        "same_post_within_hour": week_report(later),
        "within_writer_week_post_age": within_writer_week(later, scores, validation),
        "comparison_method": "One pair per post, distinct API writers, different scored hosts and at most 60 minutes apart. Pick the largest predicted host contrast without reading either outcome. Separate descriptive comparison includes writer/week/post-age strata with at least three notes per sign, weighted by the smaller group size. Both comparisons remain observational.",
        "weekly": [
            week_report(
                [
                    n
                    for n in later
                    if validation + i * 7 * 24 * HOUR
                    <= n.at
                    < validation + (i + 1) * 7 * 24 * HOUR
                ]
            )
            for i in range(4)
        ],
        "without_social_video_platforms": report_pairs(
            same_post_pairs(
                later, {h: s for h, s in scores.items() if without_platform(h)}
            )
        ),
    }, scores


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=date.fromisoformat, required=True)
    parser.add_argument("--notes", type=Path, nargs="+", required=True)
    parser.add_argument("--status", type=Path, nargs="+", required=True)
    parser.add_argument("--enrollment", type=Path, nargs="+", required=True)
    parser.add_argument(
        "--scores", type=Path, help="Write fitted aggregate host scores as JSON"
    )
    args = parser.parse_args()
    bounds = periods(args.snapshot)
    rows, counts = read_cohort(args.notes, args.status, args.enrollment, bounds)
    result, scores = report(rows, counts, bounds, args.snapshot)
    if args.scores:
        args.scores.write_text(json.dumps(scores, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2))
