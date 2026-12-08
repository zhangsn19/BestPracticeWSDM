"""Locate a clip's spoken exchange in the broadcaster's published episode transcripts."""

import argparse
import json
import os
import re
from bisect import bisect_right
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from difflib import SequenceMatcher
from email.utils import parsedate_to_datetime
from math import ceil, isfinite
from pathlib import Path
from urllib.parse import urlsplit
from xml.etree import ElementTree

import requests

from research_plan import save_plan

TRANSCRIPT = "{https://podcastindex.org/namespace/1.0}transcript"
CUE = re.compile(r"(?m)^(\d{2,}:[0-5]\d:[0-5]\d)\s*\n")


def fetch(url, budget):
    with requests.get(
        url, timeout=(5, 15), stream=True, allow_redirects=False
    ) as response:
        response.raise_for_status()
        if response.status_code != 200:
            raise ValueError("Expected the selected publisher resource")
        body = bytearray()
        for chunk in response.iter_content(65536):
            body.extend(chunk)
            if len(body) > budget:
                raise ValueError("Publisher resource exceeds size limit")
        return bytes(body)


def episodes(xml, before):
    items = ElementTree.fromstring(xml).findall("./channel/item")
    catalog = {}
    for item in items:
        guid = item.findtext("guid", "").lower()
        link = item.findtext("link", "")
        try:
            when = parsedate_to_datetime(item.findtext("pubDate", ""))
        except (TypeError, ValueError, OverflowError):
            continue
        if not (
            re.fullmatch(r"[a-f0-9]{8}(?:-[a-f0-9]{4}){3}-[a-f0-9]{12}", guid)
            and urlsplit(link).netloc == "omny.fm"
            and urlsplit(link).scheme == "https"
            and when.tzinfo is not None
            and when <= before
        ):
            continue
        for t in item.findall(TRANSCRIPT):
            url = t.get("url", "")
            dest = urlsplit(url)
            if (
                t.get("type") == "text/plain"
                and dest.scheme == "https"
                and dest.netloc == "api.omny.fm"
                and dest.path.lower().endswith("/clips/" + guid + "/transcript")
            ):
                entry = {
                    "guid": guid,
                    "title": item.findtext("title"),
                    "episode": link,
                    "transcript": url,
                    "published": when.isoformat(),
                }
                if guid in catalog and catalog[guid] != entry:
                    raise ValueError("Conflicting episode metadata")
                catalog[guid] = entry
    return list(catalog.values())


def cues(text):
    found = list(CUE.finditer(text.replace("\r\n", "\n")))
    result = []
    previous = -1
    for i, cue in enumerate(found):
        end = found[i + 1].start() if i + 1 < len(found) else None
        line = cue.string[cue.end() : end].strip()
        timestamp = seconds(cue[1])
        if timestamp < previous:
            raise ValueError("Publisher transcript has out-of-order cues")
        previous = timestamp
        if line:
            result.append((cue[1], line))
    return result


def seconds(stamp):
    hours, minutes, secs = map(int, stamp.split(":"))
    return hours * 3600 + minutes * 60 + secs


def freeze(feed, before):
    url = urlsplit(feed)
    if url.scheme != "https" or url.netloc != "www.omnycontent.com":
        raise ValueError("Expected a broadcaster-selected Omny RSS feed")
    entries = episodes(fetch(feed, 8_000_000), before)
    if not entries:
        raise ValueError("No dated episode with a supported transcript in the feed")

    def retrieve(e):
        try:
            rows = cues(fetch(e["transcript"], 2_000_000).decode("utf-8-sig"))
        except (requests.RequestException, UnicodeError, ValueError) as exc:
            return {**e, "state": "error", "error": type(exc).__name__}
        return {**e, "state": "available" if rows else "no_cues", "cues": rows}

    with ThreadPoolExecutor(max_workers=3) as pool:
        return {
            "feed": feed,
            "before": before.isoformat(),
            "fetched": datetime.now(UTC).isoformat(),
            "entries": list(pool.map(retrieve, entries)),
        }


def words(text):
    return re.findall(r"[^\W_]+", text.casefold())


def best_window(query, doc, times, duration):
    # Only contiguous matching phrases are anchors. Separate anchors must fit in
    # the space of one excerpt in both recordings, allowing ordinary ASR errors.
    blocks = [
        b
        for b in SequenceMatcher(None, query, doc, autojunk=False).get_matching_blocks()
        if b.size >= 5
    ]
    best = None
    for i, first in enumerate(blocks):
        matched = 0
        for last in blocks[i:]:
            stop = last.b + last.size - 1
            if (
                stop - first.b + 1 > 2 * len(query) + 20
                or times[stop] - times[first.b] > duration + 30
            ):
                break
            matched += last.size
            if matched < max(15, ceil(0.25 * len(query))):
                continue
            value = (
                matched,
                -(last.b + last.size - first.b),
                first.b,
                last.b + last.size - 1,
            )
            if best is None or value > best:
                best = value
    return best


def align(query, rows, duration):
    doc, starts, times = [], [], []
    for at, line in rows:
        starts.append(len(doc))
        tokens = words(re.sub(r"^Speaker \d+:\s*", "", line))
        doc.extend(tokens)
        times.extend([seconds(at)] * len(tokens))
    best = best_window(query, doc, times, duration)
    if not best:
        return None
    masked = doc.copy()
    masked[best[2] : best[3] + 1] = [None] * (best[3] - best[2] + 1)
    other = best_window(query, masked, times, duration)
    start = bisect_right(starts, best[2]) - 1
    end = bisect_right(starts, best[3]) - 1
    return {
        "matched_words": best[0],
        "first_cue": rows[start][0],
        "last_cue": rows[end][0],
        "passages": rows[start : end + 1],
        "repeated_passage": bool(other and other[0] >= 0.8 * best[0]),
    }


def match(catalog, spans):
    previous_start = -1
    for span in spans:
        start, end = span["from_seconds"], span["to_seconds"]
        if not (
            isfinite(start)
            and isfinite(end)
            and 0 <= start < end
            and previous_start <= start
        ):
            raise ValueError("Invalid or unordered ASR span times")
        previous_start = start
    query = words(" ".join(s["text"] for s in spans))
    states = Counter(e["state"] for e in catalog["entries"])
    result = {"query_words": len(query), "catalog": dict(states)}
    if len(query) < 15 or len(set(query)) < 9:
        return {**result, "state": "insufficient_speech"}
    duration = max(s["to_seconds"] for s in spans) - min(
        s["from_seconds"] for s in spans
    )
    found = []
    for e in catalog["entries"]:
        if e["state"] == "available" and (hit := align(query, e["cues"], duration)):
            found.append(
                {k: v for k, v in e.items() if k not in ("state", "cues")} | hit
            )
    found.sort(key=lambda h: (-h["matched_words"], h["guid"]))
    if not found:
        return {**result, "state": "no_match"}
    if len(found) > 1 and found[1]["matched_words"] >= 0.8 * found[0]["matched_words"]:
        return {
            **result,
            "state": "ambiguous",
            "contenders": [
                h["guid"]
                for h in found
                if h["matched_words"] >= 0.8 * found[0]["matched_words"]
            ],
        }
    if found[0]["repeated_passage"]:
        return {
            **result,
            "state": "ambiguous_passage",
            "contenders": [found[0]["guid"]],
        }
    return {**result, "state": "matched", "source": found[0]}


def benchmark(catalog, cases, clips):
    """Evaluate expected episode IDs fixed before matching, including removed-episode controls."""
    expected = {r["post"]: r["expected"] for r in cases}
    ids = {c["post"] for c in clips}
    if len(expected) != len(cases) or len(ids) != len(clips) or ids != expected.keys():
        raise ValueError("Expected one speech observation for every frozen clip")
    rows = []
    for clip in clips:
        pid = clip["post"]
        result = match(catalog, clip["spans"])
        hit = result.get("source", {})
        row = {
            "post": pid,
            "audio": clip["state"],
            "match": result["state"],
            "episode": hit.get("guid"),
            "first_cue": hit.get("first_cue"),
            "last_cue": hit.get("last_cue"),
            "matched_words": hit.get("matched_words"),
        }
        guid = expected[pid]
        if guid:
            if not any(e["guid"] == guid for e in catalog["entries"]):
                raise ValueError("Expected episode is absent from the catalog")
            other = {"entries": [e for e in catalog["entries"] if e["guid"] != guid]}
            row["expected_episode_found"] = guid == row["episode"]
            row["without_expected_episode"] = match(other, clip["spans"])["state"]
        rows.append(row)
    labeled = [r for r in rows if "expected_episode_found" in r]
    return {
        "clips": len(rows),
        "audio": dict(Counter(r["audio"] for r in rows)),
        "search_states": dict(Counter(r["match"] for r in rows)),
        "labeled_clips": len(labeled),
        "labeled_episodes": len({e for e in expected.values() if e}),
        "expected_episode_found": sum(r["expected_episode_found"] for r in labeled),
        "without_expected_episode": dict(
            Counter(r["without_expected_episode"] for r in labeled)
        ),
        "rows": rows,
    }


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="action", required=True)
    f = sub.add_parser("freeze")
    f.add_argument("--feed", required=True)
    f.add_argument("--before", type=datetime.fromisoformat, required=True)
    f.add_argument("--catalog", type=Path, required=True)
    m = sub.add_parser("match")
    m.add_argument("--catalog", type=Path, required=True)
    m.add_argument(
        "--speech",
        type=Path,
        required=True,
        help="JSON containing ASR spans with text, from_seconds and to_seconds",
    )
    m.add_argument("--output", type=Path, required=True)
    b = sub.add_parser("benchmark")
    b.add_argument("--catalog", type=Path, required=True)
    b.add_argument(
        "--cases",
        type=Path,
        required=True,
        help="Frozen rows with post and expected episode ID or null",
    )
    b.add_argument(
        "--clips", type=Path, required=True, help="Per-post audio state and ASR spans"
    )
    b.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    if args.action == "freeze":
        if args.before.tzinfo is None:
            cli.error("Provide the timezone of --before")
        save_plan(args.catalog, freeze(args.feed, args.before))
    elif args.action == "benchmark":
        save_plan(
            args.output,
            benchmark(
                json.loads(args.catalog.read_text()),
                json.loads(args.cases.read_text())["rows"],
                json.loads(args.clips.read_text()),
            ),
        )
    else:
        save_plan(
            args.output,
            match(
                json.loads(args.catalog.read_text()),
                json.loads(args.speech.read_text())["spans"],
            ),
        )
