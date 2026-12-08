"""Compare reply leads observed before another author's timely Helpful Note with the sources it cited."""

import argparse
import json
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from urllib.parse import urldefrag

from note_writer.reader_sources import status_id
from note_writer.source_records import x_texts
from public_priority_ties import ERRORS
from public_reply_leads import available, lookup, screen
from quality import snowflake_timestamp
from research_plan import save_plan
from retry_yield import read_events
from validate_query_support import verify


def source_key(url):
    return status_id(url) or urldefrag(url).url


def collect(plan, at):
    raw = plan.read_bytes()
    original = json.loads(raw)
    rows = original["rows"]
    ids = {r["post"] for r in rows}
    if len(ids) != len(rows):
        raise ValueError("Multiple references for one original")
    authors = x_texts(ids, include_profile=True)

    def fetch(r):
        pid = r["post"]
        ref = authors.get(pid, {})
        frozen = r.get("original")
        until = r["created"] // 1000
        if (
            not snowflake_timestamp(pid)
            <= r["created"] / 1000
            < snowflake_timestamp(pid) + 8 * 3600
        ):
            raise ValueError("Reference Note is outside its publication window")
        if (
            not frozen
            or not ref.get("author_id")
            or ref["text"][:3000] != frozen["text"]
        ):
            return pid, {"state": "unavailable_original"}
        if at - snowflake_timestamp(pid) >= 7 * 86400 - 60:
            return pid, {"state": "outside_recent_search"}
        snap = {
            route: lookup(pid, ref["author_id"], until, route)
            for route in ("author", "linked")
        }
        return pid, {
            "state": "available",
            "until": until,
            "snapshots": {"before_note": snap},
        }

    with ThreadPoolExecutor(max_workers=3) as pool:
        records = dict(pool.map(fetch, rows))
    return {
        "cohort_digest": sha256(raw).hexdigest(),
        "observed_at": at,
        "records": records,
    }


def assess_reference(row, record, model):
    counts = Counter(posts=1)
    counts[record["state"]] += 1
    if record["state"] != "available":
        return counts
    snap = record["snapshots"]["before_note"]
    for route in ("author", "linked"):
        counts[route + "_ok"] += snap[route]["status"] == "ok"
        counts[route + "_truncated"] += bool(snap[route].get("more"))
    leads = available(snap)
    counts["returned_any"] += bool(leads)
    refs = {source_key(url) for url in row["links"]}
    counts["reference_in_returned_pool"] += any(
        source_key(r["url"]) in refs for r in leads
    )
    # The selector has no access to the reference Note or its citation list.
    pick = screen(
        {"original": row["original"], "snapshots": record["snapshots"]},
        "before_note",
        model,
    )
    counts[pick["status"]] += 1
    if pick["status"] == "selected":
        url = pick["url"]
        counts["selected_reference"] += source_key(url) in refs
        # Use the identical verifier on both URL sets, including on reference citations.
        checks = {}
        for arm, links in (("choice", [url]), ("reference", row["links"])):
            key = tuple(sorted(set(links)))
            if key not in checks:
                try:
                    checks[key] = verify(row["prose"], list(key), model)
                except ERRORS:
                    checks[key] = {"verdict": "error", "all_opened": False}
            v = checks[key]
            counts[arm + "_" + v["verdict"]] += 1
            counts[arm + "_supported_all_opened"] += (
                v["verdict"] == "supported" and v["all_opened"]
            )
    return counts


def validate(plan, cache, model):
    raw = plan.read_bytes()
    cohort = json.loads(raw)
    saved = json.loads(cache.read_bytes())
    rows = cohort["rows"]
    if saved["cohort_digest"] != sha256(raw).hexdigest() or {
        r["post"] for r in rows
    } != set(saved["records"]):
        raise ValueError("Reply records belong to another reference cohort")
    with ThreadPoolExecutor(max_workers=4) as pool:
        counts = list(
            pool.map(
                lambda r: assess_reference(r, saved["records"][r["post"]], model), rows
            )
        )
    return {
        "snapshot": cohort["snapshot"],
        "mode": cohort["mode"],
        "model": model,
        "cohort": cohort["coverage"],
        "groups": {
            split: sum(counts[offset::2], Counter())
            for offset, split in enumerate(("discovery", "holdout"))
        },
        "limits": "The cohort contains team misses on posts with another author's timely first CRH and a sourced correction. Candidates come from at most ten indexed direct replies per lookup, strictly before the reference Note's publication. Compared URLs resolve fragments and X status IDs. The blind selector sees only the original and reply leads. Support is a current verifier judgment for the full historical correction. Selected-post support checks have different denominators from all-cohort URL coverage.",
    }


def compare_search(plan, cache, paths):
    raw = plan.read_bytes()
    digest = sha256(raw).hexdigest()
    data = json.loads(raw)
    saved = json.loads(cache.read_bytes())
    if saved["cohort_digest"] != digest:
        raise ValueError("Wrong reply cohort")
    groups = {}
    for path in paths:
        events = list(read_events(path))
        head, tail = events[0], events[-1]
        split = head["split"]
        if (
            head["event"] != "missed_source_start"
            or tail["event"] != "missed_source_result"
            or head["plan_digest"] != digest
            or tail["split"] != split
            or split in groups
            or split not in ("discovery", "holdout")
        ):
            raise ValueError("Expected one completed retrieval per cohort split")
        rows = data["rows"][int(split == "holdout") :: 2]
        results = {
            e["post_id"]: e["result"]
            for e in events
            if e["event"] == "missed_source_pair"
        }
        ids = {r["post"] for r in rows}
        if set(results) != ids or len(results) != len(rows):
            raise ValueError("Search results do not cover expected posts")
        arms = {
            name: Counter(posts=len(rows))
            for name in ("primary_record", "publisher_and_account")
        }
        for row in rows:
            pid = row["post"]
            record = saved["records"][pid]
            if record["state"] != "available":
                continue
            snap = record["snapshots"]["before_note"]
            if any(snap[r]["status"] != "ok" for r in ("author", "linked")):
                continue
            refs = {source_key(u) for u in row["links"]}
            reply = bool(refs & {source_key(r["url"]) for r in available(snap)})
            for name, count in arms.items():
                result = results[pid].get("arms", {}).get(name, {})
                if "links" not in result or "error" in result:
                    continue
                hit = bool(refs & {source_key(u) for u in result["links"]})
                count["comparable"] += 1
                count["search_hit"] += hit
                count["reply_pool_hit"] += reply
                count["additional_posts_with_a_reference"] += reply and not hit
        groups[split] = arms
    if set(groups) != {"discovery", "holdout"}:
        raise ValueError("Both frozen splits are required")
    return {
        "snapshot": data["snapshot"],
        "groups": groups,
        "limits": "Same-post reference URL availability in saved ordinary web searches and in the entire returned direct-reply pool before another writer published. This is a ceiling for exact URL recovery. Full support and additional team CRH require separate measurements.",
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="task", required=True)
    freeze = sub.add_parser("collect")
    report = sub.add_parser("validate")
    contrast = sub.add_parser("compare-search")
    for cmd in (freeze, report, contrast):
        cmd.add_argument("--plan", type=Path, required=True)
        cmd.add_argument("--records", type=Path, required=True)
    report.add_argument("--model", required=True)
    report.add_argument("--output", type=Path, required=True)
    contrast.add_argument("--traces", type=Path, nargs=2, required=True)
    contrast.add_argument("--output", type=Path, required=True)
    a = cli.parse_args()
    if a.task == "collect":
        save_plan(a.records, collect(a.plan, time.time()))
    elif a.task == "validate":
        save_plan(a.output, validate(a.plan, a.records, a.model))
    else:
        save_plan(a.output, compare_search(a.plan, a.records, a.traces))
