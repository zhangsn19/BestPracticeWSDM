"""Compare source-page verification with and without ID-matched public X excerpts."""

import argparse
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from hashlib import sha256
from html import unescape
from itertools import repeat
from pathlib import Path

import requests

from iterate import record
from note_writer.reader_sources import cited_statuses, load_excerpt, status_id
from quality import rating_label
from rating_lag import enrolled_writers, statuses, tables
from replay_related_sources import urls, words
from retry_yield import read_events
from source_history import URL
from validate_public_sources import HOUR, bounds
from validate_query_support import verify


def sample(notes, history, writers, start, end, parent_ids, original_sample, limit):
    # Keep the same earliest qualifying Note as the parent study, then check citation type.
    helpful = set()
    for r in history:
        at = int(r["createdAtMillis"])
        first = r["timestampMillisOfFirstNonNMRStatus"]
        if (
            start <= at < end + 8 * HOUR
            and rating_label(r["firstNonNMRStatus"]) == "CRH"
            and first.isdigit()
            and 0 <= int(first) - at <= 72 * HOUR
        ):
            helpful.add(r["noteId"])
    refs = {}
    for r in notes:
        pid, nid = r["tweetId"], r["noteId"]
        if (
            nid not in helpful
            or not pid.isdecimal()
            or r["noteAuthorParticipantId"] not in writers
            or r["classification"] != "MISINFORMED_OR_POTENTIALLY_MISLEADING"
        ):
            continue
        at = int(r["createdAtMillis"])
        post_at = (int(pid) >> 22) + 1288834974657
        if not start <= post_at < end or not 0 <= at - post_at < 8 * HOUR:
            continue
        prose = URL.sub(" ", r["summary"]).strip()
        links = urls(r["summary"])
        order = at, int(nid)
        if prose and links and (pid not in refs or order < refs[pid][0]):
            refs[pid] = order, unescape(prose), links
    cohorts = {"prior_complete_pairs": [], "independent_posts": []}
    for pid in sorted(
        refs, key=lambda p: sha256(("cited-excerpts-v1/" + p).encode()).digest()
    ):
        if not cited_statuses(pid, refs[pid][2]):
            continue
        if pid in parent_ids:
            cohorts["prior_complete_pairs"].append(pid)
        elif pid not in original_sample:
            cohorts["independent_posts"].append(pid)
    sizes = {g: len(v) for g, v in cohorts.items()}
    cohorts["independent_posts"] = cohorts["independent_posts"][:limit]
    return refs, cohorts, sizes


def choose_donor(pid, refs, ids):
    _, prose, links = refs[pid]
    terms = words(prose)
    original_status_ids = {nid for u in links if (nid := status_id(u))}
    ranked = []
    for other in ids:
        if other == pid:
            continue
        _, text, donor = refs[other]
        if (
            terms & words(text)
            or set(links) & set(donor)
            or (original_status_ids | {pid}) & {status_id(u) for u in donor}
        ):
            continue
        ranked.append(
            (
                abs(len(links) - len(donor)),
                sha256((pid + "/" + other).encode()).digest(),
                other,
            )
        )
    return min(ranked)[-1] if ranked else None


def compare(pid, refs, donor, rendered, model):
    _, prose, original = refs[pid]
    sources = {"original": original}
    if donor:
        sources["substituted"] = refs[donor][2]
    results = {}
    for kind, links in sources.items():
        extracts = []
        # A self citation cannot independently establish the target's factual assertion.
        # Keep its link in both arms, but never supply its own text as independent evidence.
        origin = pid if kind == "original" else donor
        permitted = {
            nid: u for nid, u in cited_statuses(origin, links).items() if nid != pid
        }
        for nid, url in permitted.items():
            state, entry = rendered[nid]
            if state == "available":
                extracts.append(dict(entry, source_post=url))
        arms = {}
        order = (
            ("excerpt", "links")
            if sha256((kind + pid).encode()).digest()[0] % 2
            else ("links", "excerpt")
        )
        for arm in order:
            if arms and not extracts:
                arms[arm] = next(iter(arms.values()))
                continue
            try:
                arms[arm] = verify(
                    prose, links, model, excerpts=extracts if arm == "excerpt" else ()
                )
            except (
                requests.RequestException,
                KeyError,
                TypeError,
                ValueError,
                RuntimeError,
            ) as error:
                arms[arm] = {"verdict": "error", "error": type(error).__name__}
        results[kind] = {
            "cited_statuses": len(permitted),
            "excerpts": len(extracts),
            "fetch_errors": sum(rendered[nid][0] == "error" for nid in permitted),
            "arms": arms,
        }
    return results


def summarize(rows):
    report = {}
    for kind in ("original", "substituted"):
        cases = [r[kind] for r in rows if kind in r]
        valid = [
            r
            for r in cases
            if r["excerpts"]
            and all(a["verdict"] != "error" for a in r["arms"].values())
        ]
        verdicts = Counter(
            (r["arms"]["links"]["verdict"], r["arms"]["excerpt"]["verdict"])
            for r in valid
        )
        report[kind] = {
            "cases": len(cases),
            "with_excerpt": sum(bool(r["excerpts"]) for r in cases),
            "with_fetch_error": sum(bool(r["fetch_errors"]) for r in cases),
            "complete_pairs_with_excerpt": len(valid),
            "links_supported": sum(
                n for (a, b), n in verdicts.items() if a == "supported"
            ),
            "excerpt_supported": sum(
                n for (a, b), n in verdicts.items() if b == "supported"
            ),
            "changed_to_supported": verdicts["unsupported", "supported"],
            "changed_to_unsupported": verdicts["supported", "unsupported"],
        }
    return report


def run(args):
    events = list(read_events(args.retrieval))
    if (
        not events
        or events[0]["event"] != "web_query_sample"
        or events[-1]["event"] != "web_query_result"
    ):
        raise ValueError("Expected a completed retrieval validation")
    meta = events[-1]
    start, _, end = [bounds(date.fromisoformat(d)) for d in meta["periods_utc"]]
    previous = {p for group in events[0]["selected"].values() for p in group}
    complete = {
        e["post_id"]
        for e in events
        if e["event"] == "web_query_pair"
        and len(e["arms"]) == 2
        and all("error" not in v for v in e["arms"].values())
    }
    pairs = [e for e in events if e["event"] == "web_query_pair"]
    if len(pairs) != len(previous) or {r["post_id"] for r in pairs} != previous:
        raise ValueError("Missing or duplicate per-post retrieval comparisons")
    for name, ids in events[0]["selected"].items():
        if set(ids) != {r["post_id"] for r in pairs if r.get("group") == name}:
            raise ValueError("Inconsistent parent retrieval groups")
        if len(complete.intersection(ids)) != meta["groups"][name]["complete_pairs"]:
            raise ValueError("Parent complete-pair counts disagree")
    writers = enrolled_writers(args.enrollment)
    fields = {
        "tweetId",
        "noteId",
        "noteAuthorParticipantId",
        "createdAtMillis",
        "classification",
        "summary",
    }
    refs, groups, sizes = sample(
        tables(args.notes, fields),
        statuses(args.status),
        writers,
        start,
        end,
        complete,
        previous,
        args.posts,
    )
    args.log.parent.mkdir(parents=True, exist_ok=True)
    args.log.touch(mode=0o600, exist_ok=False)
    record(
        args.log,
        event="cited_excerpt_sample",
        groups=groups,
        model=args.model,
        parent=args.retrieval.name,
    )
    report = {
        "snapshot": meta["snapshot"],
        "model": args.model,
        "periods_utc": meta["periods_utc"],
        "groups": {},
        "endpoint": "Independent model support verdict on identical correction and URLs, with or without public excerpts of cited external X posts. Count changed verdicts only on pairs with a returned excerpt and two completed checks.",
        "controls": "Substitute the complete citation set of a different sampled post, preferably of similar size, excluding overlapping URLs and indexed English content words. These swaps are approximate negative controls.",
        "limits": "Prior CRH supplies the sample. Original citations can be insufficient today. An excerpt reports the source author's words and does not verify visual claims. There is no reader outcome for the experimental verifier.",
    }
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for group, ids in groups.items():
            donors = {p: choose_donor(p, refs, ids) for p in ids}
            sources = {
                nid: u for p in ids for nid, u in cited_statuses(p, refs[p][2]).items()
            }
            rendered = dict(
                zip(sources, pool.map(load_excerpt, sources.values()), strict=True)
            )
            cases = []
            for pid, case in zip(
                ids,
                pool.map(
                    compare,
                    ids,
                    repeat(refs),
                    (donors[p] for p in ids),
                    repeat(rendered),
                    repeat(args.model),
                ),
                strict=True,
            ):
                record(
                    args.log,
                    event="cited_excerpt_pair",
                    group=group,
                    post_id=pid,
                    donor=donors[pid],
                    conditions=case,
                )
                cases.append(case)
            report["groups"][group] = {
                "eligible": sizes[group],
                "selected": len(ids),
                "unique_cited_statuses": len(sources),
                "excerpt_coverage": dict(Counter(k for k, v in rendered.values())),
                **summarize(cases),
            }
    record(args.log, event="cited_excerpt_result", **report)
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for field in ("notes", "status", "enrollment"):
        cli.add_argument("--" + field, nargs="+", type=Path, required=True)
    for field in ("retrieval", "log"):
        cli.add_argument("--" + field, type=Path, required=True)
    cli.add_argument("--model", required=True)
    cli.add_argument("--posts", type=int, choices=range(1, 101), default=12)
    cli.add_argument("--workers", type=int, choices=range(1, 9), default=4)
    print(json.dumps(run(cli.parse_args())))
